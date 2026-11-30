"""Metrics and supervised checks used by the combined smoke run."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .data import S2L2A_MEAN, S2L2A_STD
from .metrics import confusion, metrics


def save_preview(path, image, predicted, mask):
    from PIL import Image, ImageDraw

    rgb = np.clip(image[[3, 2, 1]].transpose(1, 2, 0) / 4000, 0, 1)
    reference = mask == 1
    errors = np.zeros((*mask.shape, 3), dtype=np.uint8)
    errors[predicted & reference] = (44, 158, 109)
    errors[predicted & ~reference] = (226, 125, 40)
    errors[~predicted & reference] = (204, 69, 98)
    height, width = mask.shape
    panel = Image.new("RGB", (width * 4, height + 44), "white")
    draw = ImageDraw.Draw(panel)
    for index, (caption, data) in enumerate((
        ("Sentinel-2 RGB", (rgb * 255).astype(np.uint8)),
        ("Acqua SNOWED", reference.astype(np.uint8) * 255),
        ("Acqua TerraMind", predicted.astype(np.uint8) * 255),
        ("Confronto pixel per pixel", errors),
    )):
        panel.paste(Image.fromarray(data).convert("RGB"), (width * index, 22))
        draw.text((width * index + 6, 4), caption, fill="black")
    draw.text((6, height + 28), "Verde: acqua corretta | Arancione: falsa acqua | Rosa: acqua mancata | Nero: terra corretta", fill="black")
    panel.save(path)


def check_metrics():
    cases = (
        ([1, 0], [1, 0], [1, 0, 0, 1], 1.0),
        ([0, 1], [1, 0], [0, 1, 1, 0], 0.0),
        ([0, 0], [1, 0], [0, 0, 1, 1], 0.0),
        ([1, 1, 0], [1, 255, 0], [1, 0, 0, 1], 1.0),
        ([0], [0], [0, 0, 0, 1], None),
        ([1, 0], [255, 255], [0, 0, 0, 0], None),
    )
    for predicted, mask, expected_counts, expected_iou in cases:
        counts = confusion(np.array(predicted, dtype=bool), np.array(mask))
        if counts.tolist() != expected_counts or metrics(counts)["iou_water"] != expected_iou:
            raise RuntimeError(f"Metric check failed for {predicted} vs {mask}")
    print("Controllo metriche su 6 casi noti: OK", flush=True)


def supervised_check(image, mask, device):
    import torch
    from terratorch.registry import BACKBONE_REGISTRY
    from torch import nn
    from torch.nn import functional as F

    tensor = torch.from_numpy(image).unsqueeze(0).to(device)
    mean = tensor.new_tensor(S2L2A_MEAN)[None, :, None, None]
    std = tensor.new_tensor(S2L2A_STD)[None, :, None, None]
    tensor = (tensor - mean) / std
    target = torch.from_numpy(mask).unsqueeze(0).to(device=device, dtype=torch.long)
    height, width = mask.shape
    grid_height, grid_width = height // 16, width // 16

    def build_backbone(pretrained):
        return BACKBONE_REGISTRY.build(
            "terramind_v1_base", pretrained=pretrained, modalities=["S2L2A"], img_size=height,
        ).to(device)

    def logits_for(backbone, head):
        tokens = backbone({"S2L2A": tensor})[-1]
        if tokens.ndim != 3 or tokens.shape[1] != grid_height * grid_width:
            raise RuntimeError(f"Unexpected TerraMind Base token grid: {tuple(tokens.shape)}")
        features = tokens.transpose(1, 2).reshape(1, tokens.shape[-1], grid_height, grid_width)
        return F.interpolate(head(features), size=(height, width), mode="bilinear", align_corners=False)

    backbone = build_backbone(pretrained=True)
    head = nn.Conv2d(768, 2, kernel_size=1).to(device)
    backbone.train()
    head.train()
    optimizer = torch.optim.SGD([*backbone.parameters(), *head.parameters()], lr=1e-3)
    head_before = head.weight.detach().clone()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    logits = logits_for(backbone, head)
    loss = F.cross_entropy(logits, target)
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("Non-finite supervised loss")
    loss.backward()
    backbone_gradients = [p.grad for p in backbone.parameters() if p.grad is not None]
    if not backbone_gradients or not any(bool(torch.count_nonzero(g)) for g in backbone_gradients):
        raise RuntimeError("TerraMind backbone did not receive gradients")
    del backbone_gradients
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    if torch.equal(head_before, head.weight) or not bool(torch.isfinite(head.weight).all()):
        raise RuntimeError("Segmentation head weights did not update cleanly")
    loss_value = loss.item()
    del logits, loss, optimizer
    print(f"Passo supervisionato: loss={loss_value:.4f}, {elapsed:.2f} s", flush=True)

    backbone.eval()
    head.eval()
    with torch.inference_mode():
        reference = logits_for(backbone, head).cpu()
    with TemporaryDirectory(prefix="terramind-smoke-") as directory:
        path = Path(directory) / "supervised.pt"
        torch.save({"backbone": backbone.state_dict(), "head": head.state_dict()}, path)
        del backbone, head
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        backbone = build_backbone(pretrained=False).eval()
        head = nn.Conv2d(768, 2, kernel_size=1).to(device).eval()
        backbone.load_state_dict(state["backbone"])
        head.load_state_dict(state["head"])
        del state
        with torch.inference_mode():
            restored = logits_for(backbone, head).cpu()
    torch.testing.assert_close(restored, reference)
    print("Checkpoint supervisionato: predizione identica entro la tolleranza", flush=True)
    return {"loss": loss_value, "seconds": elapsed, "gpu_peak_mib": peak, "checkpoint_reloaded": True}
