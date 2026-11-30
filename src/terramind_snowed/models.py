"""TerraMind segmentation models, objectives and optimizer settings."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import MODEL_SIZE, S2L2A_MEAN, S2L2A_STD


UNET_LR = 2e-5


class WaterSegmentation(nn.Module):
    def __init__(self, frozen):
        super().__init__()
        from terratorch.registry import BACKBONE_REGISTRY

        self.frozen = frozen
        self.encoder = BACKBONE_REGISTRY.build(
            "terramind_v1_base", pretrained=True, modalities=["S2L2A"], img_size=MODEL_SIZE,
        )
        self.encoder.requires_grad_(not frozen)
        self.decoder = nn.Sequential(
            nn.Conv2d(768, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 2, kernel_size=1),
        )
        self.register_buffer("mean", torch.tensor(S2L2A_MEAN)[None, :, None, None], persistent=False)
        self.register_buffer("std", torch.tensor(S2L2A_STD)[None, :, None, None], persistent=False)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.encoder.eval()
        return self

    def forward(self, image):
        normalized = (image - self.mean) / self.std
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            tokens = self.encoder({"S2L2A": normalized})[-1]
        grid = MODEL_SIZE // 16
        if tuple(tokens.shape[1:]) != (grid * grid, 768):
            raise RuntimeError(f"TerraMind Base token shape inattesa: {tuple(tokens.shape)}")
        features = tokens.transpose(1, 2).reshape(image.shape[0], 768, grid, grid)
        return F.interpolate(self.decoder(features), (MODEL_SIZE, MODEL_SIZE), mode="bilinear", align_corners=False)

    def trainable_state(self):
        state = {"decoder": self.decoder.state_dict()}
        if not self.frozen:
            state["encoder"] = self.encoder.state_dict()
        return state

    def restore_trainable_state(self, state):
        self.decoder.load_state_dict(state["decoder"])
        if not self.frozen:
            self.encoder.load_state_dict(state["encoder"])


class UNetWaterSegmentation(nn.Module):
    """TerraTorch's Sen1Floods11 decoder with the SNOWED S2L2A input."""

    frozen = False

    def __init__(self, *, pretrained=True):
        super().__init__()
        from terratorch.models import EncoderDecoderFactory

        self.network = EncoderDecoderFactory().build_model(
            task="segmentation",
            backbone="terramind_v1_base",
            backbone_pretrained=pretrained,
            backbone_modalities=["S2L2A"],
            backbone_merge_method="mean",
            backbone_img_size=MODEL_SIZE,
            necks=[
                {"name": "SelectIndices", "indices": [2, 5, 8, 11]},
                {"name": "ReshapeTokensToImage", "remove_cls_token": False},
                {"name": "LearnedInterpolateToPyramidal"},
            ],
            decoder="UNetDecoder",
            decoder_channels=[512, 256, 128, 64],
            head_dropout=0.1,
            num_classes=2,
        )
        self.register_buffer("mean", torch.tensor(S2L2A_MEAN)[None, :, None, None], persistent=False)
        self.register_buffer("std", torch.tensor(S2L2A_STD)[None, :, None, None], persistent=False)

    def forward(self, image):
        normalized = (image - self.mean) / self.std
        logits = self.network({"S2L2A": normalized}).output
        if tuple(logits.shape) != (image.shape[0], 2, MODEL_SIZE, MODEL_SIZE):
            raise RuntimeError(f"TerraTorch U-Net output shape inattesa: {tuple(logits.shape)}")
        return logits

    def trainable_state(self):
        return self.network.state_dict()

    def restore_trainable_state(self, state):
        self.network.load_state_dict(state)


def segmentation_loss(logits, mask):
    logits = logits.float()
    ce = F.cross_entropy(logits, mask)
    probability = logits.softmax(dim=1)[:, 1]
    water = mask == 1
    intersection = (probability * water).sum(dim=(1, 2))
    denominator = probability.sum(dim=(1, 2)) + water.sum(dim=(1, 2))
    dice = (2 * intersection + 1) / (denominator + 1)
    return 0.5 * ce + 0.5 * (1 - dice.mean())


def build_model(frozen, seed, device):
    torch.manual_seed(seed)
    model = WaterSegmentation(frozen)
    # Keep the decoder initialization independent of the encoder constructor.
    torch.manual_seed(seed)
    for layer in model.decoder:
        if hasattr(layer, "reset_parameters"):
            layer.reset_parameters()
    return model.to(device)


def make_optimizer(model):
    groups = []
    for module, lr in ((model.encoder, 1e-5), (model.decoder, 1e-4)):
        named = [(name, p) for name, p in module.named_parameters() if p.requires_grad]
        for decay in (False, True):
            params = [p for name, p in named if (p.ndim > 1 and not name.endswith("bias")) == decay]
            if params:
                groups.append({"params": params, "lr": lr, "weight_decay": 0.01 if decay else 0.0})
    return torch.optim.AdamW(groups)


def unet_loss(kind, device):
    if kind == "ce":
        return nn.CrossEntropyLoss()
    from segmentation_models_pytorch.losses import DiceLoss

    dice = DiceLoss(mode="multiclass", from_logits=True, ignore_index=-1).to(device)
    if kind == "dice":
        return dice
    if kind == "ce_dice":
        return lambda logits, mask: 0.5 * F.cross_entropy(logits, mask) + 0.5 * dice(logits, mask)
    raise ValueError(f"Loss sconosciuta: {kind}")
