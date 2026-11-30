"""Identify and verify the pretrained TerraMind files used by training and evaluation."""

import hashlib
from pathlib import Path


CHECKPOINTS = (
    ("TerraMind-1.0-base", "TerraMind_v1_base.pt",
     "83c3a0938067c83867a46e564443c2fa38383bf4f966d931b11cb025b847d7ec"),
    ("TerraMind-1.0-Tokenizer-LULC", "TerraMind_Tokenizer_LULC.pt",
     "0e318c41490b472897b328256227c049aba8c1671a88c1ef3a1fa5026b3e0fd3"),
)


def weights_metadata(checkpoints=CHECKPOINTS):
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    result = {}
    for model, filename, expected in checkpoints:
        repo = f"ibm-esa-geospatial/{model}"
        cached = try_to_load_from_cache(repo, filename)
        path = Path(cached if isinstance(cached, str) else hf_hub_download(repo, filename))
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise RuntimeError(f"Checkpoint diverso da quello previsto per {repo}: SHA-256 {digest}")
        result[repo] = {"filename": filename, "revision": path.parent.name, "sha256": digest}
    return result
