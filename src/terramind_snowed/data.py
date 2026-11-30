"""Load paired Sentinel-2 L2A images and water masks from SNOWED v2."""

from collections.abc import Iterator
from contextlib import contextmanager
import csv
from pathlib import Path, PurePosixPath
from zipfile import Path as ZipPath
from zipfile import ZipFile

import numpy as np


# Verified against the SNOWED pairs in Verifications.ipynb.
S2L2A_BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12")
SNOWED_SIZE = 256
MODEL_SIZE = 224
# IBM TerraMind S2L2A statistics in the band order above.
S2L2A_MEAN = (
    1390.458, 1503.317, 1718.197, 1853.910, 2199.100, 2779.975,
    2987.011, 3083.234, 3132.220, 3162.988, 2424.884, 1857.648,
)
S2L2A_STD = (
    2106.761, 2141.107, 2038.973, 2134.138, 2085.321, 1889.926,
    1820.257, 1871.918, 1753.829, 1797.379, 1434.261, 1334.311,
)


@contextmanager
def open_dataset(source: Path) -> Iterator[Path | ZipPath]:
    """Open the directory holding sample IDs, or find it inside a SNOWED ZIP."""
    if source.is_dir():
        yield source
        return
    if not source.is_file():
        raise FileNotFoundError(f"SNOWED dataset not found: {source}")

    with ZipFile(source) as archive:
        sample_dirs = {
            PurePosixPath(member).parent.parent
            for member in archive.namelist()
            if member.endswith("/0000/sample_2A.npy") or member == "0000/sample_2A.npy"
        }
        if len(sample_dirs) != 1:
            raise ValueError(f"{source}: expected one dataset containing 0000/sample_2A.npy")
        directory = sample_dirs.pop().as_posix()
        yield ZipPath(archive, at="" if directory == "." else f"{directory}/")


def load_sample(sample_dir: Path | ZipPath, *, size: int = SNOWED_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Return a float32 image (C, H, W) in source units and its binary mask."""
    if size not in (MODEL_SIZE, SNOWED_SIZE):
        raise ValueError(f"Unsupported crop size: {size}")

    image_path = sample_dir / "sample_2A.npy"
    mask_path = sample_dir / "label.npy"
    with image_path.open("rb") as stream:
        image = np.load(stream, allow_pickle=False)
    with mask_path.open("rb") as stream:
        mask = np.load(stream, allow_pickle=False)
    spatial_shape = (SNOWED_SIZE, SNOWED_SIZE)
    expected_shape = (*spatial_shape, len(S2L2A_BANDS))
    if image.shape != expected_shape or image.dtype != np.uint16:
        raise ValueError(f"{image_path}: expected uint16 {expected_shape}, got {image.dtype} {image.shape}")
    if mask.shape != spatial_shape or mask.dtype != np.uint8 or np.any(mask > 1):
        raise ValueError(f"{mask_path}: expected a uint8 binary mask with shape {spatial_shape}")

    start = (SNOWED_SIZE - size) // 2
    crop = slice(start, start + size)
    image = np.ascontiguousarray(np.moveaxis(image[crop, crop], -1, 0), dtype=np.float32)
    return image, np.ascontiguousarray(mask[crop, crop])


def read_manifest(manifest: Path) -> list[dict[str, str]]:
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"sample_id", "split", "geographic_group"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{manifest}: missing sample_id, split or geographic_group columns")
        return list(reader)


def training_samples(rows: list[dict[str, str]], count: int) -> list[str]:
    """Select the first training sample in each of several geographic groups."""
    sample_ids = []
    groups = set()
    for row in rows:
        group = row["geographic_group"]
        if row["split"] == "train" and group not in groups:
            sample_ids.append(row["sample_id"])
            groups.add(group)
            if len(sample_ids) == count:
                return sample_ids
    raise ValueError(f"Manifest has fewer than {count} distinct training groups")
