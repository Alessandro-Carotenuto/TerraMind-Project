#!/usr/bin/env python3
"""Create deterministic geographic train/validation/test splits for SNOWED v2.

This script groups sample footprints whose centers are within a conservative
distance, then assigns whole groups to splits. It reads only the metadata needed
for location/date and the labels needed for water-balance summaries.

Example:
    python scripts/make_snowed_splits.py --data-root data/SNOWED

The default output files are immutable once created. Pass --force to replace
them after deliberately changing or rerunning the split procedure.
"""

from __future__ import annotations

import argparse
import builtins
import csv
import datetime as dt
import hashlib
import json
import math
import pickle
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy.spatial import cKDTree
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


SAMPLE_DIR_RE = re.compile(r"^\d+$")
PRODUCT_TILE_RE = re.compile(r"_T(\d{2}[A-Z]{3})_")
MGRS_COLUMNS = ("ABCDEFGH", "JKLMNPQR", "STUVWXYZ")
MGRS_ROWS = "ABCDEFGHJKLMNPQRSTUV"
MGRS_BANDS = "CDEFGHJKLMNPQRSTUVWX"
SPLIT_NAMES = ("train", "validation", "test")
SPLIT_RATIOS = (0.70, 0.15, 0.15)

WGS84_A = 6_378_137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
UTM_K0 = 0.9996
EARTH_MEAN_RADIUS_M = 6_371_008.8


class _IgnoredArray:
    """Placeholder for large shoreline arrays inside SNOWED metadata pickles."""

    def __setstate__(self, _state: Any) -> None:
        # The arrays are not needed for the split and can be large.
        pass


def _ignored_array_reconstruct(*_args: Any, **_kwargs: Any) -> _IgnoredArray:
    return _IgnoredArray()


class _MetadataUnpickler(pickle.Unpickler):
    """Read known SNOWED metadata types while refusing arbitrary globals."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "datetime" and name in {
            "date", "datetime", "time", "timedelta", "timezone"
        }:
            return getattr(dt, name)
        if module == "numpy.core.multiarray" and name == "_reconstruct":
            return _ignored_array_reconstruct
        if module == "numpy.core.multiarray" and name == "scalar":
            return np.core.multiarray.scalar
        if module == "numpy" and name == "ndarray":
            return _IgnoredArray
        if module == "numpy" and name == "dtype":
            return np.dtype
        if module in {"builtins", "__builtin__"} and name in {"set", "frozenset"}:
            return getattr(builtins, name)
        raise pickle.UnpicklingError(f"Blocked metadata global: {module}.{name}")


@dataclass(frozen=True)
class Sample:
    sample_id: str
    sample_dir: Path
    tile_id: str
    acquisition_date: str
    offset_x_px: int
    offset_y_px: int
    center_x_utm_m: float
    center_y_utm_m: float
    center_lat: float
    center_lon: float
    water_pixels: int
    total_pixels: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/SNOWED"))
    parser.add_argument("--manifest", type=Path, default=Path("manifests/snowed_geographic_split.csv"))
    parser.add_argument("--summary", type=Path, default=Path("manifests/snowed_geographic_split.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--margin-km", type=float, default=10.0,
                        help="minimum intended edge-to-edge gap between crop footprints")
    parser.add_argument("--center-buffer-km", type=float, default=0.38,
                        help="extra allowance for grid-origin and distance approximation")
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--resolution-m", type=float, default=10.0)
    parser.add_argument("--force", action="store_true", help="replace existing outputs")
    return parser.parse_args()


def utm_to_latlon(easting: float, northing: float, zone: int, southern: bool) -> tuple[float, float]:
    """Inverse WGS84 UTM, returning latitude/longitude in decimal degrees."""
    x = easting - 500_000.0
    y = northing - (10_000_000.0 if southern else 0.0)
    m = y / UTM_K0
    mu = m / (WGS84_A * (1.0 - WGS84_E2 / 4.0 - 3.0 * WGS84_E2**2 / 64.0
                              - 5.0 * WGS84_E2**3 / 256.0))
    e1 = (1.0 - math.sqrt(1.0 - WGS84_E2)) / (1.0 + math.sqrt(1.0 - WGS84_E2))
    j1 = 3.0 * e1 / 2.0 - 27.0 * e1**3 / 32.0
    j2 = 21.0 * e1**2 / 16.0 - 55.0 * e1**4 / 32.0
    j3 = 151.0 * e1**3 / 96.0
    j4 = 1097.0 * e1**4 / 512.0
    fp = (mu + j1 * math.sin(2.0 * mu) + j2 * math.sin(4.0 * mu)
          + j3 * math.sin(6.0 * mu) + j4 * math.sin(8.0 * mu))
    ep2 = WGS84_E2 / (1.0 - WGS84_E2)
    c1 = ep2 * math.cos(fp) ** 2
    t1 = math.tan(fp) ** 2
    r1 = WGS84_A * (1.0 - WGS84_E2) / (1.0 - WGS84_E2 * math.sin(fp) ** 2) ** 1.5
    n1 = WGS84_A / math.sqrt(1.0 - WGS84_E2 * math.sin(fp) ** 2)
    d = x / (n1 * UTM_K0)
    lat = fp - (n1 * math.tan(fp) / r1) * (
        d**2 / 2.0
        - (5.0 + 3.0 * t1 + 10.0 * c1 - 4.0 * c1**2 - 9.0 * ep2) * d**4 / 24.0
        + (61.0 + 90.0 * t1 + 298.0 * c1 + 45.0 * t1**2 - 252.0 * ep2
           - 3.0 * c1**2) * d**6 / 720.0
    )
    lon = (d - (1.0 + 2.0 * t1 + c1) * d**3 / 6.0
           + (5.0 - 2.0 * c1 + 28.0 * t1 - 3.0 * c1**2 + 8.0 * ep2
              + 24.0 * t1**2) * d**5 / 120.0) / math.cos(fp)
    return math.degrees(lat), zone * 6.0 - 183.0 + math.degrees(lon)


def latitude_band_bounds(band: str) -> tuple[float, float]:
    index = MGRS_BANDS.index(band)
    low = -80.0 + 8.0 * index
    return low, (84.0 if band == "X" else low + 8.0)


def mgrs_tile_origin(tile_id: str) -> tuple[int, int, int, bool]:
    """Decode the 100 km MGRS square's upper-left UTM coordinate.

    Sentinel-2 product-grid origins can differ by a few tens of metres from the
    nominal MGRS square origin. The split radius adds a 380 m allowance for this
    and for spherical-distance approximation.
    """
    zone = int(tile_id[:2])
    band, column, row = tile_id[2], tile_id[3], tile_id[4]
    if not 1 <= zone <= 60 or band not in MGRS_BANDS:
        raise ValueError(f"Invalid MGRS tile identifier: {tile_id}")
    column_set = MGRS_COLUMNS[(zone - 1) % 3]
    if column not in column_set or row not in MGRS_ROWS:
        raise ValueError(f"Invalid MGRS tile identifier: {tile_id}")

    easting = (column_set.index(column) + 1) * 100_000
    row_index = MGRS_ROWS.index(row)
    row_origin_offset = 0 if zone % 2 else 5
    northing_base = ((row_index - row_origin_offset) % 20) * 100_000
    low_lat, high_lat = latitude_band_bounds(band)
    southern = band < "N"

    candidates: list[tuple[float, int]] = []
    band_midpoint = (low_lat + high_lat) / 2.0
    for cycle in range(6):
        square_south = northing_base + cycle * 2_000_000
        square_center_n = square_south + 50_000
        # Inverse UTM is periodic outside its valid latitude range, so reject
        # northings that could otherwise wrap back into a plausible band.
        max_valid_northing = 10_000_000 if southern else 9_500_000
        min_valid_northing = 500_000 if southern else 0
        if not min_valid_northing <= square_center_n <= max_valid_northing:
            continue
        lat, _ = utm_to_latlon(easting + 50_000, square_center_n, zone, southern)
        # A small tolerance handles a 100 km square straddling a latitude-band
        # boundary. The chosen cycle is still unique for valid MGRS tiles.
        if low_lat - 2.0 <= lat <= high_lat + 2.0:
            candidates.append((abs(lat - band_midpoint), square_south))
    if not candidates:
        raise ValueError(f"Could not decode MGRS tile northing: {tile_id}")
    square_south = min(candidates)[1]
    return easting, square_south + 100_000, zone, southern


def read_metadata(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        metadata = _MetadataUnpickler(handle).load()
    if not isinstance(metadata, dict):
        raise ValueError(f"Expected metadata dictionary in {path}")
    return metadata


def sample_from_dir(sample_dir: Path, crop_size: int, resolution_m: float) -> Sample:
    metadata = read_metadata(sample_dir / "metadata.pkl")
    product_id = metadata.get("sentinel_level_1C_product_identifier")
    match = PRODUCT_TILE_RE.search(str(product_id))
    if not match:
        raise ValueError(f"No MGRS tile found in product identifier for {sample_dir.name}")
    tile_id = match.group(1)
    offset = metadata.get("offset")
    if not isinstance(offset, (list, tuple)) or len(offset) != 2:
        raise ValueError(f"Expected x,y offset in {sample_dir / 'metadata.pkl'}")
    offset_x, offset_y = (int(offset[0]), int(offset[1]))
    if offset_x < 0 or offset_y < 0 or offset_x % crop_size or offset_y % crop_size:
        raise ValueError(f"Unexpected crop offset {offset} in sample {sample_dir.name}")

    origin_e, origin_n, zone, southern = mgrs_tile_origin(tile_id)
    center_x = origin_e + (offset_x + crop_size / 2.0) * resolution_m
    center_y = origin_n - (offset_y + crop_size / 2.0) * resolution_m
    latitude, longitude = utm_to_latlon(center_x, center_y, zone, southern)
    if not -80.5 <= latitude <= 84.5 or not -180.5 <= longitude <= 180.5:
        raise ValueError(f"Decoded center outside UTM coverage for sample {sample_dir.name}: {latitude}, {longitude}")

    label_path = sample_dir / "label.npy"
    if not label_path.is_file() or not (sample_dir / "sample_2A.npy").is_file():
        raise FileNotFoundError(f"Missing label or sample_2A.npy in {sample_dir}")
    label = np.load(label_path, allow_pickle=False)
    if label.shape != (crop_size, crop_size):
        raise ValueError(f"Unexpected label shape {label.shape} in {label_path}")
    unique = np.unique(label)
    if not np.isin(unique, (0, 1)).all():
        raise ValueError(f"Expected a binary 0/1 label in {label_path}; found {unique.tolist()}")

    acquisition_date = metadata.get("sentinel_date")
    if isinstance(acquisition_date, (dt.date, dt.datetime)):
        acquisition_date = acquisition_date.isoformat()
    else:
        acquisition_date = str(acquisition_date)

    return Sample(
        sample_id=sample_dir.name,
        sample_dir=sample_dir,
        tile_id=tile_id,
        acquisition_date=acquisition_date,
        offset_x_px=offset_x,
        offset_y_px=offset_y,
        center_x_utm_m=center_x,
        center_y_utm_m=center_y,
        center_lat=latitude,
        center_lon=longitude,
        water_pixels=int(np.count_nonzero(label == 1)),
        total_pixels=int(label.size),
    )


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.size = [1] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left == root_right:
            return
        if self.size[root_left] < self.size[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        self.size[root_left] += self.size[root_right]


def unit_sphere_coordinates(samples: list[Sample]) -> np.ndarray:
    lat = np.radians([sample.center_lat for sample in samples])
    lon = np.radians([sample.center_lon for sample in samples])
    return np.column_stack((np.cos(lat) * np.cos(lon),
                            np.cos(lat) * np.sin(lon),
                            np.sin(lat)))


def geodesic_components(samples: list[Sample], center_radius_m: float) -> list[list[int]]:
    xyz = unit_sphere_coordinates(samples)
    chord_radius = 2.0 * math.sin(center_radius_m / (2.0 * EARTH_MEAN_RADIUS_M))
    pairs = cKDTree(xyz).query_pairs(chord_radius, output_type="ndarray")
    union_find = UnionFind(len(samples))
    for left, right in pairs:
        union_find.union(int(left), int(right))
    by_root: dict[int, list[int]] = defaultdict(list)
    for index in range(len(samples)):
        by_root[union_find.find(index)].append(index)
    components = list(by_root.values())
    components.sort(key=lambda ids: min(samples[index].sample_id for index in ids))
    return components


def assign_groups(components: list[list[int]], samples: list[Sample], seed: int
                  ) -> tuple[list[int], dict[str, Any]]:
    group_count = len(components)
    group_sizes = np.array([len(group) for group in components], dtype=int)
    group_water = np.array([sum(samples[i].water_pixels for i in group) for group in components], dtype=np.int64)
    group_ids = [f"geo_{index:04d}" for index in range(group_count)]
    total_count = len(samples)
    total_pixels_per_sample = samples[0].total_pixels
    total_water = int(group_water.sum())
    total_pixels = total_count * total_pixels_per_sample
    global_water_fraction = total_water / total_pixels
    ratios = np.asarray(SPLIT_RATIOS, dtype=float)
    target_counts = ratios * total_count
    target_water = ratios * total_water

    # Mixed-integer linear optimization minimizes normalized absolute deviations
    # from the 70/15/15 sample and water-pixel targets while keeping each whole
    # geographic component in exactly one split.
    n_x = group_count * 3
    count_dev_start = n_x
    water_dev_start = n_x + 3
    n_vars = n_x + 6
    n_rows = group_count + 12
    row_indices: list[int] = []
    col_indices: list[int] = []
    values: list[float] = []
    lower = np.full(n_rows, -np.inf, dtype=float)
    upper = np.full(n_rows, np.inf, dtype=float)

    for group_index in range(group_count):
        row = group_index
        for split_index in range(3):
            row_indices.append(row)
            col_indices.append(group_index * 3 + split_index)
            values.append(1.0)
        lower[row] = upper[row] = 1.0

    count_row_start = group_count
    water_row_start = group_count + 6
    for split_index in range(3):
        x_columns = [group_index * 3 + split_index for group_index in range(group_count)]
        upper_row = count_row_start + 2 * split_index
        lower_row = upper_row + 1
        for group_index, column in enumerate(x_columns):
            row_indices.extend((upper_row, lower_row))
            col_indices.extend((column, column))
            values.extend((float(group_sizes[group_index]), -float(group_sizes[group_index])))
        row_indices.extend((upper_row, lower_row))
        col_indices.extend((count_dev_start + split_index, count_dev_start + split_index))
        values.extend((-1.0, -1.0))
        upper[upper_row] = target_counts[split_index]
        upper[lower_row] = -target_counts[split_index]

        upper_row = water_row_start + 2 * split_index
        lower_row = upper_row + 1
        for group_index, column in enumerate(x_columns):
            row_indices.extend((upper_row, lower_row))
            col_indices.extend((column, column))
            values.extend((float(group_water[group_index]), -float(group_water[group_index])))
        row_indices.extend((upper_row, lower_row))
        col_indices.extend((water_dev_start + split_index, water_dev_start + split_index))
        values.extend((-1.0, -1.0))
        upper[upper_row] = target_water[split_index]
        upper[lower_row] = -target_water[split_index]

    matrix = coo_matrix((values, (row_indices, col_indices)), shape=(n_rows, n_vars)).tocsr()
    rng = np.random.default_rng(seed)
    objective = np.zeros(n_vars, dtype=float)
    objective[:n_x] = rng.uniform(0.0, 1e-8, size=n_x)
    objective[count_dev_start:water_dev_start] = 1.0 / target_counts
    if total_water > 0:
        objective[water_dev_start:] = 0.10 / np.maximum(target_water, 1.0)
    variable_lower = np.zeros(n_vars, dtype=float)
    variable_upper = np.full(n_vars, np.inf, dtype=float)
    variable_upper[:n_x] = 1.0
    integrality = np.zeros(n_vars, dtype=int)
    integrality[:n_x] = 1
    result = milp(
        c=objective,
        integrality=integrality,
        bounds=Bounds(variable_lower, variable_upper),
        constraints=LinearConstraint(matrix, lower, upper),
        options={"time_limit": 60.0, "mip_rel_gap": 0.005},
    )
    if result.x is None:
        raise RuntimeError(f"Geographic split assignment failed: {result.message}")
    chosen = result.x[:n_x].reshape(group_count, 3).argmax(axis=1)
    group_to_split = {group_ids[i]: SPLIT_NAMES[int(chosen[i])] for i in range(group_count)}
    sample_group: dict[str, str] = {}
    for group_index, component in enumerate(components):
        for sample_index in component:
            sample_group[samples[sample_index].sample_id] = group_ids[group_index]

    summary_counts = Counter()
    summary_water = Counter()
    summary_pixels = Counter()
    for sample in samples:
        group_id = sample_group[sample.sample_id]
        split = group_to_split[group_id]
        summary_counts[split] += 1
        summary_water[split] += sample.water_pixels
        summary_pixels[split] += sample.total_pixels
    summary_groups = Counter(group_to_split.values())

    assignment_info = {
        "group_to_split": group_to_split,
        "sample_to_group": sample_group,
        "objective": float(result.fun),
        "counts": dict(summary_counts),
        "groups": dict(summary_groups),
        "water_fractions": {
            split: summary_water[split] / summary_pixels[split]
            for split in SPLIT_NAMES
        },
        "global_water_fraction": global_water_fraction,
    }
    return chosen.tolist(), assignment_info


def cross_split_min_distances(samples: list[Sample], sample_splits: list[str]) -> dict[str, float]:
    xyz = unit_sphere_coordinates(samples)
    result: dict[str, float] = {}
    for i, split_left in enumerate(SPLIT_NAMES):
        left_ids = [idx for idx, split in enumerate(sample_splits) if split == split_left]
        for split_right in SPLIT_NAMES[i + 1:]:
            right_ids = [idx for idx, split in enumerate(sample_splits) if split == split_right]
            distances, _ = cKDTree(xyz[right_ids]).query(xyz[left_ids], k=1)
            chord = float(np.min(distances))
            arc_m = 2.0 * EARTH_MEAN_RADIUS_M * math.asin(min(1.0, chord / 2.0))
            result[f"{split_left}__{split_right}"] = arc_m
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    project_root = Path.cwd().resolve()
    data_root = args.data_root.resolve()
    manifest_path = args.manifest.resolve()
    summary_path = args.summary.resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_root}")
    if args.crop_size <= 0 or args.resolution_m <= 0 or args.margin_km <= 0:
        raise ValueError("crop size, resolution and margin must be positive")
    if args.center_buffer_km < 0:
        raise ValueError("center buffer cannot be negative")
    existing = [path for path in (manifest_path, summary_path) if path.exists()]
    if existing and not args.force:
        raise FileExistsError(f"Output already exists: {existing[0]} (pass --force to replace)")

    sample_dirs = sorted(
        path for path in data_root.iterdir()
        if path.is_dir() and SAMPLE_DIR_RE.fullmatch(path.name)
    )
    if not sample_dirs:
        raise ValueError(f"No numeric SNOWED sample directories found in {data_root}")
    print(f"Reading metadata and labels for {len(sample_dirs)} samples...", flush=True)
    samples = []
    for index, path in enumerate(sample_dirs, start=1):
        samples.append(sample_from_dir(path, args.crop_size, args.resolution_m))
        if index % 500 == 0 or index == len(sample_dirs):
            print(f"  processed {index}/{len(sample_dirs)}", flush=True)
    samples.sort(key=lambda sample: sample.sample_id)
    if len({sample.sample_id for sample in samples}) != len(samples):
        raise ValueError("Duplicate sample IDs found")

    footprint_radius_m = math.sqrt(2.0) * (args.crop_size * args.resolution_m / 2.0)
    center_radius_m = args.margin_km * 1000.0 + 2.0 * footprint_radius_m + args.center_buffer_km * 1000.0
    components = geodesic_components(samples, center_radius_m)
    _, assignment = assign_groups(components, samples, args.seed)
    sample_splits = [
        assignment["group_to_split"][assignment["sample_to_group"][sample.sample_id]]
        for sample in samples
    ]

    min_center_distances = cross_split_min_distances(samples, sample_splits)
    estimated_gap = {
        key: distance - 2.0 * footprint_radius_m - args.center_buffer_km * 1000.0
        for key, distance in min_center_distances.items()
    }
    if min(estimated_gap.values()) + 1e-6 < args.margin_km * 1000.0:
        raise RuntimeError(f"Cross-split gap check failed: {estimated_gap}")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    relative_root = project_root
    fields = [
        "sample_id", "split", "geographic_group", "sample_dir", "image_path", "label_path",
        "tile_id", "acquisition_date", "offset_x_px", "offset_y_px",
        "center_lat", "center_lon", "center_x_utm_m", "center_y_utm_m",
        "water_fraction",
    ]
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for sample, split in zip(samples, sample_splits):
            group_id = assignment["sample_to_group"][sample.sample_id]
            sample_dir = sample.sample_dir.resolve()
            try:
                relative_dir = sample_dir.relative_to(relative_root).as_posix()
            except ValueError:
                relative_dir = str(sample_dir)
            writer.writerow({
                "sample_id": sample.sample_id,
                "split": split,
                "geographic_group": group_id,
                "sample_dir": relative_dir,
                "image_path": f"{relative_dir}/sample_2A.npy",
                "label_path": f"{relative_dir}/label.npy",
                "tile_id": sample.tile_id,
                "acquisition_date": sample.acquisition_date,
                "offset_x_px": sample.offset_x_px,
                "offset_y_px": sample.offset_y_px,
                "center_lat": f"{sample.center_lat:.8f}",
                "center_lon": f"{sample.center_lon:.8f}",
                "center_x_utm_m": f"{sample.center_x_utm_m:.2f}",
                "center_y_utm_m": f"{sample.center_y_utm_m:.2f}",
                "water_fraction": f"{sample.water_pixels / sample.total_pixels:.8f}",
            })

    manifest_hash = sha256_file(manifest_path)
    component_sizes = sorted((len(component) for component in components), reverse=True)
    split_summary = {}
    for split in SPLIT_NAMES:
        split_summary[split] = {
            "samples": assignment["counts"].get(split, 0),
            "sample_fraction": assignment["counts"].get(split, 0) / len(samples),
            "geographic_groups": assignment["groups"].get(split, 0),
            "water_fraction_of_pixels": assignment["water_fractions"][split],
        }
    summary = {
        "dataset": "SNOWED v2",
        "sample_count": len(samples),
        "tile_count": len({sample.tile_id for sample in samples}),
        "seed": args.seed,
        "target_split_ratios": dict(zip(SPLIT_NAMES, SPLIT_RATIOS)),
        "split_summary": split_summary,
        "geographic_group_count": len(components),
        "geographic_group_size_max": max(component_sizes),
        "geographic_group_size_median": float(np.median(component_sizes)),
        "group_size_histogram": {str(k): v for k, v in sorted(Counter(component_sizes).items())},
        "distance_rule": {
            "requested_edge_to_edge_margin_km": args.margin_km,
            "crop_size_pixels": args.crop_size,
            "pixel_resolution_m": args.resolution_m,
            "crop_half_diagonal_m": footprint_radius_m,
            "center_exclusion_radius_km": center_radius_m / 1000.0,
            "additional_center_buffer_km": args.center_buffer_km,
            "interpretation": "Groups connect any pair of sample centers within this radius; whole components stay in one split.",
            "estimated_min_cross_split_center_distance_km": {
                key: value / 1000.0 for key, value in min_center_distances.items()
            },
            "conservative_min_footprint_gap_estimate_km": {
                key: value / 1000.0 for key, value in estimated_gap.items()
            },
        },
        "assignment_objective": assignment["objective"],
        "assignment_method": "SciPy MILP minimizing normalized absolute deviations from sample-count and water-pixel targets; seed adds deterministic tie-breaking costs.",
        "software_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "split_script_sha256": sha256_file(Path(__file__).resolve()),
        "coordinate_method": "MGRS tile square + documented x,y pixel offset; WGS84 UTM inverse; center coordinate represents a 256x256 10 m crop.",
        "source_paths_relative_to_project": True,
        "manifest_file": manifest_path.relative_to(project_root).as_posix()
        if manifest_path.is_relative_to(project_root) else str(manifest_path),
        "manifest_sha256": manifest_hash,
    }
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(f"samples={len(samples)} groups={len(components)} tiles={summary['tile_count']}")
    for split in SPLIT_NAMES:
        item = split_summary[split]
        print(f"{split}: {item['samples']} samples ({item['sample_fraction']:.1%}), "
              f"{item['geographic_groups']} groups, water={item['water_fraction_of_pixels']:.3%}")
    print("minimum estimated footprint gaps (km): " + ", ".join(
        f"{key}={value / 1000.0:.3f}" for key, value in estimated_gap.items()
    ))
    print(f"manifest_sha256={manifest_hash}")
    print(f"manifest={manifest_path}")
    print(f"summary={summary_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise
