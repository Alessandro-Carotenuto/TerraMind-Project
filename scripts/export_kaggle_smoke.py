"""Export a Kaggle notebook with the smoke runner and manifest, without imagery."""

import base64
import csv
import io
import json
from pathlib import Path
from textwrap import dedent
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "manifests/snowed_geographic_split.csv"
COMMON_FILES = (
    "pyproject.toml",
    "src/terramind_snowed/__init__.py",
    "src/terramind_snowed/data.py",
    "src/terramind_snowed/metrics.py",
)
SOURCE_FILES = (
    *COMMON_FILES,
    "src/terramind_snowed/smoke_checks.py",
    "src/terramind_snowed/smoke_test.py",
)
BASELINE_FILES = (
    *COMMON_FILES,
    "src/terramind_snowed/checkpoints.py",
    "src/terramind_snowed/run_io.py",
    "src/terramind_snowed/validate_baselines.py",
)
TRAINING_FILES = (
    *COMMON_FILES,
    "src/terramind_snowed/checkpoints.py",
    "src/terramind_snowed/models.py",
    "src/terramind_snowed/run_io.py",
    "src/terramind_snowed/train_supervised.py",
)


def source_bundle(source_files=SOURCE_FILES, *, split=None) -> str:
    manifest = io.StringIO(newline="")
    fields = ("sample_id", "split", "geographic_group")
    writer = csv.DictWriter(manifest, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    allowed_splits = (split,) if isinstance(split, str) else split
    with (ROOT / MANIFEST).open(encoding="utf-8-sig", newline="") as stream:
        writer.writerows(
            row for row in csv.DictReader(stream)
            if allowed_splits is None or row["split"] in allowed_splits
        )

    buffer = io.BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for name in source_files:
            archive.write(ROOT / name, name)
        archive.writestr(MANIFEST, manifest.getvalue())
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def markdown(cell_id: str, source: str) -> dict:
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": dedent(source).strip()}


def code(cell_id: str, source: str) -> dict:
    return {
        "cell_type": "code",
        "id": cell_id,
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": dedent(source).strip(),
    }


def write_notebook(filename: str, cells: list[dict], *, folder: Path = ROOT / "runs") -> None:
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    output = folder / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output)


def main() -> None:
    overview = markdown("overview", """
            # TerraMind su SNOWED v2

            Aggiungi il dataset SNOWED completo come input. Puoi usare l'archivio
            originale `SNOWED_v02.zip` oppure la cartella estratta che contiene i
            campioni. Il notebook contiene il codice e lo split geografico.

            Esegui l'unica cella con Internet attivo. Verifica tutti i 4.334
            campioni, genera quattro mappe LULC a 224 × 224 sul training, le
            confronta con le maschere SNOWED e prova un passo supervisionato
            con salvataggio e ricarica del checkpoint.
        """)
    sections = [
        """
            from collections import deque
            from pathlib import Path
            import subprocess
            import sys

            # Optional override with the sample directory or the original ZIP.
            DATA_ROOT = None
            SIZE = 224
            DEVICE = "auto"  # "auto", "cuda", or "cpu"
            WATER_CLASS = 1  # mapping LULC da confermare sulle anteprime
            INPUT = Path("/kaggle/input/datasets/acengineering/snowed-v2")
            WORK = Path("/kaggle/working/terramind-smoke")

            if DATA_ROOT is None:
                print(f"Cerco SNOWED in {INPUT}", flush=True)
                folders = deque([INPUT])
                while folders:
                    folder = folders.popleft()
                    if (folder / "0000" / "sample_2A.npy").is_file():
                        DATA_ROOT = folder
                        break
                    archive = folder / "SNOWED_v02.zip"
                    if archive.is_file():
                        DATA_ROOT = archive
                        break
                    if folder.is_dir():
                        folders.extend(
                            child for child in folder.iterdir()
                            if not child.name.isdecimal() and child.is_dir()
                        )
                if DATA_ROOT is None:
                    raise FileNotFoundError(f"SNOWED v2 assente in {INPUT}. Controlla l'input o imposta DATA_ROOT.")

            DATA_ROOT = Path(DATA_ROOT)
            print("SNOWED:", DATA_ROOT, flush=True)

            def run_logged(command):
                recent = deque(maxlen=30)
                with subprocess.Popen(
                    command, cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, errors="replace",
                ) as process:
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        recent.append(line)
                    status = process.wait()
                if status != 0:
                    details = "".join(recent).strip()
                    raise RuntimeError(f"Comando terminato con codice {status}.\\n{details}")
        """,
        f"""
            # Unpack the repository code and split manifest carried by this notebook.
            import base64
            from io import BytesIO
            from zipfile import ZipFile

            SOURCE_BUNDLE = "{source_bundle()}"
            WORK.mkdir(parents=True, exist_ok=True)
            with ZipFile(BytesIO(base64.b64decode(SOURCE_BUNDLE))) as source:
                source.extractall(WORK)
            COMMAND = [
                sys.executable, "-u", "-m", "src.terramind_snowed.smoke_test",
                "--data-root", str(DATA_ROOT), "--size", str(SIZE),
            ]
        """,
        """
            run_logged([sys.executable, "-m", "pip", "install", "-q", "-e", ".[smoke]"])
            run_logged([
                sys.executable, "-c",
                "from diffusers import DiffusionPipeline; print('Import Diffusers: OK')",
            ])
        """,
        """
            from datetime import datetime, timezone
            from IPython.display import Image, display

            run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            output = WORK / "runs" / run_name
            try:
                run_logged([
                    *COMMAND, "--full", "--device", DEVICE, "--water-class", str(WATER_CLASS),
                    "--output-dir", str(output),
                ])
            finally:
                for preview in sorted(output.glob("*_comparison.png")):
                    print(preview.stem)
                    display(Image(filename=str(preview)))
                if output.exists():
                    print("Output disponibili:", output)
        """,
    ]
    cells = [overview, code("run-smoke", "\n\n".join(dedent(section).strip() for section in sections))]
    write_notebook("TerraMind-SNOWED-Kaggle.ipynb", cells)


if __name__ == "__main__":
    main()
