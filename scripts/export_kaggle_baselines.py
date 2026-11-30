"""Export the one-cell Kaggle validation notebook."""

from export_kaggle_smoke import BASELINE_FILES, code, markdown, source_bundle, write_notebook


def main():
    bundle = source_bundle(BASELINE_FILES, split="validation")
    overview = markdown("overview", """
        # SNOWED v2 · confronto baseline sulla validation

        Collega il dataset SNOWED v2, abilita Internet ed esegui l'unica cella.
        La prova usa i 650 ritagli centrali da 224 × 224 della validation geografica.
        Confronta TerraMind Base zero-shot con NDWI e MNDWI a soglia fissa zero.
        Per la mappa TerraMind usiamo l'ID LULC 1 come acqua aperta, come nello smoke test.

        Le predizioni e i CSV vengono salvati in `/kaggle/working/terramind-validation/results`.
        Rilancia la stessa cella per riprendere dai file già salvati. Per riprenderla
        in una nuova sessione serve rendere disponibile quella cartella di risultati.
    """)
    runner = code("validation", f"""
        import base64
        import csv
        from collections import deque
        from io import BytesIO
        from pathlib import Path
        import subprocess
        import sys
        from zipfile import ZipFile
        from IPython.display import Markdown, display

        DEVICE = "auto"
        MOUNT = Path("/kaggle/input/datasets/acengineering/snowed-v2")
        DATA_ROOT = MOUNT / "SNOWED"
        WORK = Path("/kaggle/working/terramind-validation")
        OUTPUT = WORK / "results"

        if not DATA_ROOT.is_dir():
            if (MOUNT / "0000" / "sample_2A.npy").is_file():
                DATA_ROOT = MOUNT
            else:
                DATA_ROOT = MOUNT / "SNOWED_v02.zip"
        if not DATA_ROOT.exists():
            raise FileNotFoundError(f"SNOWED non trovato: {{DATA_ROOT}}. Controlla MOUNT.")
        print("SNOWED:", DATA_ROOT, flush=True)

        SOURCE_BUNDLE = "{bundle}"
        WORK.mkdir(parents=True, exist_ok=True)
        with ZipFile(BytesIO(base64.b64decode(SOURCE_BUNDLE))) as source:
            source.extractall(WORK)

        def run_logged(command):
            recent = deque(maxlen=25)
            with subprocess.Popen(
                command, cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace",
            ) as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    recent.append(line)
                status = process.wait()
            if status != 0:
                raise RuntimeError("".join(recent).strip() or f"Processo terminato con codice {{status}}")

        print("Preparo le dipendenze TerraMind", flush=True)
        run_logged([sys.executable, "-m", "pip", "install", "-q", "-e", ".[smoke]"])
        run_logged([
            sys.executable, "-u", "-m", "terramind_snowed.validate_baselines",
            "--data-root", str(DATA_ROOT), "--output-dir", str(OUTPUT), "--device", DEVICE,
        ])

        with (OUTPUT / "summary.csv").open(encoding="utf-8", newline="") as stream:
            summary = list(csv.DictReader(stream))
        keys = ("iou_water", "iou_land", "miou", "precision_water", "recall_water", "f1_water", "iou_water_group_mean")
        rows = [
            "| Metodo | IoU acqua | IoU terra | mIoU | Precision acqua | Recall acqua | F1 acqua | IoU acqua media per area |",
            "|:--|--:|--:|--:|--:|--:|--:|--:|",
        ]
        names = {{"terramind": "TerraMind zero-shot", "ndwi": "NDWI", "mndwi": "MNDWI"}}
        for row in summary:
            scores = [f"{{float(row[key]):.2%}}" if row[key] else "—" for key in keys]
            rows.append("| " + " | ".join([names[row["method"]], *scores]) + " |")
        display(Markdown("\\n".join(rows)))
        print("Output:", OUTPUT)
    """)
    write_notebook("TerraMind-SNOWED-Validation-Kaggle.ipynb", [overview, runner])


if __name__ == "__main__":
    main()
