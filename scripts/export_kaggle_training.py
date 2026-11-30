"""Export a one-cell Kaggle notebook for supervised training."""

import argparse
from export_kaggle_smoke import TRAINING_FILES, code, markdown, source_bundle, write_notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", choices=("comparison", "unet"), default="comparison")
    recipe = parser.parse_args().recipe
    unet = recipe == "unet"
    filename = "TerraMind-SNOWED-UNet-Kaggle.ipynb" if unet else "TerraMind-SNOWED-Training-Kaggle.ipynb"
    work_name = "terramind-training-unet" if unet else "terramind-training"
    bundle = source_bundle(TRAINING_FILES, split=("train", "validation"))
    overview = markdown("overview", """
        # TerraMind Base su SNOWED · decoder e fine-tuning

        Collega SNOWED v2, abilita GPU e Internet e avvia l'unica cella.
        Prima prova a far scendere la loss su quattro ritagli di training.
        Poi addestra due modelli sui 3.034 campioni train e sceglie il miglior
        checkpoint di ciascuno usando l'IoU acqua sugli stessi 650 campioni
        di validation. Entrambi usano ritagli centrali 224 × 224 e partono
        dagli stessi pesi Base e dallo stesso decoder iniziale.

        Il primo run usa seed 42, fino a 30 epoche per metodo, con arresto
        dopo 6 epoche senza miglioramento. Il confronto a più seed e il test
        geografico fanno parte della fase successiva.

        La cartella `/kaggle/working/terramind-training/results` contiene
        i risultati, il miglior checkpoint e lo stato per riprendere dopo
        l'ultima epoca completata. Per riprendere in una nuova sessione
        riporta lì la cartella e usa le stesse impostazioni.
    """ if not unet else """
        # TerraMind Base su SNOWED · fine-tuning U-Net

        Collega SNOWED v2, abilita GPU e Internet e avvia l'unica cella.
        La prova aggiorna insieme l'encoder TerraMind Base e il decoder U-Net
        di TerraTorch, con AdamW, LR massimo comune di 2e-5 e sola Dice loss
        sulle due classi. L'U-Net usa quattro strati dell'encoder come
        nell'esempio IBM Sen1Floods11, adattato alle 12 bande L2A di SNOWED.

        Usa gli stessi 3.034 campioni di training, 650 di validation,
        ritagli centrali 224 × 224 e seed 42. Mantiene warmup, scheduler
        coseno e selezione del miglior checkpoint per IoU acqua.
        Il run salva a ogni epoca in `/kaggle/working/terramind-training-unet/results`.
        La tabella finale include i risultati dei run precedenti come riferimento.
    """)
    runner = code("train", f"""
        import base64
        import csv
        from collections import deque
        from io import BytesIO
        from pathlib import Path
        import subprocess
        import sys
        from zipfile import ZipFile
        from IPython.display import Markdown, display

        EPOCHS = 30
        BATCH = 2  # batch effettivo 8 con accumulo
        PRECISION = "auto"
        SEED = 42
        MOUNT = Path("/kaggle/input/datasets/acengineering/snowed-v2")
        WORK = Path("/kaggle/working/{work_name}")
        OUTPUT = WORK / "results"
        DATA_ROOT = MOUNT / "SNOWED"
        if not DATA_ROOT.is_dir():
            DATA_ROOT = MOUNT if (MOUNT / "0000" / "sample_2A.npy").is_file() else MOUNT / "SNOWED_v02.zip"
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

        print("Controllo GPU e preparo le dipendenze", flush=True)
        run_logged([
            sys.executable, "-c",
            "import torch; assert torch.cuda.is_available(), 'Attiva una GPU nelle impostazioni Kaggle.'; print(torch.cuda.get_device_name())",
        ])
        run_logged([sys.executable, "-m", "pip", "install", "-q", "-e", ".[smoke]"])
        run_logged([
            sys.executable, "-u", "-m", "terramind_snowed.train_supervised",
            "--data-root", str(DATA_ROOT), "--output-dir", str(OUTPUT),
            "--epochs", str(EPOCHS), "--batch", str(BATCH), "--precision", PRECISION, "--seed", str(SEED),
            "--recipe", "{recipe}",
        ])

        with (OUTPUT / "summary.csv").open(encoding="utf-8", newline="") as stream:
            summary = list(csv.DictReader(stream))
        names = {{
            "frozen": "TerraMind congelato", "fine_tuning": "TerraMind fine-tuning",
            "fine_tuning_unet": "TerraMind fine-tuning U-Net",
        }}
        rows = [
            "| Metodo | Epoca migliore | IoU acqua | mIoU | IoU acqua media per area |",
            "|:--|--:|--:|--:|--:|",
        ]
        for row in summary:
            scores = [f"{{float(row[key]):.2%}}" if row[key] else "—"
                      for key in ("iou_water", "miou", "iou_water_group_mean")]
            rows.append("| " + " | ".join([names.get(row["method"], row["method"]), row["epoch"] or "—", *scores]) + " |")
        display(Markdown("\\n".join(rows)))
        print("Output:", OUTPUT)
    """)
    write_notebook(filename, [overview, runner])


if __name__ == "__main__":
    main()
