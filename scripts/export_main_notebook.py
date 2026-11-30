"""Build the main notebook with a source snapshot for Kaggle before git publication."""

import hashlib

from export_kaggle_smoke import BASELINE_FILES, MANIFEST, ROOT, TRAINING_FILES, code, markdown, source_bundle, write_notebook


FILES = tuple(dict.fromkeys((
    *TRAINING_FILES,
    *BASELINE_FILES,
    "src/terramind_snowed/experiment.py",
    "src/terramind_snowed/plotting.py",
)))


def main():
    snapshot = source_bundle(FILES)
    hashes = {
        name: hashlib.sha256((ROOT / name).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
        for name in (*FILES, MANIFEST)
    }
    intro = markdown("overview", """
        # TerraMind su SNOWED · esperimento principale

        TerraMind Base e U-Net si addestrano per 50 epoche su 3.034 ritagli SNOWED.
        I cinque seed casuali vengono salvati e riutilizzati per Dice, cross-entropy e la loro
        media 50/50. Per ogni loss, l'IoU acqua sulla validation sceglie il checkpoint e il
        seed. Il notebook salva anche la scelta migliore tra tutte le 15 prove prima del test.

        Sui 650 ritagli di test geografico confronta tutti i checkpoint, TerraMind zero-shot,
        NDWI e MNDWI. Mostra media e deviazione standard, il risultato del seed scelto sulla
        validation e le immagini di confronto. I ritagli sono tutti a 224 × 224 pixel.

        Su Kaggle collega SNOWED v2, abilita GPU e Internet ed esegui l'unica cella.
        Quando arriva al limite di sessione, il notebook si ferma dopo un'epoca completa.
        Conserva la cartella `results` negli output di Kaggle. Nella sessione successiva,
        allega quegli output e imposta `RESUME_FROM` alla cartella `results` salvata.
        Rilanciando nella stessa sessione, la ripresa è automatica.
    """)
    runner = code("main-experiment", f"""
        from pathlib import Path
        import base64
        import csv
        import hashlib
        import io
        import json
        import shutil
        import subprocess
        import sys
        from zipfile import ZipFile
        from IPython.display import Image, Markdown, display

        EPOCHS = 50
        SEEDS = None  # None: sorteggia 5 seed una volta e salva seeds.json
        SESSION_HOURS = 5.0  # 0: esegui fino alla fine
        BATCH = 2  # batch effettivo 8 con accumulo
        DEVICE = "cuda"
        RESUME_FROM = None  # Path("/kaggle/input/.../results") per riprendere da output salvati
        DATA_ROOT = None  # imposta qui se SNOWED è in un'altra cartella

        REPO_URL = "https://github.com/Alessandro-Carotenuto/TerraMind-Project.git"
        KAGGLE = Path("/kaggle/input").is_dir()
        WORK = Path("/kaggle/working/terramind-main") if KAGGLE else Path.cwd().resolve() / "runs" / "main"
        OUTPUT = WORK / "results"
        WORK.mkdir(parents=True, exist_ok=True)

        if DATA_ROOT is None:
            if KAGGLE:
                mount = Path("/kaggle/input/datasets/acengineering/snowed-v2")
                DATA_ROOT = next((path for path in (mount / "SNOWED", mount) if (path / "0000/sample_2A.npy").is_file()),
                                 mount / "SNOWED_v02.zip")
            else:
                DATA_ROOT = Path.cwd().resolve() / "data" / "SNOWED"
        DATA_ROOT = Path(DATA_ROOT).resolve()
        if not DATA_ROOT.exists():
            raise FileNotFoundError(f"SNOWED non trovato: {{DATA_ROOT}}")
        if RESUME_FROM is not None and not OUTPUT.exists():
            saved = Path(RESUME_FROM)
            if not (saved / "experiment.json").is_file():
                raise FileNotFoundError(f"Cartella di ripresa non valida: {{saved}}")
            staging = WORK / "restore-in-progress"
            shutil.copytree(saved, staging, dirs_exist_ok=True)
            staging.replace(OUTPUT)

        def git(*arguments):
            return subprocess.run(["git", *arguments], capture_output=True, text=True, timeout=120)

        def matches_release(root):
            for name, digest in SOURCE_HASHES.items():
                path = root / name
                if not path.is_file() or hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest() != digest:
                    return False
            return True

        def github_source():
            checkout = WORK / "project-source"
            try:
                if (checkout / ".git").is_dir():
                    result = git("-C", str(checkout), "pull", "--ff-only", "origin", "main")
                else:
                    result = git("clone", "--depth", "1", "--branch", "main", REPO_URL, str(checkout))
            except (OSError, subprocess.TimeoutExpired):
                result = None
            if matches_release(checkout):
                print("Repo GitHub:", git("-C", str(checkout), "rev-parse", "HEAD").stdout.strip(), flush=True)
                return checkout
            if result is None or result.returncode:
                print("Clone GitHub non disponibile per questa sessione.", flush=True)
            else:
                print("Il checkout GitHub differisce dalla versione del notebook.", flush=True)
            local_release = WORK / "notebook-source"
            local_release.mkdir(exist_ok=True)
            with ZipFile(io.BytesIO(base64.b64decode(SOURCE_SNAPSHOT))) as archive:
                archive.extractall(local_release)
            print("Uso gli helper inclusi in questa versione del notebook.", flush=True)
            return local_release

        SOURCE_HASHES = {hashes!r}
        SOURCE_SNAPSHOT = "{snapshot}"
        source = github_source() if KAGGLE else Path.cwd().resolve()
        if not (source / "src/terramind_snowed/experiment.py").is_file():
            raise FileNotFoundError("Apri il notebook dalla radice di TerraMind-Project.")
        print("SNOWED:", DATA_ROOT, flush=True)
        manifest = WORK / "splits.csv"
        fields = ("sample_id", "split", "geographic_group")
        with (source / "{MANIFEST}").open(encoding="utf-8-sig", newline="") as original:
            with manifest.open("w", encoding="utf-8", newline="") as normalized:
                writer = csv.DictWriter(normalized, fieldnames=fields, extrasaction="ignore", lineterminator="\\n")
                writer.writeheader()
                writer.writerows(csv.DictReader(original))

        def run(*command):
            with subprocess.Popen(command, cwd=source, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, errors="replace") as task:
                for line in task.stdout:
                    print(line, end="", flush=True)
                status = task.wait()
            if status:
                raise RuntimeError(f"Comando terminato con codice {{status}}. Vedi il log qui sopra.")

        run(sys.executable, "-c", "import torch; import sys; sys.exit(0 if torch.cuda.is_available() or sys.argv[1] == 'cpu' else 'Attiva GPU CUDA su Kaggle.')", DEVICE)
        run(sys.executable, "-m", "pip", "install", "-q", "-e", ".[smoke]")
        command = [
            sys.executable, "-u", "-m", "terramind_snowed.experiment",
            "--data-root", str(DATA_ROOT), "--manifest", str(manifest),
            "--output-dir", str(OUTPUT), "--epochs", str(EPOCHS), "--batch", str(BATCH),
            "--device", DEVICE, "--session-hours", str(SESSION_HOURS),
        ]
        if SEEDS is not None:
            command.extend(["--seeds", *map(str, SEEDS)])
        run(*command)

        selection = OUTPUT / "selection.json"
        if selection.is_file():
            best = json.loads(selection.read_text(encoding="utf-8"))["best_overall"]
            print(f"Scelta da validation: {{best['loss']}}, seed {{best['seed']}}, epoca {{best['epoch']}}")
        summary = OUTPUT / "test_summary.csv"
        if summary.is_file():
            names = {{"dice": "Dice", "ce": "Cross-entropy", "ce_dice": "50% CE + 50% Dice",
                      "terramind": "TerraMind zero-shot", "ndwi": "NDWI", "mndwi": "MNDWI"}}
            def score(row, key):
                average, deviation = row[key + "_mean"], row[key + "_sd"]
                return f"{{float(average):.2%}} ± {{float(deviation):.2%}}" if deviation else f"{{float(average):.2%}}"

            rows = [
                "| Metodo | Seed | IoU acqua test | mIoU test | IoU acqua per area | IoU test del seed scelto |",
                "|:--|--:|--:|--:|--:|--:|",
            ]
            with summary.open(encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    picked = row["iou_water_selected"]
                    selected_score = f"{{float(picked):.2%}}" if picked else "—"
                    values = [names[row["method"]], row["selected_seed"] or "—", score(row, "iou_water"),
                              score(row, "miou"), score(row, "iou_water_group_mean"), selected_score]
                    rows.append("| " + " | ".join(values) + " |")
            display(Markdown("\\n".join(rows)))
            for image in sorted((OUTPUT / "figures").glob("comparison-*.png")):
                display(Image(filename=str(image)))
        print("Output:", OUTPUT)
    """)
    write_notebook("NOTEBOOK.ipynb", [intro, runner], folder=ROOT)


if __name__ == "__main__":
    main()
