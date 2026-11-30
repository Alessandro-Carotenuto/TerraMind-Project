# TerraMind-Project

## Esperimento principale

Apri [NOTEBOOK.ipynb](NOTEBOOK.ipynb) dalla radice del repo o importalo
in Kaggle, collega SNOWED v2 e abilita GPU e Internet. Il notebook cerca
gli helper nella copia locale oppure clona il repo su Kaggle. Se GitHub
non ha ancora la stessa versione, il notebook può usare la copia dei
soli helper e del manifest inclusa nel file.

La prova principale confronta tre loss per TerraMind Base e U-Net:
Dice, cross-entropy e 50% cross-entropy + 50% Dice. Usa gli stessi cinque
seed casuali salvati in `seeds.json`, gli split geografici SNOWED e 50
epoche per ognuno dei 15 run. Sceglie epoca, seed e loss sulla validation
per IoU acqua. Poi valuta tutti i checkpoint e ricalcola TerraMind
zero-shot (seed 42), NDWI e MNDWI sullo stesso test geografico.

Gli output includono `validation_runs.csv`, `selection.json`,
`test_runs.csv`, `test_summary.csv` e `paired_loss_differences.csv`.
In `figures/` si trovano i confronti visivi per sei gruppi di test.
Il notebook può fermarsi fra epoche e ripartire dalla cartella `results`.
Per riprendere in una nuova sessione Kaggle, allega la cartella degli
output salvati e imposta `RESUME_FROM` nella cella. Rigenera il notebook
con `python scripts/export_main_notebook.py` dopo modifiche agli helper.

Gli helper in `src/terramind_snowed/` sono divisi per responsabilità.
`data.py` carica ritagli e split. `models.py` definisce decoder e loss.
`train_supervised.py` gestisce le epoche e i checkpoint.
`experiment.py` coordina le repliche e seleziona il modello.
`validate_baselines.py`, `metrics.py` e `plotting.py` producono il confronto.

## Primo passaggio SNOWED → TerraMind

Il loader legge `sample_2A.npy` nell'ordine concordato
`B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B11, B12`.
Sposta i canali davanti, converte in `float32` e conserva la scala dei
valori originali. Il generatore applica la standardizzazione TerraMind.

Dalla radice del repository, con SNOWED v2 estratto in `data/SNOWED` oppure
con `--data-root` puntato alla cartella dei campioni o allo ZIP originale:

```sh
python -m pip install -e .
python -m terramind_snowed.smoke_test --audit-all --inputs-only
```

Per la prima inferenza serve accesso ai checkpoint. Il comando usa CUDA se
disponibile e altrimenti usa la CPU. Per scegliere esplicitamente, aggiungi
`--device cuda` o `--device cpu`.

```sh
python -m pip install -e ".[smoke]"
python -m terramind_snowed.smoke_test --full --output-dir runs/smoke-224
```

Il comando usa quattro campioni del training da gruppi geografici diversi e
applica lo stesso ritaglio centrale a 224 × 224 all'immagine e alla maschera.
Questa dimensione corrisponde ai pesi posizionali del checkpoint. Nella prova
a 256 × 256 TerraTorch ha generato le mappe saltando due tensori posizionali.
La prova completa salva mappe LULC, anteprime e metriche acqua/terra sul
training. Verifica anche un passo supervisionato e la ricarica del checkpoint.
L'ID LULC per l'acqua è configurabile con `--water-class` (default 1).

Per Kaggle, esporta il notebook con `python scripts/export_kaggle_smoke.py`.
Importa `runs/TerraMind-SNOWED-Kaggle.ipynb` e allega SNOWED v2 completo come
input. Il notebook esegue la prova completa in una sola cella.

## Confronto sulla validation geografica

Esporta il notebook con `python scripts/export_kaggle_baselines.py`.
Importa `runs/TerraMind-SNOWED-Validation-Kaggle.ipynb`, allega lo stesso
dataset SNOWED e avvia la cella. Confronta TerraMind Base zero-shot,
NDWI e MNDWI sui 650 ritagli allineati a 224 × 224 pixel.

Il notebook salva le predizioni per campione e le metriche aggregate, per
campione e per gruppo geografico. Se la sessione si interrompe, può riprendere
dalla stessa cartella di risultati con la stessa configurazione.

## Addestramento supervisionato

Esporta il notebook con `python scripts/export_kaggle_training.py`. Collega
SNOWED e avvia l'unica cella con GPU e Internet. Addestra prima il decoder
con encoder congelato, poi encoder e decoder insieme, con la stessa
inizializzazione. Le due prove usano i 3.034 ritagli di training e selezionano
i checkpoint sui 650 ritagli di validation per IoU acqua. Gli output
contengono metriche, migliori checkpoint e stato di ripresa per epoca.

Per fare solo il fine-tuning completo con l'U-Net TerraTorch, esporta con
`python scripts/export_kaggle_training.py --recipe unet`. Questa variante
usa AdamW con LR massimo `2e-5` per tutta la rete e Dice loss sulle due
classi. Le metriche e i checkpoint sono salvati in una cartella dedicata.
