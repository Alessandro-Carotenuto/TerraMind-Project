# Piano operativo TerraMind su SNOWED

Documento di lavoro per Alessandro e per il modello che lo assisterà nell'implementazione. Stato iniziale: progetto definito concettualmente; codice, download, training e misure ancora da eseguire. Data: 21 novembre 2026.

## 1. Obiettivo e decisioni già prese

Confrontare TerraMind senza addestramento su SNOWED con TerraMind adattato usando il training set di SNOWED. Entrambi vengono valutati sulle identiche immagini e sugli identici pixel validi del test set, con etichette acqua/terra.

- Dataset principale: SNOWED. m-Cashew resta la seconda opzione, fuori dagli esperimenti iniziali.
- Input Sentinel-2 per il confronto principale: Level-2A (L2A), usando `sample_2A.npy` nei tre bracci dell'esperimento.
- Modello desiderato: TerraMind 1.0 Base. Si verifica prima la fattibilità sulla GPU disponibile; se necessario si usa Small per l'intero confronto principale.
- Sviluppo e versionamento: repository GitHub. Esecuzione GPU: Kaggle, se le risorse disponibili sono sufficienti.
- Esperimento principale: zero-shot → encoder congelato con decoder addestrato → fine-tuning di encoder e decoder.
- Estensione successiva: distillare il migliore modello supervisionato in un modello più piccolo.
- Nessun risultato positivo è presupposto. Anche un miglioramento nullo o un peggioramento è un risultato da documentare.

Zero-shot significa nessun addestramento sui dati annotati di SNOWED. Non significa che si possa dimostrare l'assenza di quelle località dal pretraining globale di TerraMind.

**Distinzione essenziale:** nel confronto zero-shot/fine-tuning cambiano anche il percorso di produzione dell'output e il decoder: prima generazione LULC, poi decoder supervisionato acqua/terra. Il risultato misura il beneficio dell'adattamento del sistema. Il confronto encoder congelato/fine-tuning, a decoder uguale, serve a misurare il contributo dell'aggiornamento dell'encoder.

## 2. Riferimenti e fatti da usare

SNOWED contiene immagini Sentinel-2 e maschere acqua/terra costruite da dati costieri NOAA. Il paper descrive 4.334 immagini da 256×256 pixel, 13 bande, metadati della scena e una maschera di classificazione Sentinel-2 ausiliaria. L'archivio v2 è indicato come 6,8 GB. Il paper usa uno split casuale 80/20 per il proprio esempio U-Net: non considerarlo automaticamente un test geografico ufficiale. Gli autori segnalano anche maschere incomplete in alcune immagini. Verificare sempre cosa contiene effettivamente l'archivio scaricato. [Paper SNOWED](https://pmc.ncbi.nlm.nih.gov/articles/PMC10181759/), [archivio v2](https://zenodo.org/records/8112715).


Ispezione del dataset locale (`data/SNOWED/`, versione 2): presenti 4.334 cartelle campione. Tutte contengono `sample_1C.npy`, `sample_2A.npy`, `label.npy`, `scene_classification.npy` e `metadata.pkl`; le due immagini sono associate allo stesso campione e condividono la maschera `label.npy`. Nei campioni 0000, 2167 e 4333, `sample_1C.npy` ha forma 256x256x13 (`uint16`), `sample_2A.npy` 256x256x12 (`uint16`), e le due maschere 256x256 (`uint8`). Il README del dataset definisce `label.npy` con 1=acqua e 0=terra; `scene_classification.npy` è la classificazione ausiliaria Sentinel-2.

TerraMind dispone di versioni Tiny, Small, Base e Large, di encoder per fine-tuning e di modelli generativi. La generazione richiede i tokenizer di uscita e gli input completi nel formato previsto; le versioni piccole non eliminano il costo dei decoder generativi. [Guida TerraTorch](https://torchgeo.org/terratorch/1.2.2/guide/terramind/).

La LULC di TerraMind include acqua, alberi, vegetazione allagata, colture, costruito, terreno nudo, neve/ghiaccio, nuvole, rangeland e nessun dato. Gli ID effettivi vanno letti dalla versione usata: non presumere che coincidano con i codici originali ESRI. [Tokenizer LULC ufficiale](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-Tokenizer-LULC).

Usare come riferimenti di implementazione il [repository IBM](https://github.com/IBM/terramind), il [notebook generativo](https://github.com/IBM/terramind/blob/main/notebooks/terramind_generation.ipynb), la [configurazione supervisionata di esempio](https://github.com/IBM/terramind/blob/main/configs/terramind_v1_base_sen1floods11.yaml) e il [checkpoint Base](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-base). Sono esempi da adattare a SNOWED, non esperimenti SNOWED già pronti.

Le scelte numeriche nelle sezioni seguenti sono impostazioni iniziali proposte per questo progetto, non risultati del paper né garanzie di compatibilità con ogni versione delle librerie.


Verifica dell’ordine canali (29 novembre 2026): `sample_2A.npy` ha forma `(256, 256, 12)` e tipo `uint16`; l’esempio SNOWED usa gli indici `[3, 2, 1]` per il true color, confermando `1=B02`, `2=B03`, `3=B04`. TerraTorch 1.2.10 documenta l’ordine S2L2A `B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B11, B12`; Copernicus conferma che L2A esclude B10. In [Verifications.ipynb](Verifications.ipynb) ho confrontato 200 coppie SNOWED 1C/2A selezionate con seed 42. La mappa empirica da indici 2A a indici 1C è `[0, 1, 2, 3, 4, 5, 6, 7, 12, 8, 10, 11]`, con correlazione media `0,9955`; l’ipotesi di mantenere l’ordine 1C eliminando solo il canale 9 ottiene `0,9705`. Il risultato supporta fortemente l’ordine 2A documentato da TerraTorch. È una verifica sulle coppie salvate nel dataset, non un confronto diretto col prodotto L2A sorgente completo; mantenere questa provenienza esplicita. I valori sono riflettanza scalata circa ×10.000 (il campione controllato arriva a 10.296): non dividere per 10.000 prima del modello. Per la generazione usare `standardize=True`; per gli altri percorsi applicare una sola volta le statistiche per banda TerraMind della configurazione ufficiale, fissandole nel progetto. [Bande pre-addestrate TerraTorch 1.2.10](https://torchgeo.org/terratorch/1.2.10/guide/terramind/), [specifica Copernicus L2A](https://sentinels.copernicus.eu/data-products/-/asset_publisher/fp37fc19FN8F/content/id/4715416), [configurazione IBM con statistiche](https://github.com/IBM/terramind/blob/main/configs/terramind_v1_base_tim_lulc_sen1floods11.yaml), [uso di `standardize=True`](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-base).

Per LULC, la scheda ufficiale elenca le classi nell'ordine No data, acqua, alberi, vegetazione allagata, colture, costruito, terreno nudo, neve/ghiaccio, nuvole, rangeland; il paper TerraMesh dichiara codici 0–9. Questo implica con buona confidenza `0 = no data`, `1 = acqua`, …, `9 = rangeland`, ma non ho trovato una tabella ufficiale che associ esplicitamente ogni ID al nome. Segnare quindi `acqua=1` come mapping provvisorio e confermarlo nello smoke test decodificando un output; nella metrica primaria non modificare la maschera comune usando le predizioni: sui pixel validi, no-data va ricodificato come non-acqua; riportare anche la sua frequenza (copertura) e, solo come analisi secondaria, una metrica selettiva sui pixel coperti. [Scheda ufficiale tokenizer LULC](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-Tokenizer-LULC), [tabella TerraMesh](https://openaccess.thecvf.com/content/CVPR2025W/EarthVision/papers/Blumenstiel_TerraMesh_A_Planetary_Mosaic_of_Multimodal_Earth_Observation_Data_CVPRW_2025_paper.pdf).

Versioni candidate da fissare dopo lo smoke test: `terratorch==1.2.14` (ultima versione PyPI verificata il 23 novembre 2026); checkpoint Base `ibm-esa-geospatial/TerraMind-1.0-base` alla revisione `fb96c70d0a5f68dcc44030b89cbfd8ec3fb0c67a` (SHA-256 dei pesi `83c3a0938067c83867a46e564443c2fa38383bf4f966d931b11cb025b847d7ec`); tokenizer LULC alla revisione `af6b7c73a36994e25df156e793901969efe88ec9` (SHA-256 dei pesi `0e318c41490b472897b328256227c049aba8c1671a88c1ef3a1fa5026b3e0fd3`). Le revisioni e i checksum sono da registrare nei file di configurazione e nel manifest di ogni run. [TerraTorch su PyPI](https://pypi.org/project/terratorch/1.2.14/), [revisione del checkpoint Base](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-base/commit/fb96c70d0a5f68dcc44030b89cbfd8ec3fb0c67a), [revisione del tokenizer LULC](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-Tokenizer-LULC/commit/af6b7c73a36994e25df156e793901969efe88ec9).

## 3. Preparare il repository

Creare un repository, ad esempio `terramind-snowed`. Il codice deve vivere in moduli Python; il notebook Kaggle deve limitarsi a installazione, collegamento ai dati ed esecuzione.

Struttura proposta, da implementare progressivamente:

```text
terramind-snowed/
  README.md
  PLAN.md                         # questo documento
  pyproject.toml
  requirements-lock.txt
  .gitignore
  configs/
    data.yaml
    evaluation.yaml
    zeroshot.yaml
    frozen.yaml
    finetune.yaml
    ablations/
    distillation/                 # seconda fase
  notebooks/
    kaggle_runner.ipynb
  src/terramind_snowed/
    data.py                       # caricamento e controlli
    preprocessing.py
    splits.py
    models.py
    zeroshot.py
    train.py
    evaluate.py
    metrics.py
    visualize.py
    distill.py                    # seconda fase
  scripts/
    download_data.py
    audit_data.py
    make_splits.py
    smoke_test.py
    benchmark.py
    build_report.py
  tests/
    test_label_mapping.py
    test_splits.py
    test_metrics.py
    test_preprocessing.py
  manifests/
  reports/
  runs/                           # escluso da Git
```

Azioni:

1. Copiare il piano in `PLAN.md` e descrivere nel README domanda sperimentale e stato corrente.
2. Escludere da Git dati, archivi, checkpoint, cache, segreti e risultati voluminosi.
3. Versionare configurazioni, manifest senza dati sensibili, metriche aggregate e piccole figure consentite dalla licenza dei dati.
4. Separare licenza del codice, licenza dei dati e licenze dei pesi; conservare l'attribuzione richiesta. Verificare le condizioni prima di ridistribuire dati o esempi.
5. Fare un commit dopo ogni fase funzionante. Ogni run deve registrare il commit del codice.

**Completato quando:** repository importabile, struttura minima presente, nessun dato pesante incluso.

## 4. Preparare Kaggle e congelare l'ambiente

1. Verificare nell'account disponibilità della GPU, accesso Internet, spazio e limiti della sessione. Non progettare sulla base di una quota gratuita presunta.
2. Clonare il repository nel notebook e selezionare un commit preciso.
3. Installare versioni compatibili di PyTorch, TerraTorch e dipendenze del percorso generativo. Partire dagli esempi ufficiali e bloccare le versioni solo dopo lo smoke test.
4. Registrare Python, CUDA, GPU, memoria GPU, versioni delle librerie, revisioni Hugging Face dei pesi e tokenizer.
5. Separare directory dei dati e directory degli output; renderle configurabili. Su Kaggle verificare i percorsi reali degli input montati e scrivere gli output nell'area scrivibile.
6. Conservare i checkpoint attraverso gli output salvati della sessione o altro spazio persistente consentito. Verificare il recupero da una nuova sessione prima di un training lungo.
7. Per un repository privato usare i segreti dell'ambiente; non inserire token nel notebook o negli output.

Checkpoint di ripresa: pesi, ottimizzatore, scheduler, scaler della precisione mista, epoca/step, seed e stato dei generatori casuali. Salvare un checkpoint `last` e uno `best` scelto sulla validation.

**Completato quando:** una nuova sessione importa il progetto, carica un modello e legge/scrive un piccolo artefatto persistente. Consultare la [documentazione Kaggle](https://www.kaggle.com/docs/notebooks) per i controlli correnti dell'ambiente.

## 5. Scaricare e verificare SNOWED

1. Scaricare la versione scelta dal record ufficiale; registrare URL, versione, data e checksum, poi verificare l'integrità dell'archivio.
2. Conservare una copia grezza immutata. Salvare ogni trasformazione in una directory separata.
3. Elencare i file e capire formato, nomi delle variabili, associazione immagine/maschera e struttura dei metadati. Non inventare un loader basato sul solo titolo del dataset.
4. Verificare numero effettivo di campioni, dimensioni, ordine degli assi, dtype, bande, valori delle etichette, NaN/Inf e pixel senza dato.
5. Verificare livello del prodotto: la documentazione descrive acquisizioni L1C. Confermare dai metadati dell'archivio e usare la modalità TerraMind corrispondente. Non trattare L1C come L2A eliminando semplicemente una banda.
6. Accertare la codifica acqua/terra visualizzando immagine e maschera. Ricodificare internamente in `0=terra`, `1=acqua`, `255=ignore`, indipendentemente dalla codifica sorgente.
7. Estrarre per ogni campione scena Sentinel-2, tile, data, posizione del ritaglio e coordinate/ingombro dove ricostruibili.
8. Calcolare duplicati esatti, frazione d'acqua, frazione di pixel validi e statistiche per banda.
9. Visualizzare almeno 30 esempi del materiale di sviluppo, distribuiti tra scene e frazioni d'acqua diverse: RGB, maschera e contorno sovrapposto.

Produrre `manifests/samples.csv` con almeno: `sample_id`, percorsi, checksum, scena, tile, data, posizione/footprint, gruppo geografico, percentuale acqua, percentuale valida, eventuali problemi.

Non correggere etichette perché un modello non è d'accordo. Definire prima criteri oggettivi per file illeggibili, maschere impossibili, dati mancanti e disallineamento. Per le annotazioni imperfette conservare un registro; eventuali correzioni devono essere un esperimento separato e documentato.

**Completato quando:** ogni immagine ha una maschera allineata, il significato delle bande è noto e il report di qualità permette di ricostruire tutte le esclusioni.

## 6. Creare train, validation e test geografici

Obiettivo concordato: misurare la generalizzazione a zone geografiche mai viste in training. Quote obiettivo: 70% train, 15% validation e 15% test; la separazione geografica ha priorità sulle quote esatte.

Audit dei metadati: 4.334 campioni, 212 tile MGRS e offset x/y multipli di 256 pixel. Ho trovato 301 posizioni identiche (stesso tile e stesso offset) presenti in date diverse, per 622 campioni: uno split casuale per campione avrebbe messo immagini dello stesso luogo sia in training sia in test. Il README locale SNOWED descrive l’offset come x,y; ogni crop è 256×256 pixel a 10 m.

Il margine geografico iniziale concordato è 10 km tra i bordi dei crop. Lo script ricostruisce i centri da tile MGRS e offset, usando la trasformazione inversa UTM WGS84. Per coprire l’estensione dei crop (raggio massimo 1,81 km per campione) e conservare un margine operativo, unisce nello stesso gruppo i campioni i cui centri distano fino a 14,0004 km. I gruppi sono componenti connesse: anche le acquisizioni ripetute e i tile adiacenti collegati da campioni vicini restano nello stesso split. La griglia MGRS nominale può differire dall’origine precisa del prodotto Sentinel; il calcolo include un cuscinetto di 380 m e i risultati sono riportati come stime conservative, non come geolocalizzazione catastale. Fonti: [README SNOWED locale](data/README.txt), [metadati SNOWED](https://pmc.ncbi.nlm.nih.gov/articles/PMC10181759/), [specifiche Copernicus dei tile](https://s2.pages.eopf.copernicus.eu/msi/s2msi/main/PDFS_ADFS/L1/PDFS_S2_MSI_L1C.html).

Assegnazione generata con seed 42, mantenendo interi i gruppi e bilanciando le quote dei campioni e la frazione di pixel acqua. Risultato:

| Split | Campioni | Gruppi geografici | Pixel acqua |
|---|---:|---:|---:|
| Train | 3.034 (70,00%) | 145 | 67,09% |
| Validation | 650 (15,00%) | 89 | 64,52% |
| Test | 650 (15,00%) | 71 | 66,97% |

Sono stati creati 305 gruppi (mediana 3 campioni, massimo 200). Le distanze minime conservative stimate tra gli ingombri dei crop sono 11,332 km train-validation, 10,874 km train-test e 10,924 km validation-test: tutte superano il margine concordato di 10 km. I conteggi sono vicini alle quote obiettivo; la dimensione dei gruppi geografici impedisce di imporre quote identiche in generale.

Artefatti riproducibili:

- `scripts/make_snowed_splits.py`: ricostruisce i gruppi, assegna gli split e controlla i margini. Il comando predefinito è `python scripts/make_snowed_splits.py`; per sostituire intenzionalmente gli output esistenti serve `--force`.
- `manifests/snowed_geographic_split.csv`: una riga per campione, con split, gruppo, percorsi, tile, data, offset e coordinate del centro.
- `manifests/snowed_geographic_split.json`: parametri, conteggi, distanze minime e SHA-256 del CSV. SHA-256 CSV: `7e91786936e71942901c43e7a63c23b28f2e32d298cd5512b22e5d73244cd3f8`; SHA-256 script: `cf3426e7cce951211b681fd6d204e7a59c0752616ae10b4053b5ebda2e4deaf0`. Versioni ambiente: Python 3.11.7, NumPy 1.24.4, SciPy 1.11.4.

Controlli eseguiti: 4.334 ID unici; tutti i percorsi immagine/etichetta presenti; nessun gruppo assegnato a più split; distanze ricalcolate dal CSV coerenti col riepilogo; SHA-256 verificato. Il test resta bloccato per selezione di soglie, checkpoint e iperparametri; la frazione acqua è stata usata soltanto nel bilanciamento aggregato iniziale.

I sottocampioni annidati del training per le ablation (10%, 25%, 100%) si creano in seguito, scegliendo gruppi interi e riportando le percentuali effettive.

**Completato quando:** esistono tre split verificati, il margine tra gli ingombri è documentato e il manifest è congelato prima degli esperimenti.

## 7. Fissare input, geometria e ricodifica delle classi

### Input

Per l'input L2A principale usare i 12 canali in questo ordine: B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B11, B12. La corrispondenza è stata verificata empiricamente su 200 coppie SNOWED 1C/2A e confrontata con l'ordine TerraTorch; dettagli e limite della verifica in [Verifications.ipynb](Verifications.ipynb). L'archivio non nomina direttamente ogni banda e non è stato confrontato il prodotto L2A sorgente completo.

I valori locali sono salvati come riflettanza scalata circa ×10.000. Non convertirli in [0, 1] per l'input del modello. Per generazione impostare la standardizzazione integrata (`standardize=True`); per fine-tuning e encoder congelato usare le statistiche TerraMind per banda della configurazione, applicandole una sola volta.

Il mapping LULC da provare nello smoke test è `0 = no data`, `1 = acqua`, `2 = alberi`, `3 = vegetazione allagata`, `4 = colture`, `5 = costruito`, `6 = terreno nudo`, `7 = neve/ghiaccio`, `8 = nuvole`, `9 = rangeland`. Non considerare confermato il mapping semantico finché la decodifica del tokenizer non è controllata. Per lo zero-shot, mantenere la stessa maschera di valutazione degli altri metodi: sui pixel validi, ricodificare no-data come non-acqua senza escludere pixel. Riportare la frequenza no-data (copertura) e, separatamente, un eventuale punteggio selettivo sui pixel coperti.
- Non usare normalizzazioni min-max per singola immagine.
- Conservare la riflettanza prima della standardizzazione per gli indici spettrali.
- Usare lo stesso trattamento radiometrico per zero-shot, encoder congelato e fine-tuning.

### Geometria

Primo tentativo: mantenere i 256×256 pixel originali e verificare che entrambi i percorsi TerraMind li supportino correttamente. Se il percorso generativo richiede la geometria di esempio 224×224, scegliere prima degli esperimenti una soluzione comune e documentata: ritaglio centrale fisso per tutti i metodi, oppure inferenza a finestre che ricostruisca l'intera immagine. Per il progetto iniziale il ritaglio comune è più semplice; il risultato andrà dichiarato come valutazione sui ritagli centrali.

Non confrontare una predizione su 224×224 con una metrica calcolata sul campo visivo originale 256×256. Non interpolare maschere di classe con bilineare; usare nearest-neighbor. Se serve ridimensionare logits/probabilità, interpolarli prima della decisione finale e documentarlo.

### Ricodifica primaria

| Uscita LULC TerraMind | Classe binaria primaria |
|---|---|
| Acqua | 1, acqua |
| Alberi, colture, costruito, terreno nudo, rangeland | 0, terra/non acqua |
| Vegetazione allagata, neve/ghiaccio | 0, non acqua aperta |
| Nuvole o nessun dato predetti | 0 nella regola binaria; registrare anche la frequenza di queste uscite |

Questa è una regola operativa da fissare prima dei risultati, non un'equivalenza perfetta tra tassonomie. La sensibilità alla vegetazione allagata verrà analizzata a parte.

**Mai escludere pixel dalla metrica in base alla predizione di TerraMind.** La maschera valida deriva soltanto da dati/etichette e da criteri di qualità esterni fissati prima, ed è identica per tutti i metodi. Se una predizione è nuvola su un pixel di acqua valido, con la regola scelta viene contata come errore. Riportare separatamente la percentuale di predizioni nuvola/nessun dato per rendere visibile il problema.

Se si usa una maschera cloud esterna fornita dal dataset, applicare lo stesso criterio a training e valutazione e a tutti i modelli; registrare quanti pixel vengono esclusi. Non aggiungere una maschera diversa per ciascun metodo.

**Completato quando:** un test verifica ordine/scala delle bande, mapping degli ID, allineamento geometrico e identità della maschera valida tra metodi.

## 8. Costruire e verificare le metriche prima del training

Metrica primaria: IoU dell'acqua, ottenuta sommando TP, FP e FN su tutti i pixel validi del test. Riportare anche IoU terra, mIoU delle due classi, precision, recall e F1 acqua.

- Affiancare la media per area geografica, così una scena con molti ritagli non domina tutta la lettura del risultato.
- Definire cosa succede per classi assenti: denominatore nullo significa metrica non definita, non automaticamente 1. Escluderla dalle medie appropriate e riportare il numero dei casi.
- Salvare conteggi di confusione per immagine e per gruppo, non soltanto una media finale.
- Facoltativo: boundary F1 con tolleranza fissa di 2 pixel, indicandone l'equivalente metrico solo se si mantiene la griglia originale. Evitare che i bordi artificiali del ritaglio diventino coste.
- Per i confronti finali stimare intervalli di confidenza con bootstrap appaiato dei gruppi geografici, non dei singoli pixel. Usare ad esempio 1.000 ricampionamenti con seed registrato. Se i gruppi sono pochi, evidenziare l'incertezza della stima.

Test minimi con maschere sintetiche: predizione perfetta, completamente sbagliata, tutta terra, pixel ignore, classe assente. Un batch senza pixel validi deve essere gestito esplicitamente.

**Completato quando:** le metriche restituiscono valori attesi su esempi controllabili a mano.

## 9. Smoke test e scelta della taglia

Eseguire su 4–8 immagini del training:

1. Generazione di una sola modalità: LULC. Non caricare decoder DEM/SAR inutilizzati.
2. Forward del modello supervisionato e un passo backward.
3. Inferenza dopo salvataggio e ricaricamento del checkpoint.
4. Misura di memoria GPU di picco e tempo per batch, dopo riscaldamento.
5. Controllo di output finiti, dimensioni corrette e plausibilità visiva.

Provare Base con batch fisico 1, precisione mista compatibile con la GPU e accumulo dei gradienti. Se necessario usare activation checkpointing dove supportato. L'accumulo aumenta il batch effettivo ma non risolve un modello che non entra in memoria neppure con una sola immagine.

Se Base non è praticabile per il fine-tuning previsto, scegliere Small per tutti gli esperimenti principali. Un confronto Base zero-shot/Small fine-tuned può essere riportato come confronto tra sistemi, ma non come il prima/dopo della stessa taglia.

Stimare i costi sulla GPU reale: secondi per epoca, costo della validation, inferenza generativa e numero di run pianificati. Decidere qui se eseguire il piano minimo oppure esteso.

**Completato quando:** il modello scelto può eseguire generazione e training, ed esiste una stima misurata del costo del progetto.

## 10. Baseline senza fine-tuning TerraMind

### B0 e B1 — Indici spettrali

Implementare due baseline leggere usando le bande identificate dai metadati:

- NDWI = (verde − NIR) / (verde + NIR).
- MNDWI = (verde − SWIR1) / (verde + SWIR1).

Usare una gestione numerica esplicita dei denominatori prossimi a zero. Misurare prima la soglia fissa 0. Una variante con soglia scelta sulla validation è ammessa, ma va chiamata baseline calibrata e mantenuta distinta da quella fissa. Non richiede training neurale.

### Z0 — TerraMind zero-shot

1. Caricare taglia, revisione e tokenizer fissati nello smoke test.
2. Fornire la modalità reale del dataset e generare soltanto LULC.
3. Impostare modalità evaluation e disabilitare i gradienti.
4. Fissare seed e parametri generativi; usare inizialmente i valori dell'esempio ufficiale verificato, registrandoli esplicitamente.
5. Convertire la mappa nelle due classi con il mapping primario.
6. Verificare il percorso su training/validation, poi congelare il metodo.
7. Salvare le uscite LULC originali e le predizioni binarie per evitare di dover rigenerare tutto nelle analisi successive.

La generazione può essere stocastica. Nella valutazione finale ripetere Z0 con tre seed generativi se il costo lo permette; altrimenti usare un seed fissato e dichiarare che la variabilità generativa non è stata stimata. Non scegliere il seed con il miglior punteggio.

Il test zero-shot può essere calcolato insieme agli altri metodi alla fine. Se viene calcolato prima, tenere i risultati sigillati e non usarli per modificare il protocollo.

**Completato quando:** baseline riproducibili, mapping verificato e predizioni memorizzabili senza ambiguità.

## 11. Training supervisionato con encoder congelato

Costruire TerraMind come encoder e aggiungere un decoder di segmentazione a due logits per pixel. Scegliere un solo decoder supportato dalla versione installata e mantenerlo identico negli esperimenti supervisionati TerraMind. Partire da una configurazione ufficiale compatibile; per batch molto piccoli preferire un decoder che non dipenda da statistiche BatchNorm instabili.

Esperimento F0:

- Encoder preaddestrato completamente congelato, in modalità evaluation.
- Decoder inizializzato casualmente e addestrato.
- Input completo Sentinel-2.
- Stesse trasformazioni e loss previste per il fine-tuning.

Non chiamare F0 zero-shot: sta usando le etichette SNOWED. Non memorizzare features in una cache che elimini accidentalmente le augmentation previste; per il primo progetto evitare questa ottimizzazione.

Prima di un training completo, provare a sovra-adattare 4–8 esempi di training senza augmentation. La loss deve scendere nettamente e le maschere devono avvicinarsi alle etichette. Se non succede, controllare dati, classi, gradienti e decoder prima di spendere GPU.

**Completato quando:** soltanto il decoder cambia durante F0, e il piccolo esperimento di sovra-adattamento funziona.

## 12. Fine-tuning e impostazioni iniziali

Esperimento T0: stessa architettura supervisionata di F0, encoder inizializzato dagli stessi pesi preaddestrati e decoder inizializzato con lo stesso seed, ma encoder e decoder entrambi addestrabili. Per il confronto principale non iniziare T0 dal decoder già allenato in F0: introdurrebbe un vantaggio di budget e una variabile aggiuntiva.

| Parametro | Impostazione iniziale proposta |
|---|---|
| Ottimizzatore | AdamW |
| Learning rate encoder | 1e-5 |
| Learning rate decoder | 1e-4; stessa impostazione iniziale in F0 |
| Weight decay | 0,01, con esclusioni coerenti per bias/normalizzazioni |
| Loss | 0,5 cross-entropy + 0,5 Dice acqua, entrambe sui pixel validi |
| Batch effettivo | 8, con batch fisico adattato alla memoria |
| Precisione | Mista, solo dopo averne verificato la stabilità |
| Epoche massime | 30 |
| Arresto anticipato | 6 validation consecutive senza miglioramento |
| Selezione checkpoint | Massima IoU acqua sulla validation |
| Scheduler | Warmup nel primo 5% degli step, poi cosine decay |
| Gradient clipping | Norma massima 1 |
| Augmentation | Flip orizzontale/verticale e rotazioni di multipli di 90° |
| Seed training | 17, 42, 123 per i risultati consolidati |

Applicare le trasformazioni geometriche identiche a immagine, etichetta e maschera valida. Evitare inizialmente color jitter RGB sulle bande multispettrali. Validation e test non hanno augmentation casuali.

Una piccola ricerca del learning rate può provare fattori 0,3 / 1 / 3 attorno ai valori iniziali, solo su validation e con budget comparabile per F0/T0. Registrare tutti i tentativi, anche quelli falliti. Dopo la selezione fissare la ricetta prima delle repliche finali.

Salvare ad ogni epoca loss, metriche validation, learning rate, tempo, memoria e percentuale di pixel validi. Scegliere il checkpoint migliore sulla validation, mai l'epoca che dà il miglior risultato sul test.

## 13. Piano delle ablation

Una ablation cambia una scelta alla volta e mantiene costanti split, maschere, decoder, geometria e protocollo di valutazione. I confronti fra modelli con capacità diverse vanno chiamati confronti tra sistemi.

| ID | Domanda | Confronto | Priorità e costo |
|---|---|---|---|
| A1 | Aggiornare l'encoder aiuta? | F0 congelato vs T0 fine-tuning, decoder identico | Essenziale; 3 seed per metodo, 6 training in totale |
| A2 | Quante annotazioni servono? | T0 con 10%, 25%, 100% del training, validation/test identici | Prima estensione; 2 run aggiuntivi con un seed, il 100% si riusa |
| A3 | Le augmentation aiutano? | T0 standard vs T0 senza flip/rotazioni | 1 run aggiuntivo iniziale |
| A4 | Quanto conta il pretraining? | T0 pretrained vs stessa architettura da inizializzazione casuale | Facoltativa e costosa; stesso budget iniziale, eventuale tuning dichiarato |
| A5 | Quanto conta il mapping LULC? | Z0 con vegetazione allagata → terra vs → acqua | Economica; ricodifica delle stesse uscite memorizzate |
| A6 | Il costo generativo cambia il risultato? | Z0 con due valori di passi generativi, ad esempio 10 e 25 se supportati | Facoltativa; nuova inferenza, stessi seed e immagini |
| A7 | Bastano le bande RGB? | T0 tutte le bande vs T0 usando il sottoinsieme RGB | Facoltativa; configurazione bande supportata, soltanto ramo supervisionato |
| A8 | TiM dà un vantaggio? | T0 vs variante TiM LULC, stesso decoder e split | Ultima priorità; maggiori costi e percorso diverso |

Per A2 dichiarare il budget: a epoche uguali il 10% usa meno aggiornamenti. Il grafico misura allora qualità e costo con meno dati. Se si vuole isolare meglio l'effetto del numero di etichette, aggiungere una variante a numero di optimizer step uguale, ripetendo il sottoinsieme piccolo, e riportare le due convenzioni separatamente.

Per A4 un training casuale peggiore a budget ridotto dimostra un vantaggio a quel budget, non il massimo raggiungibile da quel modello. Una U-Net diversa da TerraMind non sostituisce questo controllo di inizializzazione.

Per A5 fissare la variante primaria prima di vedere il test e presentare entrambe come analisi di sensibilità; non scegliere a posteriori la mappa con il miglior test. Per A7 non riempire a zero le bande mancanti fingendo di avere gli input originali: usare la selezione di bande supportata e documentare l'adattamento. La generazione e TiM richiedono verifiche specifiche sugli input completi.

Per A3/A4/A7/A8 una sola run serve a esplorare: un vantaggio piccolo non è una conclusione robusta. Se il risultato diventa centrale per il report, ripetere i due bracci con gli stessi tre seed.

**Ordine minimo:** B0/B1 e Z0 → F0/T0 con seed 42 → correzione di eventuali bug → protocollo bloccato → F0/T0 con seed 17 e 123. A2 e A3 vengono prima delle estensioni più costose.

## 14. Valutazione finale e analisi degli errori

1. Congelare configurazioni, mapping, checkpoint selezionati, split e codice di valutazione.
2. Eseguire tutti i metodi sul test bloccato, senza augmentation e sullo stesso campo visivo.
3. Riportare risultati per seed e media ± deviazione standard dei seed. Tenere distinta questa variabilità dall'intervallo bootstrap tra aree geografiche.
4. Calcolare anche la differenza appaiata di IoU tra F0/T0 e Z0/T0, con incertezza per gruppi quando fattibile.
5. Mostrare RGB, etichetta, zero-shot, encoder congelato, fine-tuning e mappa degli errori nelle stesse figure.
6. Scegliere alcuni esempi con seed fisso e aggiungere casi di maggiore miglioramento e peggioramento, esplicitando la selezione. Non mostrare soltanto i migliori.
7. Analizzare coste complesse, acqua torbida, ombre, piccole insenature, vegetazione presso l'acqua ed etichette incomplete.
8. Riportare quanti pixel e gruppi vengono realmente valutati e la frequenza delle uscite zero-shot nuvola/nessun dato.

Non confrontare direttamente il numero ottenuto con il risultato del paper SNOWED se cambiano split, metrica o preprocessing. Descrivere il proprio protocollo e usare come riferimento quantitativo i metodi eseguiti sullo stesso test.

Se emergono bug dopo l'apertura del test, documentarli e rieseguire tutti i metodi coinvolti. Nuove scelte guidate dagli errori del test sono analisi esplorative; per una nuova valutazione indipendente serve un altro holdout.

## 15. Distillazione dopo il confronto principale

Iniziare soltanto quando T0/F0 e metriche sono stabili. Il teacher viene scelto sulla validation, prima di consultare i risultati di test. Il teacher è congelato durante la distillazione.

Student proposto: una U-Net compatta inizializzata casualmente, con lo stesso insieme di bande e due logits per pixel. Un piccolo student da zero permette un confronto semplice e controllato; annotare architettura e parametri esatti.

Due esperimenti indispensabili:

- S0: student addestrato soltanto con le etichette SNOWED.
- S1: student identico, addestrato con etichette SNOWED e distribuzioni del teacher.

Per ogni seed usare la stessa inizializzazione dello student, stessi dati, augmentation, ottimizzatore, durata massima e budget di tuning. Iniziare con un seed; consolidare con tre seed se si intende sostenere un beneficio della distillazione.

Loss proposta:

```text
L_supervisionata = 0.5 * CE(student, label) + 0.5 * Dice(student, label)
L_KD = T^2 * KL(softmax(teacher_logits / T) || softmax(student_logits / T))
L_totale = (1 - alpha) * L_supervisionata + alpha * L_KD
default iniziale: T = 2, alpha = 0.5
```

Mediare entrambe le loss sui medesimi pixel validi, dopo aver allineato la risoluzione dei logits. Il teacher deve vedere la stessa immagine trasformata dello student. Se si memorizzano le predizioni del teacher, applicare coerentemente le trasformazioni a immagine e soft target; per evitare errori iniziare con inferenza del teacher nel training loop, se entra in memoria.

Il teacher genera target soltanto sul training per l'addestramento dello student. Validation serve alla selezione, test solo alla valutazione finale. Nessun apprendimento transduttivo dal test.

Ablation della distillazione, in ordine:

1. S0 vs S1: obbligatoria per attribuire un effetto alla distillazione.
2. Se c'è budget, alpha 0,25 / 0,5 / 0,75 con temperatura fissa, selezione su validation.
3. Solo successivamente, T=1 / 2 / 4 con alpha fissato.

Non eseguire automaticamente l'intera griglia. Un teacher maggiore non garantisce che S1 batta S0. Se S1 peggiora, riportarlo e verificare prima allineamento, loss e qualità del teacher.

## 16. Misurare costo e velocità

Confrontare teacher supervisionato, student S0 e student S1 sulla stessa GPU e sugli stessi input. Il generatore zero-shot viene misurato separatamente perché include i tokenizer e più passaggi.

- Parametri totali, parametri addestrabili e dimensione del checkpoint.
- Memoria GPU massima separata per training e inferenza.
- Latenza batch 1 dopo warmup, con sincronizzazione CUDA e un numero sufficiente di ripetizioni, ad esempio 100.
- Mediana e p95 della latenza, oltre al throughput per batch dichiarato.
- Stessa precisione, stessa dimensione input e trasferimenti dati trattati allo stesso modo.
- Distinguere tempo del solo modello da tempo completo comprendente lettura e preprocessing.
- Tempo totale di training e costo aggiuntivo di generazione dei target del teacher.

Se l'obiettivo è usare lo student sul portatile, misurare anche la latenza CPU direttamente su quel portatile. Non estrapolarla dalle misure GPU.

## 17. Tracciamento degli esperimenti e recupero

Ogni run deve avere una cartella contenente configurazione risolta, commit, ambiente, seed, identificativo e checksum dello split, revisione pesi/tokenizer, log, metriche per epoca, checkpoint migliore e ultimo checkpoint.

Le predizioni salvate devono essere indicizzate per `sample_id`, con geometria e mapping associati. Il programma deve evitare di sovrascrivere silenziosamente una run diversa. Il report deve poter essere ricostruito dai file delle metriche.

Prima di lasciare una sessione Kaggle:

1. Verificare l'esistenza dei checkpoint e degli output necessari.
2. Salvare una versione persistente degli output.
3. Annotare cosa è terminato e il prossimo comando/fase da eseguire.
4. Verificare in una nuova sessione almeno una volta che il resume riparta dallo step previsto.

## 18. Risultati da pubblicare nel repository

README finale con domanda, dataset/versione, split geografico, mapping, architetture, istruzioni riproducibili, tabella risultati e limiti effettivi. Spiegare chiaramente che il decoder supervisionato è diverso dal decoder generativo iniziale.

Tabella principale proposta:

| Metodo | Etichette SNOWED usate nel training | Encoder aggiornato | IoU acqua | mIoU | F1 acqua | Latenza | Memoria |
|---|---|---|---|---|---|---|---|
| NDWI/MNDWI soglia fissa | No | Non applicabile | da misurare | da misurare | da misurare | da misurare | da misurare |
| TerraMind zero-shot | No | No | da misurare | da misurare | da misurare | da misurare | da misurare |
| TerraMind congelato + decoder | Sì | No | da misurare | da misurare | da misurare | da misurare | da misurare |
| TerraMind fine-tuned | Sì | Sì | da misurare | da misurare | da misurare | da misurare | da misurare |
| Student supervisionato | Sì | Student addestrato | da misurare | da misurare | da misurare | da misurare | da misurare |
| Student distillato | Sì, più teacher | Student addestrato | da misurare | da misurare | da misurare | da misurare | da misurare |

Aggiungere tabella ablation, curva qualità/quantità di dati se eseguita, figure qualitative e grafico qualità/latenza per la distillazione. Evitare di descrivere come originalità scientifica il solo cambio di dataset: il contributo del progetto è un esperimento riproducibile, con controlli e misure di costo.

## 19. Ordine di implementazione con il modello di supporto

Affrontare un blocco per volta. Al termine di ogni blocco chiedere: file modificati, comando per eseguirli, risultato osservato, problemi aperti e prossimo passo. Non chiedere di costruire tutto il repository in una sola risposta.

1. Repository, ambiente e collegamento Kaggle.
2. Download, ispezione dei file, manifest e visualizzazione dati.
3. Split geografici e controlli di sovrapposizione.
4. Preprocessing condiviso, mapping e metriche verificate.
5. Smoke test di generazione/training; scelta Base o Small.
6. NDWI/MNDWI e zero-shot su dati di sviluppo.
7. Decoder supervisionato, piccolo sovra-adattamento e F0.
8. T0 con un seed; debug e scelta iperparametri sulla validation.
9. Congelamento del protocollo e repliche F0/T0.
10. Ablation A2/A3 se il budget misurato lo permette.
11. Esecuzione finale sul test e report del progetto principale.
12. Student, controllo S0, distillazione S1 e misure di costo.
13. Eventuali ablation avanzate, solo se rispondono a una domanda rimasta aperta.

Prima di ogni nuova API, il modello di supporto deve leggere l'esempio o la firma nella versione installata. I nomi dei moduli proposti qui sono una struttura da costruire: non sono comandi già esistenti. Quando un controllo fallisce, correggere il blocco corrente prima di procedere al training lungo.

## 20. Criteri di completamento

Il progetto principale è completo quando:

- [ ] catalogo completo dei dati e controlli di qualità sono documentati;
- [x] split geografico è versionato tramite manifest e controllato;
- [ ] zero-shot e modelli supervisionati usano campo visivo e pixel validi identici;
- [ ] mapping LULC e codifica delle etichette sono verificati;
- [ ] baseline spettrale, Z0, F0 e T0 hanno risultati sul medesimo test;
- [ ] A1 è eseguita con tre seed per i due metodi supervisionati, oppure il limite di una sola run è dichiarato esplicitamente;
- [ ] il test non ha guidato la scelta dei checkpoint o degli iperparametri;
- [ ] output, configurazioni e checkpoint consentono di riprodurre il risultato;
- [ ] README e figure raccontano anche errori e limiti del confronto.

La distillazione è completa quando S0 e S1 sono confrontati a condizioni uguali e vengono misurate sia qualità sia efficienza. Se il budget termina prima, il confronto principale resta un progetto completo; la distillazione viene indicata come lavoro futuro, non come risultato eseguito.

Con lo split geografico completato, il prossimo blocco è il 4 della sezione 19: preprocessing condiviso, mapping delle bande/etichette e metriche. Non serve ancora scegliere tutte le ablation avanzate: la misura reale del costo nella sezione 9 determina quante eseguirne.
