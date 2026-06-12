# DL_BENCHMARK

## Obiettivo
Benchmarkare tre data pipeline per training su nanopore reads, misurando throughput e stall I/O vs compute.

---

## Pipeline da confrontare

### 1. JESICA BAM pipeline (baseline → evoluzione numpy)
- Path: `/leonardo_scratch/fast/IscrC_KREIOS/JESICA/training/utils/`
- Formato attuale: BAM → preprocessing → bin files pickled (formato custom `baitorch`)
- Formato target: BAM → preprocessing one-time → `.npz` per intervallo genomico
  - array fisso `(N, 4)` int16: `(skip, strand, start, end)`
  - array paddato `(N, max_meth)` int16: posizioni basi metilate (padding locale all'intervallo → spreco minimo)
  - due varianti: con metilazione e senza (solo token IDs)
- Classe: `BamDataset(IterableDataset)` + `MultiBAMDataset` per batch eterogenei
- Parallelismo: `ProcessPoolExecutor` per parsing BAM (one-time, htslib/pysam sotto)
- Strategia di loading: pool di `.npz` preloadati in RAM con prefetch background (come `IndexedCachedDataset` di savanna)
- Vantaggi vs savanna:
  - nessun preprocessing step ricorrente (BAM direttamente)
  - `MultiBAMDataset`: batch da campioni/intervalli diversi nello stesso step
  - modified bases e methylation nativi, nessuna perdita informazione
  - disco ~1/30-1/40 del BAM (vs savanna che duplica in `.bin`/`.idx`)
  - dataset aggiornabile aggiungendo BAM senza riprocessare tutto
- Throughput atteso: comparabile a savanna dopo migrazione pkl→npz + preload

### 2. Savanna pipeline
- Path: `DL_BENCHMARK/savanna/savanna/data/`
- Formato input: JSONL/lmd → tokenize → `.bin` + `.idx` (indexed dataset binario)
- Stack:
  - `preprocess_data.py` → crea `.bin`/`.idx` da JSONL
  - `IndexedDataset` / `MMapIndexedDataset` → lettura memory-mapped
  - `SequenceDataset` → mappa documenti→campioni con 3 array numpy (doc_idx, sample_idx, shuffle_idx), cachati su disco
  - `BlendableDataset` → blend pesato di più dataset con indici pre-calcolati
  - `data_utils.py` → orchestrazione: split train/val/test, DataLoader distribuito
- Caratteristica: accesso random efficiente, ottimizzato per distribuzione multi-GPU

### 3. OpenGenome2 / JSONL pipeline (da implementare)
- Input: OpenGenome2 HuggingFace (`arcinstitute/opengenome2`), FASTA gzippati
- Notebook esplorazione: `DL_BENCHMARK/try_opengenome2.ipynb`
- Approccio: adattare il formato JSONL stile OpenGenome2 usando il preprocessor di savanna (`preprocess_data.py`) o implementazione custom
- Stato: da progettare/implementare

---

## Infrastruttura di profiling: DS_analyzer_subset
- Path: `DL_BENCHMARK/DS_analyzer_subset/`
- Origine: Microsoft DS_analyzer, subset adattato
- Workflow in 3 run:
  1. **Synthetic run** (`synthetic_data.py`) — baseline GPU compute senza I/O
  2. **Cold cache run** — pipeline reale con filesystem cache fredda
  3. **Warm cache run** — pipeline reale con dati in memoria
- Componenti chiave:
  - `profiler_utils.py` → `DataStallProfiler`: misura per-iterazione DATA / COMPUTE / MEMCPY latency → JSON per GPU
  - `utils.py` → aggrega JSON multi-GPU, parsing dstat/free, flush page cache
  - `what_if_tool.py` → modella throughput atteso in funzione della % di dataset in cache (legge `MODEL.json`)
  - `synthetic_data.py` → genera batch sintetici (immagini o token) — va adattato per token sequences
- Output: JSON per GPU con chiavi `DATA`, `COMPUTE`, `MEMCPY`, `TRAIN`, `BATCHES`, `SAMPLES`

---

## Stato del progetto
- [x] JESICA BAM pipeline esistente (da usare come baseline)
- [x] Savanna clonata e leggibile
- [x] DS_analyzer_subset selezionato e presente
- [ ] Adattare `synthetic_data.py` per token sequences (invece di image tensors)
- [ ] Adattare `DataStallProfiler` al training loop JESICA
- [ ] Implementare pipeline JSONL/OpenGenome2
- [ ] Eseguire i 3 run di benchmark per ciascuna pipeline
- [ ] Analisi con `what_if_tool.py`

---

## Path chiave
| Cosa | Path |
|------|------|
| JESICA training | `/leonardo_scratch/fast/IscrC_KREIOS/JESICA/training/` |
| Savanna data | `DL_BENCHMARK/savanna/savanna/data/` |
| Savanna preprocess | `DL_BENCHMARK/savanna/tools/preprocess_data.py` |
| DS_analyzer | `DL_BENCHMARK/DS_analyzer_subset/` |
| OpenGenome2 notebook | `DL_BENCHMARK/try_opengenome2.ipynb` |
