# DL_BENCHMARK

## Obiettivo
Benchmarkare tre data pipeline per training su nanopore reads, misurando throughput e stall I/O vs compute.

---

## Pipeline da confrontare

### 1. JESICA BAM pipeline (baseline)
- File: `data_pipelines/jesica/ds_v2.py`
- Formato attuale: BAM → `make_baitorch()` con `ProcessPoolExecutor` → `.npy` per intervallo genomico
  - ogni `.npy` è array `(N, 3 + max_meth)` int32: `(tag_start, tag_end, is_reverse, meth_pos...)`
  - padding con -1 per le posizioni meth mancanti
- Classi implementate e funzionanti:
  - `BamDataset(IterableDataset)`: streaming BAM + prefetch npy via thread queue; slicing DDP+workers built-in
  - `MultiBamDataset(IterableDataset)`: stesso pattern, bin pool da N BAM contemporaneamente
  - `GenomicTokenizer`: vocab_size=10 (`[PAD],[MASK],[UNK],+,-,A,C,T,G,5mC`)
- Output per sample: lista Python `[strand] + seq` con token stringa (da passare al tokenizer)
- Formato target futuro (non ancora implementato): `.npz` con separazione array fixed/meth per risparmio disco
- Throughput da misurare con DS_analyzer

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

### 3. FASTA-per-bin pipeline (da implementare)
- Formato input: BAM → un file `.fasta` per bin genomico (4096bp), prodotto da `data_prepare/bam_to_binned_fasta.py`
- Ogni FASTA contiene tutte le reads del bin, già sliciate al segmento genomico e con 5mC sostituita (`m`)
- DataLoader da implementare: shuffle dei bin, lettura sequenziale con `pysam.FastxFile` (no seek random)
- Stessa struttura di binning della JESICA pipeline — confronto diretto formato binario (baitorch) vs testo (FASTA)
- Stato: script di conversione pronto, DataLoader da scrivere

### 4. OpenGenome2 / JSONL pipeline (da implementare)
- Input: OpenGenome2 HuggingFace (`arcinstitute/opengenome2`), FASTA gzippati
- Notebook esplorazione: `DL_BENCHMARK/try_opengenome2.ipynb`
- Approccio: adattare il formato JSONL stile OpenGenome2 usando il preprocessor di savanna (`preprocess_data.py`) o implementazione custom
- Stato: da progettare/implementare

---

## Infrastruttura di profiling: DS_analyzer_subset
- Path: `DL_BENCHMARK/DS_analyzer_subset/`
- Origine: Microsoft DS_analyzer, subset adattato (no DALI, no CUDA 10.1)
- Workflow in 3 run:
  1. **Synthetic run** (`synthetic_data.py`) — baseline GPU compute senza I/O
  2. **Cold cache run** — pipeline reale con filesystem cache fredda
  3. **Warm cache run** — pipeline reale con dati in memoria
- Componenti usabili as-is:
  - `profiler_utils.py` → `DataStallProfiler`: timer per-iterazione DATA / COMPUTE / MEMCPY → `profile-<rank>.json`
    - `args` richiesti: `local_rank`, `suffix`, `synthetic`, `batch_size`, `world_size`, `num_minibatches`
  - `utils.py` → aggrega JSON multi-GPU (`aggregate_run1_maps`), parsing dstat/free, flush page cache
  - `what_if_tool.py` → modella throughput atteso per % dataset in cache; importa `synthetic_data`
- Componente da adattare:
  - `synthetic_data.py` → attualmente genera immagini `(B, 3, 224, 224)`; va sostituito con `torch.randint(0, 10, (B, 4096))` (vocab_size=10, seq_len=4096 da `BamDataset.max_read_length`)
- Destinazione runner JESICA: `DS_analyzer_subset/jesica/` (cartella presente, vuota)
- Output: JSON per GPU con chiavi `DATA`, `COMPUTE`, `MEMCPY`, `TRAIN`, `BATCHES`, `SAMPLES`

---

## Stato del progetto

### Completato
- [x] `data_pipelines/jesica/ds_v2.py` — pipeline JESICA completa (`BamDataset`, `MultiBamDataset`, `GenomicTokenizer`)
- [x] Savanna clonata e leggibile
- [x] DS_analyzer_subset selezionato e presente; `profiler_utils.py` e `utils.py` usabili as-is
- [x] `data_prepare/bam_to_jsonl.py` — conversione BAM → JSONL per Savanna pipeline (CharLevelTokenizer, 5mC→m)
- [x] `data_prepare/bam_to_binned_fasta.py` — conversione BAM → FASTA-per-bin per pipeline 3

### Phase 1 — DS_analyzer adattamento per JESICA (focus attuale)
- [x] **`synthetic_data.py`**: sostituito con `torch.randint(0, vocab_size=10, (B, seq_len=4096))`; rimosso `num_classes`/`getRandImgClassificationTensor`; `SyntheticClassificationIterator` invariato con memcpy ticks
- [x] **`DS_analyzer_subset/jesica/benchmark_runner.py`**: mock training loop con `DataStallProfiler`; cfg come SimpleNamespace; synthetic e real run; compute mock con matmul (calibrare durata se necessario)

### Phase 2 — SLURM e 3 run
- [ ] SLURM script per Run 1 (synthetic, `args.synthetic=True`)
- [ ] SLURM script per Run 2 (cold cache: drop cache prima del lancio)
- [ ] SLURM script per Run 3 (warm cache: rilancia subito dopo Run 2)

### Phase 3 — Aggregazione e analisi
- [ ] Script di aggregazione: `profile-*.json` (N GPU) → `MODEL.json` con `aggregate_run1_maps`
- [ ] Costruire campi `SPEED_INGESTION`, `SPEED_DISK`, `SPEED_CACHED`, `DISK_THR`, `MEM_THR`, `AVG_SAMPLE_SIZE`, `TOTAL_SAMPLES`
- [ ] Analisi con `what_if_tool.py --model_path MODEL.json -q cache`

### Phase 4 — Implementare pipeline alternative
- [ ] Savanna: risolvere lm_dataformat (installare o patch `yield_from_files` — vedi `NOTE_savanna_preprocessing.md`) → lanciare `preprocess_data.py` sul JSONL → `.bin`/`.idx`
- [ ] FASTA-per-bin: scrivere DataLoader (`IterableDataset`) che shuffla i bin e legge con `pysam.FastxFile` sequenzialmente
- [ ] Eseguire i 3 run (synthetic/cold/warm) per Savanna e FASTA-per-bin
- [ ] Pipeline JSONL/OpenGenome2 (vedere `try_opengenome2.ipynb`) — opzionale
- [ ] Confronto finale throughput tra tutte le pipeline

---

## Path chiave
| Cosa | Path |
|------|------|
| JESICA pipeline | `data_pipelines/jesica/ds_v2.py` |
| JESICA training (origine) | `/leonardo_scratch/fast/IscrC_KREIOS/JESICA/training/` |
| Savanna data | `savanna/savanna/data/` |
| Savanna preprocess | `savanna/tools/preprocess_data.py` |
| DS_analyzer scripts | `DS_analyzer_subset/` |
| Runner JESICA (da creare) | `DS_analyzer_subset/jesica/benchmark_runner.py` |
| OpenGenome2 notebook | `try_opengenome2.ipynb` |

## Parametri JESICA rilevanti per il benchmark
| Parametro | Valore |
|-----------|--------|
| vocab_size | 10 |
| max_read_length | 4096 (default in `BamDataset.fetch_seq`) |
| formato baitorch | `.npy`, shape `(N, 3+max_meth)` int32 |
| DDP slicing | built-in in `BamDataset.__iter__` via `RANK`/`WORLD_SIZE` env |
