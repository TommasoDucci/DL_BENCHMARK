# Stato del progetto — DL_BENCHMARK

Verificato riga per riga contro il codice/filesystem reale il 2026-09-09 (sostituisce la
versione del 2026-09-01, in gran parte risolta in questa sessione).

## Bloccanti chiusi il 2026-09-12

- **`ModuleNotFoundError: No module named 'savanna'`** in `training_script.py` (job
  57339738) — `sys.path.append(...)` puntava a
  `data_pipelines/savanna/savanna_repo/savanna` (dentro il package) invece che a
  `data_pipelines/savanna/savanna_repo` (la repo root, che contiene il package `savanna/`).
  Fix: rimosso l'ultimo `/savanna` dal path appeso. Verificato che tutti gli import di
  `training_script.py` (incluso `savanna.mpu`, `savanna.data.data_utils`,
  `savanna.tokenizer.tokenizer`) risolvono con l'env `dl_benchmark`.

## Bloccanti chiusi in questa sessione (2026-09-09)

- **Import `ds_v2` rotto** in `training_script.py`/`bam_to_jsonl.py` — risolto, entrambi usano
  `from dataset import ...` / `from make_baitorch import make_intervals`.
- **`DATASET_PATH` in `benchmark_runner.slurm`** — aggiornato a
  `/leonardo_scratch/large/userexternal/tducci00/baitorchs_for_benchmark`.
- **`get_bam_dataset()` non passava `experiment`** — `training_script.py` ora costruisce un
  `Experiment` (hook di `nanopore_methylation_experiment.py`, `bin_lengths=4096`,
  `experiment_name='4096_benchmark'`) e lo passa sia a `BamDataset` che a `MultiBamDataset`
  (quest'ultima anche con keyword args corretti: `datasets=`, `out_dir_logs=`, non più posizionali
  sbagliati).
- **Glob dei BAM rotto** (`os.listdir(...).endswith("*.bam")`) — `get_bam_dataset()` ora deriva i
  sample da `glob.glob(dataset_path + '/*')` (cartelle baitorch per-sample) e risale al BAM
  originale sotto `.../nanopore_ds/GIAB/basecalled/<SAMPLE>/unmerged/SUP/*bam` (path GIAB
  hardcoded, coerente con `training.py` di riferimento in
  `JESICA/training/training.py`).
- **`model = 'foo'`** — istanziato `NucleotideTransformer3(token_space_dim=10, embed_dim=768,
  n_downsamples=7, n_stacks=6, n_heads=12, key_size=64, ffn_embed_dim=3072, pad_token=...)`.
- **`make_baitorch.py` — pickling delle funzioni experiment**: `ProcessPoolExecutor.map` falliva
  perché `encode_read_meta`/`parse_tag` (moduli caricati via `spec_from_file_location`) non sono
  ripicklabili nei worker. Fix: `initializer=_init_worker` ricostruisce l'`Experiment` una volta
  per processo da `experiment_file` + `func_args` (entrambi picklabili), `process_bin` legge le
  funzioni dalla globale `_worker_experiment` invece di riceverle come argomento.
- **`make_baitorch.py` — bin senza read**: `process_bin` ritornava crash
  (`np.concatenate([])`) su bin senza overlap con nessuna read — capita sistematicamente ai
  bordi dei contigi (telomeri/gap di assemblaggio: confermato su GIAB HG001, tutti i 22 primi
  bin e tutti i 22 ultimi bin di ogni cromosoma canonico sono vuoti). Fix: `process_bin` ritorna
  `None` per bin vuoti, `make_baitorch()` li filtra da `results`/`ids`.
- **`make_baitorch.py:bin_read` — guardia mancante**: `read.query_sequence is None` non era più
  controllato (perso in un refactor) → `TypeError` su read senza SEQ (secondarie/supplementari).
  Ripristinato.
- **`make_baitorch.py:bin_read` — `|` invece di `or`**: `(len(valid) == 0) | (...)` valuta
  sempre entrambi gli operandi (bitwise, non short-circuit) → `IndexError` su `valid[-1]` quando
  `valid` è vuoto. Fix: `or` per il vero short-circuit.
- **`make_baitorch.py` — warning `bin_size` fuorviante**: scattava anche quando l'utente passava
  solo `--bin_sizes`/`--bin_proportions` (il caso normale), perché `--bin_size` aveva
  `default=4096` invece di `None`. Fix: default `None`, warning solo su vero conflitto, più un
  nuovo warning esplicito se nessuno dei due è passato (fallback a 4096).
- **`bam_to_jsonl.py`**: stesso giro di fix — `read.modified_bases or {}` (guardia su tag di
  metilazione assenti), path aggiornati al symlink `Jessica_fetcher`.
- **`savanna_preprocess_BAM.slurm`**: tokenizer `CharLevelTokenizer` → `GenomicCharTokenizer`
  (vocab custom a 10 simboli, coerente con JESICA); typo `OUTDIR`/`OUT_DIR` che lasciava
  `OUT_DIR` vuota (→ path assoluti dalla root, `PermissionError`); path relativo di
  `preprocess_data.py` senza `${DL_BENCHMARK}/` (risolveva rispetto alla cwd del job, non alla
  repo).
- **`make_baitorch.slurm`**: `SAMPLES` non era slice-ato ai primi 3 elementi come `BAMS` →
  allineamento `SAMPLES`/`BAMS` con `OUTDIRS` implicito e fragile (dipendeva dall'ordinamento
  alfabetico di due glob indipendenti). Fix: `SAMPLES=("${SAMPLES_GIAB[@]:0:3}")`.

## Simlink `Jessica_fetcher` (nuova struttura, 2026-09-07/08)

`Jessica_fetcher` (repo standalone in `/leonardo/home/userexternal/tducci00/Jessica_fetcher`,
branch `main`) è ora linkato via symlink sia in `DL_BENCHMARK/data_pipelines/Jessica_fetcher`
che in `JESICA/training/utils/Jessica_fetcher` — non più copiato a mano nelle due repo. Import
da aggiornare di conseguenza ovunque si faccia `sys.path.append(.../jesica)` (vecchio nome
cartella, minuscolo) o `from utils.dataset import ...` (va `from utils.Jessica_fetcher.dataset
import ...` quando si passa per un package, es. in `JESICA/training/training.py`).

## Dati preprocessati pronti (2026-09-09)

- **JESICA**: `/leonardo_scratch/large/userexternal/tducci00/baitorchs_for_benchmark/{HG001,HG002,HG003}/`
  — `4096_benchmark_baitorch.npy`, `4096_benchmark_baitorch_slices.npy`,
  `4096_benchmark_bin_map.pkl` (bin_size fisso 4096, generato da `make_baitorch.slurm`).
- **Savanna**: `/leonardo_scratch/large/userexternal/tducci00/Savanna_dataset/4096b/` —
  `{HG001,HG002,HG003}_text_GenomicCharTokenizer_document.{bin,idx}`.

## Non bloccanti ma da tenere a mente

- **`nanopore_methylation_experiment.py`** (`order_func_descending`) chiama
  `np.argsort(descending=True)` — kwarg che non esiste in NumPy (è di PyTorch). Codice morto per
  ora: nessuno lo richiama esplicitamente come `order_func`.
- **`DS-Analyzer/tool/harness.py` `get_dataset_stats()`** — non patchata, assume layout
  ImageNet (`<dir_path>/train/`, un file per sample). Non capisce né BAM+baitorch (JESICA) né
  bin/idx (Savanna). Non crasha (warning silenzioso via `os.system`, nessuna eccezione) ma
  produce statistiche vuote/fuorvianti. Decisione aperta: autodetect da estensione/contenuto del
  path, flag CLI esplicito, o try/except a cascata.
- **Ramo `savanna` di `training_script.py`** — non ancora testato end-to-end in questa sessione
  (solo review statica). `build_the_dataset(data_prefix=...)` con `DATASET_PATH` puntato alla
  cartella `Savanna_dataset/4096b/` intera (3 sample) — da verificare se `data_prefix` gestisce
  multi-file o si aspetta un prefisso singolo per-sample.
- **VRAM non verificata**: `benchmark_runner.slurm` usa `BATCH_SIZE=512`, seq_len 4096,
  `NucleotideTransformer3` con `embed_dim=768`/`n_stacks=6`/`n_heads=12` su 4 GPU. La RAM CPU per
  il batch grezzo è trascurabile (~16 MB); il rischio reale è OOM lato GPU per attivazioni +
  optimizer state di AdamW, non ancora verificato con un lancio.
- **`transformer_engine`** crash all'import (`libnvrtc` non trovata via `ldconfig -p`, non
  registrata nella cache di sistema per un env isolato). Non blocca la data pipeline, serve solo
  per training reale con Savanna.
- **`causal_conv1d`** crash all'import (`GLIBC_2.32' not found`, wheel compilata per una GLIBC
  più recente di quella del nodo Leonardo, 2.28). Fix noto: ricompilare da sorgente con
  `pip install --no-build-isolation --no-binary causal-conv1d causal-conv1d`.

## Cose verificate OK (nessun problema)

- Risoluzione del package `savanna` via `sys.path.append` in `training_script.py`/`trainer.py`
- `savanna.mpu`, `savanna.data.data_utils.build_the_dataset`,
  `savanna.tokenizer.tokenizer.GenomicCharTokenizer`
- `dataset.py`: `BamDataset`, `MultiBamDataset`, `GenomicTokenizer` tutte presenti e coerenti
- `experiment_dataclass.Experiment` / `Experiment_args`
- `trainer.py`: `stop_profiler()` già chiamato correttamente a fine training (gap segnalato in
  versioni precedenti di questo documento, già chiuso)
- `DS-Analyzer/tool`: esistenza, `DataStallProfiler`, `SyntheticClassificationIterator`
- Input BAM GIAB (`/leonardo_scratch/large/userexternal/tducci00/nanopore_ds/GIAB/basecalled`):
  7 sample (HG001-HG007), un bam ciascuno sotto `unmerged/SUP/`
