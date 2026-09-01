# Stato del progetto — DL_BENCHMARK

Verificato riga per riga contro il codice/filesystem reale il 2026-09-01 (sostituisce
`PROBLEMS.md` e `KNOWN_ISSUES.md`, entrambi disallineati dallo stato attuale — es.
`PROBLEMS.md` dava per "già corretto" un bug in `make_baitorch.slurm` che invece era ancora
presente).

## Bloccanti per un lancio del training (ordine di impatto)

### 1. Import rotto — `from ds_v2 import BamDataset`
- `training_script.py:3`
- `data_prepare/savanna/bam_to_jsonl.py:2-3`

Il modulo è stato rinominato in `dataset.py`, questi due import non sono stati aggiornati →
`ImportError` immediato in entrambi gli script. Nota: `training_script.py:14` ha *anche* un
secondo import corretto (`from dataset import BamDataset, MultiBamDataset, GenomicTokenizer`) —
residuo di un refactor a metà, l'import rotto a riga 3 va solo rimosso.

### 2. `DATASET_PATH` in `benchmark_runner.slurm` non esiste
`benchmark_runner.slurm:34` → `/leonardo_scratch/fast/IscrC_KREIOS/JESICA/training` non esiste
(la cartella `IscrC_KREIOS/` contiene solo `Brain4Sight`, `ENEO_output`, `Merkel`,
`mr_benchmark`).

### 3. `get_bam_dataset()` non passa `experiment` (obbligatorio)
`training_script.py:72-74` — `BamDataset(...)` e `MultiBamDataset(...)` sono chiamate senza
`experiment`, parametro obbligatorio (nessun default) in `dataset.py` da quando è stato
aggiunto in un refactor successivo. `TypeError` a runtime sul branch `--data_pipeline jesica`.

### 4. `os.listdir(...).endswith("*.bam")` non fa match glob
`training_script.py:67` — l'asterisco è letterale in `str.endswith`, non un wildcard. Anche
corretto in `.endswith(".bam")` non basta: le cartelle reali (`baitorchs_MLM_ONT*/`) hanno
sottocartelle per sample, non file `.bam` diretti — serve logica ricorsiva o riuso diretto delle
liste `SAMPLES_GIAB`/`BAMS_GIAB` già costruite in `make_baitorch.slurm`.

### 5. `baitorchs_MLM_ONT_v2/` è vuota
Nessun dato preprocessato pronto per il branch JESICA — `make_baitorch.slurm` non risulta
ancora eseguito con successo su quell'output dir. Bloccante indipendente dai bug sopra: anche
risolti tutti, il training JESICA non ha dati da leggere finché questo step non gira.

### 6. `model = 'foo'` — modello mai istanziato
`training_script.py:129` — sia il branch synthetic che quello reale chiamano
`model.parameters()` su una stringa. Il blocco commentato che dovrebbe costruire il modello
(righe 22-35) usa un'API morta (`NTv3Config`/`Core`) che non esiste più nel codebase — va
eliminato, non scommentato. La classe reale è `NucleotideTransformer3` in
`utils/ntv3_blocks.py:196`, firma:
```
NucleotideTransformer3(token_space_dim, embed_dim, n_downsamples, n_stacks, n_heads, key_size, ffn_embed_dim)
```
Decisione ancora aperta: quali valori usare per questi iperparametri (vocab_size=10 fissato dal
resto della pipeline, gli altri da scegliere).

## Non bloccanti ma da tenere a mente

- **`nanopore_methylation_experiment.py:93`** (`order_func_descending`) chiama
  `np.argsort(descending=True)` — kwarg che non esiste in NumPy (è di PyTorch). Codice morto per
  ora: nessuno lo richiama esplicitamente come `order_func`.
- **`DS-Analyzer/tool/harness.py:292` `get_dataset_stats()`** — non patchata, assume layout
  ImageNet (`<dir_path>/train/`, un file per sample). Non capisce né BAM+baitorch (JESICA) né
  bin/idx (Savanna). Non crasha (warning silenzioso via `os.system`, nessuna eccezione) ma
  produce statistiche vuote/fuorvianti. Decisione aperta: autodetect da estensione/contenuto del
  path, flag CLI esplicito, o try/except a cascata.
- **`benchmark_runner.slurm`** ha placeholder letterali da editare a mano prima di ogni sbatch:
  `OUT_DIR=foo`, `OUT_DIR_DPIPE=foo`, `DATA_PIPELINE=foo`, `ARCH=model_name`. Nessuna validazione
  se ci si dimentica.
- **`savanna_preprocess_BAM.slurm`** ha `BAMS=(foo)` e `OUT_DIR=foo` da compilare, più una
  dipendenza implicita dalla cwd al momento del submit (nessun `cd` esplicito verso la repo
  prima di invocare `preprocess_data.py` con path relativo).
- **`transformer_engine`** crash all'import (`libnvrtc` non trovata via `ldconfig -p`, non
  registrata nella cache di sistema per un env isolato). Non blocca la data pipeline, serve solo
  per training reale con Savanna.
- **`causal_conv1d`** crash all'import (`GLIBC_2.32' not found`, wheel compilata per una GLIBC
  più recente di quella del nodo Leonardo, 2.28). Fix noto: ricompilare da sorgente con
  `pip install --no-build-isolation --no-binary causal-conv1d causal-conv1d`.

## Cose verificate OK (nessun problema)

- Risoluzione del package `savanna` via `sys.path.append` in `training_script.py`/`trainer.py`
- `savanna.mpu`, `savanna.data.data_utils.build_the_dataset`,
  `savanna.tokenizer.tokenizer.GenomicCharTokenizer`, `CharLevelTokenizer`
- `dataset.py`: `BamDataset`, `MultiBamDataset`, `GenomicTokenizer` tutte presenti e coerenti
- `experiment_dataclass.Experiment` / `Experiment_args`
- `DS-Analyzer/tool`: esistenza, `DataStallProfiler`, `SyntheticClassificationIterator`
- Input BAM GIAB (`/leonardo_scratch/large/userexternal/tducci00/nanopore_ds/GIAB/basecalled`):
  7 sample (HG001-HG007), un bam ciascuno sotto `unmerged/SUP/`
- `data_prepare/jessica/make_baitorch.slurm`: bug `SAMPLES` non definito già corretto
  (2026-09-01)
- `savanna_overrides_utils.py`, `utils/ds_beta.py`: nessun import o simbolo rotto trovato
