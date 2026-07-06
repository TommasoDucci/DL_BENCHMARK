# Savanna: dal BAM al batch (pipeline dati per benchmark)

Path repo attuale: `data_pipelines/savanna/savanna_repo/savanna/` (root del repo Savanna;
al suo interno il package Python `savanna/` è annidato un livello sotto: `savanna_repo/savanna/savanna/`).

Obiettivo: usare la data pipeline di Savanna su un dataset nanopore adattato al suo formato,
fermandosi al fetch da disco + costruzione dei batch (nessun training reale necessario per il benchmark).

## 1. BAM → JSONL

Script già pronto: `data_prepare/savanna/bam_to_jsonl.py`

Legge le read via `BamDataset._make_intervals` (stesso binning a 4096 usato in JESICA), mappa
basi + strand + metilazione e scrive righe `{"text": ...}`:
- strand: `+` / `-` come primo carattere
- basi: `A`, `C`, `T`, `G`
- metilazione: `5mC` → rimappato a `m` (il CharLevelTokenizer di Savanna non riconosce token
  multi-carattere come `5mC`)

```bash
python data_prepare/savanna/bam_to_jsonl.py \
  --bam_path <input.bam> \
  --out_file <output.jsonl> \
  --contigs canon \
  --meth
```

## 2. JSONL → `.bin` / `.idx`

Script: `savanna_repo/savanna/tools/preprocess_data.py`

```bash
python tools/preprocess_data.py \
  --input <output.jsonl> \
  --jsonl-keys text \
  --tokenizer-type CharLevelTokenizer \
  --output-prefix <prefix> \
  --dataset-impl mmap \
  --workers <n>
```

Note:
- `lmd.Reader` (lm_dataformat) legge JSONL plain senza bisogno di patchare `yield_from_files` —
  provare direttamente così prima di modificare il parsing.
- `CharLevelTokenizer` è byte-level puro (`np.fromstring(text, dtype=np.uint8)`), vocab fisso a
  512 — non serve vocab-file/merge-file.
- Output: `<prefix>_text_CharLevelTokenizer_document.bin` / `.idx`.

## 3. Fetch + batching, senza train.py/DeepSpeed

Non serve passare da `launch.py` / `train.py` (tirano in mezzo DeepSpeed, `mpu`, parallelismo).
Basta chiamare direttamente `build_the_dataset` da `savanna/data/data_utils.py` — non tocca
`mpu`/distributed (a differenza di `build_train_valid_test_data_iterators`, che invece li
richiede per lo sharding multi-GPU) — è l'analogo di `BamDataset` per JESICA.

```python
import torch
from savanna.data.data_utils import build_the_dataset

ds = build_the_dataset(
    data_prefix="<prefix>_text_CharLevelTokenizer_document",
    name="bench",
    data_impl="mmap",
    num_samples=<n_batches * batch_size>,
    seq_length=4096,
    seed=42,
    skip_warmup=True,
)
loader = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=<n>, pin_memory=True)
```

Da qui il loader va collegato allo stesso `benchmark_runner.py` / profiler di
`DS_analyzer_subset` usato per JESICA, sostituendo `BamDataset` con `ds`.

## Riferimenti per lanciare un training reale (fuori scope benchmark)

Se in futuro serve lanciare un pretrain completo con un modello (non solo il benchmark dati):

1. Config dati (es. `configs/data/is110.yml`): `train/valid/test-data-paths` = prefissi `_document`.
2. Config modello (es. `configs/quickstart/stripedhyena.yml`): architettura + iperparametri.
3. Lancio: `python launch.py train.py -d configs data/<data_config>.yml model/<model_config>.yml`
   (wrapper su DeepSpeed, fonde i due yml in un unico `GlobalConfig`).
4. Multi-nodo SLURM: `launch_multinode_slurm.sh` genera l'hostfile da `SLURM_JOB_NODELIST` e
   lancia lo stesso comando dal nodo master.
