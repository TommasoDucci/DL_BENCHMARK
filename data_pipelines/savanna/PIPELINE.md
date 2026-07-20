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
- metilazione: token `5mC` scritto per intero (nessuna rimappatura a singolo carattere — vedi
  tokenizer custom al punto 2)
- `--pad_length` (default 4096): padda ogni read a lunghezza fissa con token `[PAD]` — un
  sample = una read, niente concatenazione cross-read lato `SequenceDataset`
- `--mask_rate` (default None): se impostato, applica masking statico a preprocessing-time
  (alternativa al dynamic masking runtime del collator MLM — vedi punto 3/decisione aperta)

```bash
python data_prepare/savanna/bam_to_jsonl.py \
  --bam_path <input.bam> \
  --out_file <output.jsonl> \
  --contigs canon \
  --meth
```

## 2. JSONL → `.bin` / `.idx`

Script: `savanna_repo/savanna/tools/preprocess_data.py`

Tokenizer da usare: **`GenomicCharTokenizer`**, custom, aggiunto in
`savanna_repo/savanna/savanna/tokenizer/tokenizer.py` (non upstream Savanna — file tracciato
come modificato in git, non sovrascrivere con un `git checkout`/pull del repo originale).
**Non usare più `CharLevelTokenizer`** per questa pipeline: era il tokenizer byte-level generico
di Savanna (vocab 512, un id per byte grezzo), sostituito perché non condivideva il vocab-space
con JESICA.

`GenomicCharTokenizer` replica esattamente il vocabolario a 10 simboli di `GenomicTokenizer`
(JESICA, `data_pipelines/jesica/ds_v2.py`): `[PAD]`, `[MASK]`, `[UNK]`, `+`, `-`, `A`, `C`, `T`,
`G`, `5mC` (id 0-9). Il `.tokenize()` fa greedy-match sui token multi-carattere (`5mC`, `[PAD]`,
`[MASK]`) prima dei singoli caratteri, per non spezzettarli. **Effetto**: i `.bin`/`.idx` di
Savanna finiscono già nello stesso id-space del `GenomicTokenizer` di JESICA — niente
conversione/rimappatura vocabolario necessaria a valle, nel training loop.

```bash
python tools/preprocess_data.py \
  --input <output.jsonl> \
  --jsonl-keys text \
  --tokenizer-type GenomicCharTokenizer \
  --output-prefix <prefix> \
  --dataset-impl mmap \
  --workers <n>
```

Note:
- `lmd.Reader` (lm_dataformat) legge JSONL plain senza bisogno di patchare `yield_from_files` —
  provare direttamente così prima di modificare il parsing.
- `--tokenizer-type` è validato da un `choices=[...]` esplicito in `preprocess_data.py`
  (`get_args()`) — `GenomicCharTokenizer` è stato aggiunto alla lista, altrimenti argparse
  rifiuta il valore prima ancora di chiamare `build_tokenizer`.
- Output: `<prefix>_text_GenomicCharTokenizer_document.bin` / `.idx`.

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

Da qui il loader va collegato allo stesso / profiler di
`DS_analyzer_subset` usato per JESICA, sostituendo `BamDataset` con `ds`.

`SequenceDataset.__getitem__` restituisce `{"text": np.array(sample, dtype=int64)}` — id già
tokenizzati con `GenomicCharTokenizer` (punto 2), quindi già nello stesso vocab-space (0-9) del
`GenomicTokenizer` di JESICA. Il collate_fn usato per JESICA (`utils/trainer.py:_collate_fn`)
chiama `tokenizer.convert_tokens_to_ids(seq)` su liste di token-stringa — per il branch Savanna
va bypassato quel passaggio (i dati sono già id interi) e servito un collate_fn dedicato che
impacchetta direttamente gli array `"text"` per il collator MLM. **Decisione ancora aperta**: se
mantenere il masking statico di `bam_to_jsonl.py --mask_rate` per Savanna, o mascherare a
runtime via `DataCollatorForLanguageModeling` come fa già JESICA (uniformità fra le due
pipeline) — da chiudere prima di scrivere il collate_fn.

## Riferimenti per lanciare un training reale (fuori scope benchmark)

Se in futuro serve lanciare un pretrain completo con un modello (non solo il benchmark dati):

1. Config dati (es. `configs/data/is110.yml`): `train/valid/test-data-paths` = prefissi `_document`.
2. Config modello (es. `configs/quickstart/stripedhyena.yml`): architettura + iperparametri.
3. Lancio: `python launch.py train.py -d configs data/<data_config>.yml model/<model_config>.yml`
   (wrapper su DeepSpeed, fonde i due yml in un unico `GlobalConfig`).
4. Multi-nodo SLURM: `launch_multinode_slurm.sh` genera l'hostfile da `SLURM_JOB_NODELIST` e
   lancia lo stesso comando dal nodo master.
