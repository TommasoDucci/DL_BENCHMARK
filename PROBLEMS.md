# Problemi aperti — DL_BENCHMARK

Stato al 2026-07-16. I bug non ambigui (typo, import rotti, `sys.append` invece di
`sys.path.append`, argparse rotto su `--profile`, path relativo in `make_baitorch.slurm`) sono
già stati corretti in `training_script.py` e `data_prepare/jessica/make_baitorch.slurm`. Quello
che segue richiede una decisione di design prima di poter essere sistemato.

## 1. `model = 'foo'` — modello mai istanziato

**File**: `training_script.py:87` (numero di riga indicativo, vedi il placeholder
`model = 'foo'` subito dopo `args = parse_args()`)

Il blocco che costruirebbe il modello reale è commentato:

```python
#cfg = NTv3Config(
#    vocab_size=10,
#    token_embed_dim=16,
#    embed_dim=512,
#    ffn_dim=1024,
#    n_heads=8,
#    head_dim=64,
#    n_layers=6,
#    n_downsamples=5,
#    rope_base=10_000,
#    pad_token_id=0
#)
#
#Jesica = Core(cfg)
```

`model` resta la stringa `'foo'` fino a fine script. `Trainer.__init__` chiama
`self.model.to(self.device)` e più avanti `model.parameters()` viene passato a `AdamW(...)`:
entrambe le chiamate falliscono su una stringa.

**Decisione da prendere**: la config nei commenti (`vocab_size=10`, `embed_dim=512`, 6 layer,
5 downsample) è quella voluta per il benchmark, o va allineata ai default "100M" già presenti in
`utils/ntv3.py` (`vocab_size=11`, `embed_dim=768`, `n_downsamples=7`)? Il CLAUDE.md fissa
`vocab_size=10` per i tensori sintetici — va capito se il modello reale deve usare lo stesso
`vocab_size` del `GenomicTokenizer` (10 simboli) o qualcos'altro. Una volta deciso, va
scommentato/parametrizzato il blocco e sostituita l'istanza a `model`.

## 2. `_collate_fn` di JESICA si aspetta token-stringa, `SequenceDataset` (Savanna) restituisce id

**Aggiornato 2026-07-20** — la versione precedente di questa nota assumeva `CharLevelTokenizer`
(byte-level, vocab 512) per Savanna: superata. La pipeline usa ora un tokenizer custom
`GenomicCharTokenizer` (`savanna_repo/savanna/savanna/tokenizer/tokenizer.py`) con **lo stesso
vocab a 10 simboli** di `GenomicTokenizer` (JESICA) — niente più mismatch di vocabolario fra le
due pipeline. Resta solo un mismatch di *formato* (id vs stringhe), più semplice da risolvere.

**File coinvolti**:
- `data_pipelines/savanna/savanna_repo/savanna/savanna/data/sequence_dataset.py:97`
- `utils/trainer.py:27-29` (`_collate_fn`)
- `utils/ds_v2.py` (`GenomicTokenizer`, righe 354-376)
- `data_pipelines/savanna/savanna_repo/savanna/savanna/tokenizer/tokenizer.py` (`GenomicCharTokenizer`)

`SequenceDataset.__getitem__` restituisce:

```python
return {"text": np.array(sample, dtype=self.sample_dtype)}
```

cioè un dict con chiave `"text"` e un array di **id già tokenizzati** da `GenomicCharTokenizer`
in preprocessing — stesso id-space 0-9 di `GenomicTokenizer` (JESICA).

`Trainer._collate_fn`, invece, si aspetta una lista di sequenze di **token grezzi** (caratteri o
simboli come `'5mC'`) da passare a `tokenizer.convert_tokens_to_ids(seq)`:

```python
def _collate_fn(batch, tokenizer, collator):
    encoded = [{"input_ids": tokenizer.convert_tokens_to_ids(seq)} for seq in batch]
    return collator(encoded)
```

Con `training_script.py` così com'è, il branch Savanna costruisce un `DataLoader` su
`ds_train` (un `SequenceDataset`) e lo passa allo stesso `Trainer` usato per JESICA. Il batch
prodotto dal DataLoader avrà elementi `{"text": array(...)}` con id già pronti — `_collate_fn`
va comunque in errore perché itera il dict invece della sequenza e richiama
`convert_tokens_to_ids` su interi già mappati (non su stringhe).

**Non serve più conversione di vocabolario** (era il problema principale nella versione
precedente di questa nota). Serve solo un collate_fn dedicato per Savanna che bypassi
`convert_tokens_to_ids` — i dati arrivano già come id — e li impacchetti per il collator MLM
(o direttamente in tensori, se si sceglie masking statico lato `bam_to_jsonl.py`).

**Decisione ancora aperta**: masking dinamico a runtime via `DataCollatorForLanguageModeling`
(uniforme con JESICA) vs masking statico a preprocessing-time (`bam_to_jsonl.py --mask_rate`,
già implementato) — da chiudere prima di scrivere il collate_fn Savanna. Vedi anche
`data_pipelines/savanna/PIPELINE.md` §3.

## 3. `get_dataset_stats()` in `DS-Analyzer/tool/harness.py` non patchata

**File**: `DS-Analyzer/tool/harness.py:292-319`

Già annotato nel CLAUDE.md come lavoro da fare, confermato leggendo il codice attuale:

```python
def get_dataset_stats(dir_path):
   train_path = dir_path + "/train/"
   cmd = "du -sh " + train_path
   ...
   cmd = "find " + train_path + " -type f | wc -l"
   ...
```

Assume layout ImageNet (`<dir_path>/train/`, un file per sample). Non funziona né per JESICA
(directory con `.bam` + `baitorch.npy` + `baitorch_slices.pkl`) né per Savanna (`.bin` + `.idx`).
`dir_path` è preso da `args.training_script_args[-1]`, cioè l'ultimo argomento posizionale
passato allo script di training (righe 460-462 di `harness.py`).

Bonus bug trovato in questa funzione: la gestione errori usa

```python
warnings.WarningMessage('Could not get dataset size... ...')
```

che **istanzia** un oggetto `WarningMessage` senza mai chiamare `warnings.warn(...)` — quindi
non stampa/logga nulla in caso di fallimento del comando `du`/`find`. Va sostituito con
`warnings.warn(...)` se si vuole un avviso effettivo, indipendentemente da come si risolve il
resto della funzione.

**Decisione aperta** (già in CLAUDE.md, ancora da chiudere): come far distinguere a
`get_dataset_stats()` quale dei due formati sta processando — autodetect da estensione/contenuto
del path, flag CLI esplicito, o try/except a cascata (JESICA prima, poi Savanna).
