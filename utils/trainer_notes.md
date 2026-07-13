# trainer.py — note sul codice

## Dipendenze esterne

```python
from transformers import DataCollatorForLanguageModeling
from dl import BamDataset, MultiBamDataset
```

`DataCollatorForLanguageModeling` richiede un tokenizer che estenda `PreTrainedTokenizer` (il tuo `GenomicTokenizer` va bene). Si occupa di padding, masking BERT e costruzione delle labels.

---

## `__init__`

### DDP setup

```python
self.ddp = int(os.environ.get("RANK", -1)) != -1
```

Quando lanci con `torchrun`, il processo spawna con le variabili d'ambiente `RANK`, `LOCAL_RANK`, `WORLD_SIZE` già settate. Se non ci sono, siamo in single-GPU. In caso DDP:

- ogni processo prende la sua GPU (`cuda:{local_rank}`)
- il modello viene wrappato in `DDP(model, device_ids=[local_rank])`
- `self.raw_model = model.module` serve per accedere ai pesi reali (senza il wrapper DDP) quando salvi checkpoint o chiami `load_state_dict`

### AdamW con weight decay selettivo

```python
decay if p.dim() >= 2 else no_decay
```

Segue nanoGPT: weight decay applicato solo a parametri 2D+ (matrici di proiezione, embedding). Bias, parametri di layer norm e vettori 1D vanno nel gruppo senza decay — penalizzarli non porta beneficio e può destabilizzare.

### MLM collator

```python
self.collator = DataCollatorForLanguageModeling(
    tokenizer=self.tokenizer, mlm=True, mlm_probability=0.15
)
```

Istanziato una volta in `__init__`, viene riusato ad ogni batch.

---

## `_collate`

```python
def _collate(self, batch):
    encoded = [{"input_ids": self.tokenizer.convert_tokens_to_ids(seq)}
               for seq in batch]
    return self.collator(encoded)
```

Fa da bridge tra il formato di `BamDataset` e quello atteso dal collator HF.

- `BamDataset.__iter__` yielda sequenze come `['+', 'A', 'C', 'M', ...]`
- `convert_tokens_to_ids` mappa ogni carattere al suo id intero
- Il collator riceve una lista di dict `{"input_ids": [...]}`, padda al massimo della batch e applica il masking BERT

**Masking BERT (fatto dal collator):**
| % delle posizioni mascherate | sostituzione |
|---|---|
| 80% | `[MASK]` (id=1) |
| 10% | token random |
| 10% | token originale invariato |

Le posizioni non mascherate hanno `label = -100` → ignorate da `cross_entropy`.

---

## `_get_lr` — cosine schedule con warmup lineare

```
lr
 │▓▓
 │   ▓▓▓
 │      ▓▓▓▓▓▓
 │            ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓
 │                               ▓▓▓▓▓▓▓▓▓▓▓▓▓── min_lr
 └──────────────────────────────────────────── step
    warmup                       max_steps
```

- **Fase 1** (0 → `warmup_steps`): lr cresce linearmente da 0 a `lr`
- **Fase 2** (`warmup_steps` → `max_steps`): cosine decay da `lr` a `lr × min_lr_ratio`

Il warmup evita i gradienti instabili ad inizio training quando i pesi sono casuali.

---

## `train`

### Seed per rank

```python
random.seed(self.config.seed + self.rank)
torch.manual_seed(self.config.seed + self.rank)
```

Ogni processo DDP ha un seed diverso. Poiché `MultiBamDataset.__iter__` usa `random.shuffle(all_bins)`, ogni GPU vede i bin in ordine diverso → diversità del gradiente durante l'AllReduce.

### Gradient accumulation + `no_sync`

```python
sync_ctx = contextlib.nullcontext() if (
    not self.ddp or micro == grad_accum_steps - 1
) else self.model.no_sync()
```

Con DDP, ogni `loss.backward()` triggera di default un AllReduce tra tutti i processi (comunicazione collettiva costosa). `model.no_sync()` sopprime l'AllReduce sui micro-step intermedi — la sincronizzazione avviene **una sola volta**, sull'ultimo micro-step. Questo riduce la comunicazione inter-GPU di un fattore `grad_accum_steps`.

La loss viene divisa per `grad_accum_steps` prima del backward, in modo che il gradiente accumulato sia equivalente a quello di un batch grande `batch_size × grad_accum_steps × n_gpus`.

### Gradient clipping

```python
torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.config.grad_clip)
```

Eseguito su `raw_model` (senza wrapper DDP) dopo che i gradienti sono già sincronizzati. Evita esplosione del gradiente, specialmente nelle fasi iniziali.

### Checkpoint

Salva solo su `master` (rank 0) per evitare scritture concorrenti. Il file contiene:
```python
{"step": step, "model": raw_model.state_dict(), "optimizer": optimizer.state_dict()}
```

---

## `load_checkpoint`

```python
def load_checkpoint(self, path: str):
    ckpt = torch.load(path, map_location=self.device)
    self.raw_model.load_state_dict(ckpt["model"])
    self.optimizer.load_state_dict(ckpt["optimizer"])
```

`map_location=self.device` garantisce che i tensori vengano caricati sulla GPU corretta indipendentemente da quante GPU avevi quando hai salvato.

---

## Come lanciarlo

**Single GPU:**
```bash
python trainer.py
```

**Multi GPU (es. 4 GPU):**
```bash
torchrun --nproc_per_node=4 trainer.py
```

`torchrun` spawna 4 processi, ognuno con `RANK ∈ {0,1,2,3}` e `LOCAL_RANK` uguale al rank locale. Il batch effettivo per step è:

```
batch_effettivo = batch_size × grad_accum_steps × n_gpus
```

Es. `batch_size=32`, `grad_accum_steps=4`, `n_gpus=4` → **512 sequenze per step**.

---

## Schema del flusso dati

```
BAM file(s)
    │
    ▼
BamDataset / MultiBamDataset        ← IterableDataset, shuffle a livello di bin
    │  yielda: ['+','A','C','M',...]
    ▼
_collate (per ogni batch)
    ├─ convert_tokens_to_ids        ← tokenizzazione
    └─ DataCollatorForLanguageModeling
           ├─ padding               ← porta tutte le seq alla stessa lunghezza
           └─ BERT masking          ← crea input_ids mascherati + labels
    │
    ▼
Core(input_ids, attention_mask)     ← forward NTv3
    │  ritorna logits (B, L, vocab_size)
    ▼
F.cross_entropy(logits, labels, ignore_index=-100)
    │
    ▼
loss.backward() → optimizer.step()
```
