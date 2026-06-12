# DS-Analyzer subset — script riutilizzabili su pipeline custom

Estratto da DS-Analyzer (Microsoft Research, VLDB'21).
Nessuna dipendenza da DALI, CoorDL o CUDA 10.1.
Funziona con qualsiasi ambiente PyTorch moderno.

---

## Script principali

### `profiler_utils.py` — usa direttamente
**Cosa fa:** strumenta il training loop con timer manuali e produce un `profile-<rank>.json` per GPU con i tempi aggregati di data loading e compute.

**Come si usa:** importi `DataStallProfiler`, aggiungi 4 chiamate nel loop:
```python
from profiler_utils import DataStallProfiler

profiler = DataStallProfiler(args)          # args deve avere: local_rank, suffix, synthetic, batch_size, world_size, num_minibatches
for batch in dataloader:
    profiler.start_data_tick()
    batch = next(data_iter)                 # tutto il DataLoader sta qui
    profiler.stop_data_tick()
    profiler.start_compute_tick()
    # forward + backward + optimizer.step()
    profiler.stop_compute_tick()
profiler.stop_profiler()
```

**Output JSON per GPU:**
```json
{ "MEMCPY": ..., "DATA": ..., "COMPUTE": ..., "TRAIN": ..., "BATCHES": ..., "SAMPLES": ... }
```

**Dipendenze pip:** `tqdm`, `colorama` (vedi `prereq.sh`)

---

### `utils.py` — usa direttamente
**Cosa fa:** tre gruppi di funzioni indipendenti.

1. **Aggregazione JSON multi-GPU** (`aggregate_run1_maps`): prende la lista di `profile-N.json` da tutti i rank e restituisce media + stddev. Utile dopo ogni run.

2. **Stampa formattata** (`print_as_table`, `print_all`): formatta i dizionari di stats con le unità giuste (samples/s, MB/s, GB, %).

3. **Monitoring di sistema** (`start_resource_profiling`, `stop_resource_profiling`, `clear_cache`): lancia `dstat` e `free.sh` in background durante il training e li parsa al termine. Dà throughput disco, utilizzo CPU, memoria. Richiede `dstat` installato e `sudo` per `clear_cache`.

**Nessuna dipendenza pip**, solo stdlib + `dstat` come tool di sistema.

---

### `what_if_tool.py` — usa direttamente (dopo aver raccolto i 3 run)
**Cosa fa:** legge il `MODEL.json` finale (prodotto aggregando i 3 run) e calcola la velocità di training attesa per ogni percentuale di dataset tenuta in RAM (da 0% a 100% in step del 5%). Risponde alla domanda: *"quanta RAM devo allocare su Leonardo per eliminare i fetch stall?"*

**Come si usa:**
```bash
python what_if_tool.py --model_path path/to/MODEL.json -q cache
```

**Cosa richiede nel MODEL.json:** `SPEED_INGESTION`, `SPEED_CACHED`, `DISK_THR`, `MEM_THR`, `AVG_SAMPLE_SIZE`, `TOTAL_SAMPLES`. Questi campi vanno costruiti manualmente aggregando i 3 run (vedi sezione workflow sotto).

**Nota:** il `what_if_tool.py` originale importa `synthetic_data` — se non ti serve il run sintetico automatico, commenta quella riga.

---

### `synthetic_data.py` — adatta per JESICA
**Cosa fa:** genera tensori sintetici in RAM per il run 1 (synthetic), misurando il tempo GPU puro senza bottleneck di I/O. Nella versione originale genera immagini `(B, 3, 224, 224)`.

**Per JESICA:** sostituire `getRandImgClassificationTensor` con tensori di token interi `torch.randint(0, vocab_size, (batch_size, seq_len))`. Il pattern `SyntheticClassificationIterator` — che chiama `start_memcpy_tick/stop_memcpy_tick` — rimane identico.

---

## Script di dipendenza

| File | Usato da | Cosa fa |
|------|----------|---------|
| `free.sh` | `utils.py` → `start_resource_profiling` | loop `free -g` ogni secondo su `free.out` |
| `parseFree.sh` | `utils.py` → `stop_resource_profiling` | converte `free.out` in CSV parsabile |
| `prereq.sh` | setup iniziale | installa `tqdm`, `colorama`; compila `memory_thr.cc` in `memtest` |

---

## Workflow per benchmarkare JESICA

I 3 run vanno lanciati separatamente (es. 3 job SLURM):

```
Run 1 — synthetic:   args.synthetic=True   → misura GPU compute puro
Run 2 — cold cache:  args.synthetic=False  → lancia su nodo fresco / dopo drop cache
Run 3 — warm cache:  args.synthetic=False  → rilancia subito dopo run 2 (dati già in page cache)
```

Dopo i 3 run, aggregare i JSON con `aggregate_run1_maps` da `utils.py` e costruire `MODEL.json` a mano:

```python
MODEL = {
    "RUN1": run1_stats,           # da profile-*.json run sintetico
    "RUN2": run2_stats,           # cold cache
    "RUN3": run3_stats,           # warm cache
    "SPEED_INGESTION": run1_stats["SAMPLES"] / run1_stats["COMPUTE"],
    "SPEED_DISK":      run2_stats["SAMPLES"] / run2_stats["TRAIN"],
    "SPEED_CACHED":    run3_stats["SAMPLES"] / run3_stats["TRAIN"],
    "DISK_THR":        run2_stats["READ"],    # da dstat
    "MEM_THR":         <output di memtest>,
    "AVG_SAMPLE_SIZE": <dimensione media sample in KB>,
    "TOTAL_SAMPLES":   <n campioni totali nel dataset>,
}
```

**Fetch stall** = `DATA_run2 - DATA_run3`  
**Prep stall**  = `DATA_run3 - DATA_run1`  
**GPU compute** = `COMPUTE_run1`
