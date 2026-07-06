# DS-Analyzer — come funziona davvero e come rimappa il vostro caso

Riferimento: repo originale Microsoft Research (VLDB'21) in `/leonardo/home/userexternal/tducci00/DS-Analyzer`.
Questo file rimpiazza il vecchio README (che descriveva solo un sottoinsieme di script "as-is") con una
mappa completa: **quale script fa cosa nella pipeline originale**, e **come si compone per misurare**:

1. capacità GPU pura (run sintetica, singola o multi-GPU)
2. tempo di fetch da disco
3. tempo di trasferimento RAM → VRAM (memcpy H2D)
4. tempo di forward pass
5. utilizzo GPU

---

## 1. I quattro livelli della pipeline originale

DS-Analyzer non è un unico script: sono 4 livelli che si compongono.

```
┌─────────────────────────────────────────────────────────────────────┐
│ LIVELLO 4 — ANALISI (offline, dopo i run)                            │
│   utils.aggregate_run1_maps()  → media/stddev tra JSON di più GPU    │
│   what_if_tool.py              → cache sizing (what-if predittivo)   │
├─────────────────────────────────────────────────────────────────────┤
│ LIVELLO 3 — ORCHESTRAZIONE (harness.py)                               │
│   Spawna il training script N volte (1 per GPU), gestisce i 3 run    │
│   (synthetic / cold / warm), il drop cache, il resource profiling    │
│   di sistema, il memory test, e scrive MODEL.json finale             │
├─────────────────────────────────────────────────────────────────────┤
│ LIVELLO 2 — SISTEMA (utils.py, free.sh, parseFree.sh, memory_thr.cc) │
│   dstat/free in background → disk throughput, CPU%, RAM              │
│   drop_caches (root) → forza cold cache                              │
│   memtest → banda di lettura RAM (per il sizing della cache)         │
├─────────────────────────────────────────────────────────────────────┤
│ LIVELLO 1 — ISTRUMENTAZIONE (profiler_utils.py, synthetic_data.py)   │
│   DataStallProfiler → timer manuali DENTRO il training loop          │
│   SyntheticClassificationIterator → tensori finti in RAM per Run 1   │
└─────────────────────────────────────────────────────────────────────┘
```

Il **Livello 1** è l'unico che tocca il vostro training loop. I livelli 2-4 sono infrastruttura
attorno (system monitoring, lancio processi, aggregazione). Per il vostro caso (SLURM/torchrun,
non `torch.distributed.launch` via subprocess come fa `harness.py`) il Livello 3 va reimplementato
a modo vostro — la logica però è quella descritta alla sezione 5.

---

## 2. File per file — repo originale (`DS-Analyzer/tool/`)

| File | Livello | Cosa fa |
|------|---------|---------|
| `harness.py` | 3 | Orchestratore: lancia il training script come subprocess (uno per GPU), esegue in sequenza Run1 (synthetic) → drop cache → Run2 (cold) → Run3 (warm, stessa allocazione, no drop) → memtest → dataset stats. Aggrega e scrive `MODEL.json`. |
| `profiler_utils.py` → `DataStallProfiler` | 1 | Timer manuali (`start/stop_data_tick`, `start/stop_compute_tick`, `start/stop_memcpy_tick`) da chiamare dentro al training loop. Scrive `profile-<rank>.json` (`MEMCPY`, `DATA`, `COMPUTE`, `TRAIN`, `BATCHES`, `SAMPLES`) e `time-<rank>.csv` (per-iterazione). Ignora le prime 5 iterazioni (`warmup` hardcoded). |
| `synthetic_data.py` → `SyntheticClassificationIterator` | 1 | Genera tensori random in RAM (bypassa completamente il dataloader reale) e li sposta su GPU dentro `start/stop_memcpy_tick`. Usato per il Run 1 (capacità GPU pura). |
| `utils.py` | 2 | Tre famiglie di funzioni indipendenti: <br>• `aggregate_run1_maps` (Livello 4, media/stddev multi-GPU) <br>• `start_resource_profiling`/`stop_resource_profiling` (lancia `dstat`+`free.sh` in background, parsa disco/CPU/RAM al termine) <br>• `clear_cache` (`echo 3 > /proc/sys/vm/drop_caches`, **richiede root**) |
| `free.sh` / `parseFree.sh` | 2 | Helper di sistema usati da `utils.py` per campionare `free -g` ogni secondo e convertirlo in CSV. |
| `memory_thr.cc` → `memtest` | 2 | Programma C++ (compilato da `prereq.sh`) che misura la banda di lettura RAM con N thread paralleli (N = worker totali). Alimenta `MEM_THR` nel `MODEL.json`, usato dal what-if tool per stimare la cache ottimale. **Manca nella vostra copia in `DS_analyzer_subset/`** — se vi serve `MEM_THR`, va copiato da qui. |
| `what_if_tool.py` | 4 | Legge un `MODEL.json` già aggregato e risponde: "a che velocità arrivo se metto in cache il X% del dataset?". Analisi predittiva, non profiling attivo. |
| `tool/image_classification/pytorch-imagenet-dali-mp.py` | riferimento | **Lo script che mostra dove vanno messi esattamente i tick nel training loop reale.** Vedi sezione 4 — è la parte più importante da leggere, non solo da copiare. |
| `tasks/image-classification/*`, `dist-minio/`, `docker/`, `fma-utils/`, `micro-scripts/` | fuori scope | Roba specifica di CoorDL/DALI multi-server e dataset audio/musica. Non serve per il vostro caso (nessun CoorDL, nessun caching distribuito custom). |

---

## 3. I vostri 5 obiettivi → cosa li misura

### 3.1 Capacità GPU pura (run sintetica, 1 o N GPU)

**Meccanismo:** Run 1 di `harness.py` (`run_synthetic`) = `SyntheticClassificationIterator` (tensori
random pre-generati in RAM, niente I/O) + `DataStallProfiler`, un processo per GPU.

**Numero da guardare:** `SPEED_INGESTION = SAMPLES / COMPUTE` dal `profile-<rank>.json` di quel run.

**Multi-GPU:** ogni `profile-<rank>.json` riporta già `SAMPLES` calcolato come
`world_size * batch_size` per batch (vedi `stop_compute_tick` in `profiler_utils.py`) — cioè è già
il conteggio *globale* di sample processati in quello step, non la quota del singolo rank. Quindi
non serve sommare tra rank: la `SPEED` di un qualsiasi rank è già il throughput aggregato del
job (assumendo step sincroni tra i processi, come in DDP). Per confrontare 1 vs N GPU, lanciate lo
stesso Run 1 con `world_size` diverso e confrontate `SPEED_INGESTION`.

### 3.2 Tempo di fetch da disco

**Meccanismo:** tecnica *differenziale* a 2 run (Run 2 e Run 3 di `harness.py`), stesso identico
codice, cambia solo lo stato della page cache:

- **Run 2 (cold):** `utils.clear_cache()` **prima** di partire (drop page cache) → poi training reale.
  `DATA_run2` = tempo di fetch da disco + preprocessing.
- **Run 3 (warm):** stesso training, lanciato **subito dopo** Run 2, **senza** droppare la cache
  di nuovo → i file sono già in page cache RAM. `DATA_run3` = solo preprocessing (I/O quasi gratis).

```
Fetch stall = DATA_run2 − DATA_run3
```

**Nota per voi:** `clear_cache()` richiede `root` (nel Docker originale gira privilegiato). Su
Leonardo non avrete questo accesso — l'equivalente pratico è **allocare un nodo SLURM fresco** per
il Run 2 (page cache vuota per costruzione) e rilanciare il Run 3 **sullo stesso nodo, nello stesso
job**, subito dopo, senza far nulla in mezzo. È esattamente l'approccio già descritto nel vostro
`todo.md` ("drop cache prima del primo, nessun drop tra i due") — corretto, tenetelo.

**Cross-check indipendente:** `utils.start_resource_profiling()`/`stop_resource_profiling()` attorno
al Run 2 vi dà anche `DISK_THR` (MB/s letti da `dstat`, colonna `read`) come misura di sistema,
indipendente dal timer applicativo.

### 3.3 Tempo di trasferimento RAM → VRAM (memcpy H2D)

**Meccanismo:** `start_memcpy_tick()` / `stop_memcpy_tick()` in `DataStallProfiler`, **annidati
dentro** la finestra `start_data_tick()`/`stop_data_tick()`. Nel riferimento (`synthetic_data.py`,
`SyntheticClassificationIterator.__next__`):

```python
self.args.dprof.start_memcpy_tick()
images = images.cuda(self.dev)
target = target.cuda(self.dev)
self.args.dprof.stop_memcpy_tick()
```

Per dati reali (Run 2/3) lo script di riferimento non ha bisogno di un `.cuda()` esplicito perché
DALI restituisce tensori già su GPU — ma nel vostro caso (DataLoader CPU-only + `.to(device)`
manuale) **dovete aggiungere voi gli stessi tick attorno al trasferimento**, con lo stesso
annidamento: `start_memcpy_tick()` → `batch = batch.to(device)` → `stop_memcpy_tick()`, il tutto
**prima** di `stop_data_tick()` (non dopo — altrimenti quel tempo sparisce dal profilo, non
diventa né `DATA` né `COMPUTE`, ed è esattamente il bug che avevate nel `benchmark_runner.py`
attuale: `batch.to(device)` è piazzato *tra* `stop_data_tick()` e `start_compute_tick()`, in una
terra di nessuno che non viene contata da nessun timer).

### 3.4 Tempo di forward pass

**Attenzione:** DS-Analyzer, così com'è, **non isola il forward**. Guardando il loop di riferimento
(righe 483-526 di `pytorch-imagenet-dali-mp.py`):

```python
args.dprof.stop_data_tick()
args.dprof.start_compute_tick()
output = model(input_var)          # forward
loss = criterion(output, target_var)
loss.backward()                    # backward
optimizer.step()                   # step
torch.cuda.synchronize()
args.dprof.stop_compute_tick()
```

`COMPUTE` = forward + backward + optimizer.step() **insieme**. Se vi serve il forward isolato,
non esiste un tick dedicato: dovete aggiungerne uno voi, con lo stesso pattern (coppia
start/stop che accumula in un nuovo campo, es. `FWD`), inserito così:

```python
args.dprof.start_compute_tick()
args.dprof.start_fwd_tick()        # nuovo, da aggiungere a DataStallProfiler
output = model(input_var)
torch.cuda.synchronize()           # <- necessario: vedi nota sotto
args.dprof.stop_fwd_tick()
loss = criterion(output, target_var)
loss.backward()
optimizer.step()
torch.cuda.synchronize()
args.dprof.stop_compute_tick()
```

**Nota critica sui `torch.cuda.synchronize()`:** nel riferimento originale, ogni cambio di fase
(`stop_data_tick`/`start_compute_tick`, e `stop_compute_tick`) è preceduto da una sync esplicita.
Le operazioni CUDA sono asincrone: senza sync, un timer misura solo il tempo di *accodare* i kernel,
non quello di eseguirli — il "forward" o il "compute" osservato sarebbe artificialmente vicino a
zero, e il tempo reale di calcolo si scaricherebbe (in ritardo) sulla fase successiva. Se aggiungete
un tick per il forward, **sincronizzate prima di fermarlo**, altrimenti il numero non significa nulla.

### 3.5 Utilizzo GPU

**Non c'è.** DS-Analyzer monitora CPU/disco/RAM (`dstat`, `free`) ma non ha nessun meccanismo per
`nvidia-smi`/NVML — coerente col fatto che il paper originale indaga colli di bottiglia CPU/I/O, non
sotto-utilizzo GPU. Per questa metrica serve un sampler a parte, sullo stesso principio di
`free.sh` (loop in background che scrive su file), ma puntato alla GPU:

```bash
# analogo di free.sh, ma per la GPU
nvidia-smi --query-gpu=utilization.gpu,utilization.memory --format=csv -l 1 > gpu_util.csv &
```

oppure, se preferite restare in Python/PyTorch, `torch.cuda.utilization(device)` campionato con lo
stesso schema start/stop di `start_resource_profiling`/`stop_resource_profiling` in `utils.py`
(stesso file, stessa filosofia: lanci un sampler prima del training, lo fermi e parsi dopo).

---

## 4. Pattern di integrazione corretto — checklist

Nel vostro training loop, l'ordine corretto dei tick (real-data case) è:

```python
profiler.start_data_tick()
batch = next(data_iter)                 # fetch da disco (+ collate)
profiler.start_memcpy_tick()
batch = batch.to(device)                # H2D — DEVE stare qui dentro
profiler.stop_memcpy_tick()
torch.cuda.synchronize()                # prima di cambiare fase
profiler.stop_data_tick()

profiler.start_compute_tick()
output = model(batch)                   # forward
loss = criterion(output, target)
loss.backward()                         # backward
optimizer.step()
torch.cuda.synchronize()                # prima di cambiare fase
profiler.stop_compute_tick()
```

Checklist di correttezza:
- [ ] `.to(device)` è **dentro** la finestra data (non tra `stop_data_tick` e `start_compute_tick`)
- [ ] `torch.cuda.synchronize()` prima di ogni `stop_*_tick` che segue lavoro GPU asincrono
- [ ] `COMPUTE` include fwd+bwd+step — se serve isolare il forward, aggiungere un tick dedicato (3.4)
- [ ] `warmup=5` iterazioni escluse automaticamente da `DataStallProfiler` — usate `num_minibatches` ben sopra quella soglia
- [ ] per l'utilizzo GPU serve un sampler esterno, non è nel toolkit (3.5)

---

## 5. Come si ricompone il tutto (equivalente del vostro `harness.py`)

Il vostro caso non usa `harness.py` (quello spawna processi con `torch.distributed.launch`-style,
voi userete `torchrun`/SLURM), ma la sequenza logica di run resta identica:

```
Job SLURM 1 (nodo fresco)
  └─ Run "synthetic": SyntheticClassificationIterator + DataStallProfiler
     → profile-*.json  → SPEED_INGESTION = SAMPLES/COMPUTE

Job SLURM 2 (nodo fresco, page cache vuota per costruzione)
  ├─ Run "cold": dataset reale, DataStallProfiler
  │  → profile-*.json  → DATA_run2, sposta in run2/
  └─ Run "warm": stesso identico run, subito dopo, stesso nodo
     → profile-*.json  → DATA_run3, sposta in run3/

Offline (Livello 4):
  aggregate_run1_maps su ciascun set di profile-*.json (se multi-GPU)
  Fetch stall = DATA_run2 − DATA_run3
  Prep stall  = DATA_run3 − COMPUTE_run1
  GPU compute = COMPUTE_run1
```

`MODEL.json` (per usare `what_if_tool.py`) va costruito a mano aggregando i 3 run più
`MEM_THR` (da `memtest`, da copiare da `DS-Analyzer/tool/memory_thr.cc`) e
`AVG_SAMPLE_SIZE`/`TOTAL_SAMPLES` (nel repo originale presi con `du -sh`/`find | wc -l` su una
cartella di file — per voi vanno ricalcolati sul formato dati reale: dimensione totale
BAM/`.bin`+`.idx` diviso numero di read/documenti).
