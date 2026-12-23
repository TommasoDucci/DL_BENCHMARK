# Rilancio dei test: cold cache e sharding di savanna

Promemoria di cosa cambiare in `DL_BENCHMARK` prima di rilanciare su Leonardo.

## Il problema in breve

1. **Cache.** Senza root, `utils.clear_cache()` di DS-Analyzer non svuota la page cache.
   Nel maxi job il ciclo `w = 1, 2, 3` rilegge gli stessi sample (seed fisso), che restano
   in RAM: le RUN2 "cold" con w ≥ 2 leggono in realtà dalla cache.
   Linux toglie pagine dalla cache solo quando manca memoria, e sul nodo ce n'è tanta.
2. **Sharding di savanna.** JessicaFetcher divide i bin per rank (`bins[rank::world_size]`
   in `_setup_iter`), savanna no: chiamando `build_the_dataset` direttamente si salta lo
   sharding che savanna fa in `build_train_valid_test_data_iterators`. A 4 GPU i 4 rank
   leggono gli stessi sample, quindi il disco lavora per uno e la cold di savanna risulta
   ottimistica.

---

## 1. Script `evict_cache.py`

### Dove metterlo
In `DL_BENCHMARK/utils/evict_cache.py`.

### Cosa fa
- Chiama `posix_fadvise(POSIX_FADV_DONTNEED)` su ogni file: il kernel butta le pagine di
  quel file dalla cache del nodo. Non serve root, basta poter leggere il file.
- Poi misura con `mincore()` quanta parte di ogni file è ancora in RAM e stampa un
  riepilogo (percentuale per file e totale). Così nei log hai la prova che la run è
  partita fredda.
- Esce con codice 1 se dopo l'eviction un file resta sopra l'1% in cache
  (soglia modificabile con `--max-resident`).

```bash
python evict_cache.py PATH [PATH ...]            # svuota e verifica
python evict_cache.py --check-only PATH [...]    # misura soltanto
python evict_cache.py --lustre PATH [...]        # prova anche lfs ladvise (cache dei server Lustre)
```
I PATH possono essere file o cartelle (visitate ricorsivamente); i glob li espande la shell.

### Dove chiamarlo
`harness.py` esegue in ordine: **RUN1** (sintetica, non tocca il dataset) → `clear_cache()`
(che fallisce) → **RUN2** (cold) → **RUN3** (warm).
Quindi basta svuotare la cache **subito prima di ogni `srun python "$HARNESS" ...`** nei
runner (`benchmark_runner1gp.slurm`, `benchmark_runner4gp.slurm`, `benchmark_runner_local.sh`).
RUN1 non legge il dataset, quindi RUN2 è la prima lettura dopo l'eviction.

Dopo `harness.py` lancia lo script con `--check-only`: deve risultare quasi tutto in cache,
e conferma che RUN3 è partita calda.

### Quali file per ogni pipeline
- **savanna**: tutto ciò che inizia con il prefisso del dataset, cioè `.bin`, `.idx` e i
  file indice `.npy` che `build_the_dataset` crea accanto (`*_doc_idx.npy`,
  `*_sample_idx.npy`, `*_shuffle_idx.npy`) → `"${DATASET_PATH}"*`
- **JESICA**: i BAM con i loro indici `.bai` e la cartella dei baitorch
  (`*_baitorch.npy`, `*_baitorch_slices.npy`, `*_bin_map.pkl`).

### Esempio per il runner Slurm

```bash
EVICT=/leonardo/home/userexternal/tducci00/DL_BENCHMARK/utils/evict_cache.py
BAMS_DIR=/leonardo_scratch/large/userexternal/tducci00/giab_for_dl_benchmark

for w in ${WORKERS_PER_GPU[@]}; do

    # ---------------- JESICA ----------------
    DATA_PIPELINE=jesica
    DATASET_PATH=/leonardo_scratch/large/userexternal/tducci00/baitorchs_for_benchmark
    # ... (OUT_DIR, mkdir come adesso)

    python "$EVICT" "$BAMS_DIR"/*.bam* "$DATASET_PATH" || exit 1
    srun python "$HARNESS" ...                      # invariato
    python "$EVICT" --check-only "$BAMS_DIR"/*.bam* "$DATASET_PATH"

    # ---------------- savanna ----------------
    DATA_PIPELINE=savanna
    DATASET_PATH=/leonardo_scratch/large/userexternal/tducci00/Savanna_dataset/4096b/HG001_text_GenomicCharTokenizer_document
    # ...

    python "$EVICT" "$DATASET_PATH"* || exit 1
    srun python "$HARNESS" ...                      # invariato
    python "$EVICT" --check-only "$DATASET_PATH"*

done
```

Note:
- Lo script Slurm gira sul nodo allocato, lo stesso dove `srun` lancia `harness.py`
  (`--nodes=1`), quindi l'eviction avviene sulla cache giusta. Se un giorno passi a più nodi,
  lancialo con `srun --ntasks-per-node=1 python "$EVICT" ...`, così gira su ogni nodo.
- `|| exit 1` ferma il job se l'eviction non riesce, invece di produrre numeri sbagliati.
- In `giab_for_dl_benchmark` il glob `*.bam*` prende anche BAM non usati: è innocuo.
- **Cache dei server Lustre (OSS).** `fadvise` svuota solo la cache del nodo. Con `--lustre`
  lo script prova anche `lfs ladvise -a dontneed`; se non è disponibile avvisa e prosegue.
  In quel caso, nel paper, dichiara che la cold si riferisce alla cache del nodo.
- **Prima prova veloce**: in un job interattivo, leggi un file (`cat file > /dev/null`),
  lancia `--check-only` (≈100%), poi lo script normale (≈0%). Se su Lustre resta alto,
  `fadvise` non è rispettato e conviene un job per configurazione su nodi diversi.

### (Opzionale) Rifare solo le RUN2 di JESICA con il resume
Per JESICA basta rifare la cold con w = 2, 3. `harness.py` salta le fasi già presenti nel
JSON passato con `--resume_json`:

```bash
D=.../1gpu/jesica/NTv3_100M/jobs-1/gpus-1/cpus-2      # una cartella per configurazione
cp -r "$D" "${D}_backup"                              # i risultati vengono sovrascritti
python -c "import json,sys; p=sys.argv[1]; d=json.load(open(p)); d.pop('RUN2',None); json.dump(d,open(p,'w'),indent=2)" "$D/MODEL.json"
# poi, nel runner, aggiungi a harness.py:   --resume_json="$D/MODEL.json"
```
Rifà solo RUN2 (con l'eviction prima) e ricalcola `SPEED_DISK` e `DISK_THR`.
RUN1 e RUN3 restano quelle vecchie.

---

## 2. `DistributedSampler` per savanna

Due modifiche, entrambe necessarie.

### a) `utils/trainer.py` → `train_savanna`

```python
from torch.utils.data.distributed import DistributedSampler   # in cima al file

# dentro train_savanna, prima del DataLoader:
sampler = None
if trainer.ddp:
    sampler = DistributedSampler(ds_train,
                                 num_replicas=trainer.world_size,
                                 rank=trainer.rank,
                                 shuffle=False,      # l'ordine lo decide già savanna (shuffle_idx, seed 42)
                                 drop_last=True)

loader = DataLoader(ds_train,
                    batch_size=batch_size,
                    sampler=sampler,                 # <-- nuovo
                    num_workers=trainer.config.num_workers,
                    pin_memory=True,
                    collate_fn=partial(collate_savanna, pad_id=pad_id, mask_id=mask_id, vocab_size=vocab_size),
                    multiprocessing_context='spawn' if trainer.config.num_workers > 0 else None,
                    shuffle=False)
```
`shuffle=False` nel sampler serve a non rimescolare di nuovo: `SequenceDataset` è già
mescolato con il seed. Con `drop_last=True` tutti i rank hanno lo stesso numero di sample.

### b) `training_script.py` (e `_local`) → più sample nel dataset

Con lo sharding ogni rank vede solo `1/world_size` dei sample. Oggi `get_savanna_dataset`
costruisce `num_minibatches * batch_size` sample in tutto: a 4 GPU ogni rank finirebbe i suoi
dopo un quarto degli step, e `savanna_mlm_fwdbwd` ricomincerebbe dall'inizio
(`StopIteration` → `iter(data_loader)`), **rileggendo sample già in cache**: la cold tornerebbe
falsata. Quindi il totale va moltiplicato per `world_size`:

```python
def get_savanna_dataset(data_prefix, batch_size, num_mini_batches, world_size=1):
    ds = build_the_dataset(
            data_prefix=data_prefix,
            name="bench",
            data_impl="mmap",
            num_samples=num_mini_batches * batch_size * world_size,   # <-- * world_size
            seq_length=4096,
            seed=42,
            skip_warmup=True,
            enforce_sample_length=4096,
            )
    return ds
```
e in `init_savanna_and_trainer`, nel ramo DDP:
```python
ds_train = get_savanna_dataset(args.dataset, args.batch_size, args.num_minibatches, trainer.world_size)
```
(nel ramo senza DDP resta `world_size=1`).

Note:
- Cambiando `num_samples` cambiano i nomi dei file indice: savanna li ricostruisce alla
  prima run (lo fa solo il rank 0, gli altri aspettano). Succede prima del training, fuori
  dai tick del profiler.
- `args.num_minibatches` è già raddoppiato da `harness.py` per RUN2 e RUN3, quindi non serve
  altro.
- Controllo rapido dopo la modifica: con `--logging`, a 4 GPU la loss iniziale dei rank deve
  essere diversa (batch diversi); prima era identica.

---

## 3. Cose minori da sistemare già che ci sei

- `train_savanna` e `Trainer.synthetic_run` aggiungono a `sys.path` dei percorsi di Leonardo
  scritti nel codice: con `training_script_local.py` savanna non trova
  `savanna_overrides_utils`. Conviene ricavare il percorso dalla posizione del file, ad es.
  `os.path.join(os.path.dirname(__file__), "..", "data_pipelines", "savanna")`.
- **Dataset**: savanna legge solo `HG001_...`, JESICA tutta `baitorchs_for_benchmark`.
  Controlla che contengano gli stessi campioni, oppure allineali.

---

## Checklist prima del lancio

- [ ] `evict_cache.py` copiato in `DL_BENCHMARK/utils/`
- [ ] prova veloce su Lustre in un job interattivo (≈100% → ≈0%)
- [ ] eviction + `--check-only` intorno a ogni `harness.py` nei runner
- [ ] `DistributedSampler` in `train_savanna`
- [ ] `num_samples * world_size` in `get_savanna_dataset`
- [ ] dataset di savanna e JESICA allineati (o differenza dichiarata)
- [ ] backup dei risultati vecchi (`Benchmark_out/for_first_draft`) prima di sovrascrivere
