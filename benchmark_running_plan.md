# Benchmark running plan — JESICA vs Savanna

Come si lancia davvero il confronto, usando `harness.py` (`DS-Analyzer/tool/`) invece di
reimplementare l'orchestrazione da zero.

## Decisione: harness.py sì, ma patchato

`harness.py` fa già la sequenza giusta (synthetic → cold → warm, righe 306-428) e spawna i
processi per GPU con le stesse env var (`RANK`/`LOCAL_RANK`/`WORLD_SIZE`) che uno script legge
normalmente. Due punti **non funzionano su Leonardo così come sono** e vanno patchati in
`DS-Analyzer/tool/utils.py` prima di lanciare qualunque cosa:

1. **`clear_cache()`** — fa `echo 3 > /proc/sys/vm/drop_caches`, richiede root. Su Leonardo non
   c'è nemmeno dentro un job SLURM. Va wrappato in `try/except` (o reso no-op): la cache pulita
   la garantisce allocare un nodo fresco per il Run2, non `drop_caches`.
2. **`get_dataset_stats()`** — fa `du -sh <dir>/train/` + `find -type f | wc -l`, assume un file
   per sample (layout ImageNet). Il nostro dato è un BAM + `baitorch.npy` mmap unico (JESICA) o
   `.bin`/`.idx` (Savanna) — va riscritta per i due formati.

Nessuna delle due dipende da come lanci harness.py (SLURM o no) — vanno fatte comunque.

## Contratto CLI che gli script di training devono rispettare

`harness.py` costruisce il comando per il training script con flag fissi (righe 178-190,
senza `--use_env`): `--local_rank`, `--nnodes`, `--node_rank`, `--batch-size`, `--workers`,
`--classes`, `--num_minibatches`, `--arch`, `--epochs`, più `--synthetic` **solo** durante Run1.
**`--synthetic` è l'unico modo in cui lo script sa in che run si trova** — va accettato con
`argparse`, non si può usare `--use_env` (altrimenti Run1/Run2/Run3 diventano indistinguibili
per lo script).

## Architettura dei due script di training

**Un solo modulo condiviso** con: parsing CLI (contratto sopra), setup DDP, tick del profiler
(`DataStallProfiler`: `start/stop_data_tick`, `start/stop_memcpy_tick` annidato dentro data,
`torch.cuda.synchronize()` prima di ogni `stop_*_tick`), e il "modello" — per ora matmul finti
calibrati (stile `mock_compute`), non un modello vero a valle. Motivo: così facendo, se cambio
un tick o una sync lo cambio in un posto solo, e il confronto resta sui dataloader, non su
differenze accidentali di instrumentazione tra le due copie.

**L'unica cosa che cambia tra le due entry point (JESICA / Savanna) è la costruzione di
dataset + dataloader**:
- JESICA: `BamDataset` (`data_pipelines/jesica/ds_v2.py`)
- Savanna: `MMapIndexedDataset` (via `preprocess_data.py` già girato su `.bin`/`.idx`)

Tutto il resto (tick, sync, contratto CLI, matmul finti) vive nel modulo condiviso e viene
importato da entrambi gli entry point.

## Lancio

Un solo job SLURM, un nodo, 4 GPU:

```bash
cd DS-Analyzer/tool
python harness.py \
    --nproc_per_node=4 \
    --workers=4 \
    --batch-size=8 \
    --num_minibatches=200 \
    --synthetic \
    /path/to/train_jesica.py \
    <eventuali argomenti posizionali per get_dataset_stats>
```

ripetuto identico con `/path/to/train_savanna.py`. Confronto finale sui due `MODEL.json`
(`SPEED_INGESTION`, `SPEED_DISK`, `SPEED_CACHED`, `DISK_THR`).

## Da fare (stato attuale)

- [ ] Patch `clear_cache()` e `get_dataset_stats()` in `DS-Analyzer/tool/utils.py`
- [ ] Modulo condiviso: CLI + DDP + profiler ticks + matmul finti
- [ ] `train_jesica.py` — solo `BamDataset` + DataLoader, resto dal modulo condiviso
- [ ] `train_savanna.py` — solo `MMapIndexedDataset` + DataLoader, resto dal modulo condiviso
- [ ] Verificare `AVG_SAMPLE_SIZE`/`TOTAL_SAMPLES` coerenti tra i due formati per un confronto equo
