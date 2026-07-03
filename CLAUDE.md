# DL_BENCHMARK

Benchmarkare tre data pipeline per training su nanopore reads (throughput, stall I/O vs compute).

## Pipeline
1. **JESICA BAM** — `data_pipelines/jesica/ds_v2.py` — `BamDataset` + baitorch `.npy` ✅
2. **Savanna** — JSONL → `preprocess_data.py` → `.bin`/`.idx` → `MMapIndexedDataset`
3. **FASTA-per-bin** — BAM → un `.fasta` per bin 4096bp → DataLoader con `pysam.FastxFile`

## Profiling: DS_analyzer_subset
- `profiler_utils.py` / `utils.py` / `what_if_tool.py` — as-is dall'originale Microsoft
- `synthetic_data.py` — adattato: `torch.randint(0, 10, (B, 4096))` invece di immagini
- Output per run: `profile-<rank>.json` con `DATA`, `COMPUTE`, `MEMCPY`, `TRAIN`, `BATCHES`, `SAMPLES`
- Struttura run: **Job 1** synthetic | **Job 2** cold+warm sullo stesso nodo in sequenza (drop cache prima del primo, nessun drop tra i due)

## TODO

- [ ] `slurm_synthetic.sh` — `torchrun benchmark_runner.py` con `cfg.synthetic=True`
- [ ] `slurm_real.sh` — cold run → sposta `profile-*.json` in `run2/` → warm run → sposta in `run3/`
- [ ] `aggregate.py` — legge `run1/` `run2/` `run3/` → `MODEL.json` via `aggregate_run1_maps`
- [ ] Savanna data prepare: provare `pip install lm_dataformat`; se non va, patchare `yield_from_files` in `preprocess_data.py` con plain `json.loads` → lanciare su JSONL → benchmark
- [ ] FASTA-per-bin DataLoader: `IterableDataset` con shuffle bin + `pysam.FastxFile` → benchmark
- [ ] **Baitorch single-file memmap**: consolidare i `.npy` per-bin in un unico file numpy memmap per evitare il problema di milioni di file su filesystem distribuito (Lustre/GPFS); da implementare in `ds_v2.py`
- [ ] Confronto finale throughput

## Path chiave
| Cosa | Path |
|------|------|
| JESICA pipeline | `data_pipelines/jesica/ds_v2.py` |
| BAM training data | `/leonardo_scratch/fast/IscrC_KREIOS/JESICA/training/` |
| Savanna preprocess | `savanna/tools/preprocess_data.py` |
| DS_analyzer subset | `DS_analyzer_subset/` |
| Runner JESICA | `DS_analyzer_subset/jesica/benchmark_runner.py` |
| Conversione JSONL | `data_prepare/bam_to_jsonl.py` |
| Conversione FASTA | `data_prepare/bam_to_binned_fasta.py` |

## Parametri fissi
| Parametro | Valore |
|-----------|--------|
| vocab_size | 10 |
| seq_len / max_read_length | 4096 |
| batch_size | 8 |
| num_minibatches | 200 |
