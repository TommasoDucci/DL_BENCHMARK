# Benchmark running plan — JESICA vs Savanna

Come si lancia davvero il confronto, usando `harness.py` (`DS-Analyzer/tool/`) invece di
reimplementare l'orchestrazione da zero.

## Decisione: harness.py sì, ma patchato

`harness.py` fa già la sequenza giusta (synthetic → cold → warm, righe 306-428) e spawna i
processi per GPU con le stesse env var (`RANK`/`LOCAL_RANK`/`WORLD_SIZE`) che uno script legge
normalmente. Due punti **non funzionano su Leonardo così come sono** e vanno patchati in
`DS-Analyzer/tool/utils.py` (DONE)

Nessuna delle due dipende da come lanci harness.py (SLURM o no) — vanno fatte comunque.

## Contratto CLI che gli script di training devono rispettare

`harness.py` costruisce il comando per il training script con flag fissi (righe 178-190,
senza `--use_env`): `--local_rank`, `--nnodes`, `--node_rank`, `--batch-size`, `--workers`,
`--classes`, `--num_minibatches`, `--arch`, `--epochs`, più `--synthetic` **solo** durante Run1.
**`--synthetic` è l'unico modo in cui lo script sa in che run si trova** — va accettato con
`argparse`, non si può usare `--use_env` (altrimenti Run1/Run2/Run3 diventano indistinguibili
per lo script).

## Chi fa cosa

`harness.py` è solo orchestratore: spawna gli script di training come subprocess, aspetta,
legge i `profile-<rank>.json` che loro hanno scritto e li aggrega in `MODEL.json`. Non tocca
mai la GPU e non misura nulla lui stesso.

Le misure le fa lo script di training, chiamando `DataStallProfiler` (`profiler_utils.py`) nei
punti giusti del training loop: `start/stop_data_tick` attorno al fetch dal dataloader,
`start/stop_memcpy_tick` annidato dentro data attorno al `.cuda()`, `start/stop_compute_tick`
attorno a forward/backward, con `torch.cuda.synchronize()` chiamato a mano prima di ogni
`stop_*_tick` (il profiler non sincronizza da solo). Le prime 5 iterazioni sono warmup e
vengono scartate automaticamente.

