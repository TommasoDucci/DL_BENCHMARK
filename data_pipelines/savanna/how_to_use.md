# 1. BAM → JSONL
python data_prepare/savanna/bam_to_jsonl.py \
  --bam_path <input.bam> \
  --out_file <output.jsonl> \
  --contigs canon \
  --meth

# 2. JSONL → .bin/.idx
python data_pipelines/savanna/savanna_repo/savanna/tools/preprocess_data.py \
  --input <output.jsonl> \
  --jsonl-keys text \
  --tokenizer-type GenomicCharTokenizer \
  --output-prefix <prefix> \
  --dataset-impl mmap \
  --workers <n>

L'output finale è <prefix>_text_GenomicCharTokenizer_document.bin + .idx

# Usare pipeline in uno script 
import sys
sys.path.append('/leonardo/home/userexternal/tducci00/DL_BENCHMARK/data_pipelines/savanna/savanna_repo')
from savanna.data.data_utils import build_the_dataset
import torch

ds = build_the_dataset(
    data_prefix="<prefix>_text_GenomicCharTokenizer_document",  # stesso prefisso usato in preprocess_data.py
    name="bench",
    data_impl="mmap",
    num_samples=n_batches * batch_size,
    seq_length=4096,
    seed=42,
    skip_warmup=True,
)

loader = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=<n>, pin_memory=True)



Ordine corretto per far funzionare Savanna in un contesto DDP multi-processo:

dist.init_process_group("nccl") (già fatto da Trainer.__init__)
mpu.initialize_model_parallel(model_parallel_size=1, pipe_parallel_size=1, context_parallel_size=1, data_parallel_size=world_size)
Poi build_the_dataset(...) / SequenceDataset(...)


Riepilogo per GPU singola:
import os
import torch.distributed as dist
from savanna import mpu

os.environ.setdefault("MASTER_ADDR", "localhost")
os.environ.setdefault("MASTER_PORT", "29500")

dist.init_process_group(backend="nccl", rank=0, world_size=1)
mpu.initialize_model_parallel(
    model_parallel_size=1,
    pipe_parallel_size=1,
    context_parallel_size=1,
    data_parallel_size=1,
)

# poi, solo ora:
ds = get_savanna_dataset(...)

Questo va fatto prima di costruire il dataset Savanna, indipendentemente da DDP o single-GPU — è un requisito di SequenceDataset._build_index_mappings, non del Trainer. Nel tuo training_script.py, ti conviene centralizzarlo in un'unica funzione (es. init_savanna_dist()) chiamata subito dopo parse_args() e prima di get_savanna_dataset, così copre sia il caso torchrun (dove dist.is_initialized() sarà già True per merito del Trainer, quindi salti l'init) sia il caso single-processo (dove va fatto esplicitamente prima che il Trainer esista).

Vuoi che scriva questa funzione in training_script.py, con il check if not dist.is_initialized() per coprire entrambi i casi senza doppia inizializzazione?
