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
