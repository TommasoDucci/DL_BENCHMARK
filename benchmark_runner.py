import os
import sys
import torch
import torch.distributed as dist
from types import SimpleNamespace
from torch.utils.data import DataLoader

sys.path.append("/leonardo/home/userexternal/tducci00/DL_BENCHMARK/data_pipelines/jesica")
sys.path.append("/leonardo/home/userexternal/tducci00/DL_BENCHMARK/DS_analyzer_subset")

from ds_v2 import BamDataset, GenomicTokenizer
from profiler_utils import DataStallProfiler
from synthetic_data import SyntheticClassificationIterator

# ── config ─────────────────────────────────────────────────────────────────────
cfg = SimpleNamespace(
    bam_path        = "/leonardo_scratch/fast/IscrC_KREIOS/JESICA/training/bam/GSC11.bam",
    baitorch_dir    = "/leonardo_scratch/large/userexternal/tducci00/JESICA/training/baitorch/GSC11/",
    contigs         = ['chr' + str(i) for i in range(1, 23)],
    batch_size      = 8,
    num_minibatches = 200,
    num_workers     = 4,
    max_read_length = 4096,
    vocab_size      = 10,
    synthetic       = False,  # True per synthetic run
)


def collate_fn(batch: list, tokenizer: GenomicTokenizer, max_length: int) -> torch.Tensor:
    ids = []
    for seq in batch:
        token_ids = tokenizer.convert_tokens_to_ids(seq)[:max_length]
        token_ids += [0] * (max_length - len(token_ids))
        ids.append(token_ids)
    return torch.tensor(ids, dtype=torch.long)  # (B, L)


def mock_compute(device: torch.device):
    # matmul calibrato per simulare ~200ms di forward+backward su GPU
    x = torch.randn(cfg.max_read_length, 512, device=device)
    for _ in range(4):
        x = torch.matmul(x, x.T[:512, :])
    torch.cuda.synchronize(device)


if __name__ == '__main__':
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))

    if world_size > 1:
        dist.init_process_group('nccl')

    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')

    prof_args = SimpleNamespace(
        local_rank      = local_rank,
        world_size      = world_size,
        batch_size      = cfg.batch_size,
        num_minibatches = cfg.num_minibatches,
        synthetic       = cfg.synthetic,
        suffix          = str(local_rank),
        precreate       = False,
    )
    profiler = DataStallProfiler(prof_args)
    prof_args.dprof = profiler

    if cfg.synthetic:
        iterator = SyntheticClassificationIterator(prof_args)
        data_iter = iter(iterator)
        for _ in range(cfg.num_minibatches):
            profiler.start_data_tick()
            seq, _ = next(data_iter)   # memcpy ticks gestiti internamente dall'iterator
            profiler.stop_data_tick()
            profiler.start_compute_tick()
            mock_compute(device)
            profiler.stop_compute_tick()

    else:
        tokenizer = GenomicTokenizer()
        ds = BamDataset(
            bam_path        = cfg.bam_path,
            baitorch_dir    = cfg.baitorch_dir,
            contigs         = cfg.contigs,
            max_read_length = cfg.max_read_length,
        )
        loader = DataLoader(
            ds,
            batch_size  = cfg.batch_size,
            num_workers = cfg.num_workers,
            collate_fn  = lambda b: collate_fn(b, tokenizer, cfg.max_read_length),
        )
        data_iter = iter(loader)
        for _ in range(cfg.num_minibatches):
            profiler.start_data_tick()
            try:
                batch = next(data_iter)
            except StopIteration:
                break
            profiler.stop_data_tick()
            batch = batch.to(device)
            profiler.start_compute_tick()
            mock_compute(device)
            profiler.stop_compute_tick()

    profiler.stop_profiler()

    if world_size > 1:
        dist.destroy_process_group()
