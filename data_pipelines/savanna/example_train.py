"""
example_train.py — dal prefix .bin/.idx al training loop, pipeline dati Savanna.

Preprocessing atteso con --tokenizer-type GenomicCharTokenizer (vocab a 10 simboli, stesso
vocab-space di GenomicTokenizer/JESICA — vedi PIPELINE.md). Il masking MLM va fatto con una
fork parametrizzata di savanna.utils.get_mlm_masks: la funzione originale ha MASK_TOKEN_ID=95
hardcoded (corretto per CharLevelTokenizer, non per questo vocab compatto 0-9).

Uso: python example_train.py
"""
import sys
sys.path.append('/leonardo/home/userexternal/tducci00/DL_BENCHMARK/data_pipelines/savanna/savanna_repo/savanna')
sys.path.append('/leonardo/home/userexternal/tducci00/DL_BENCHMARK/data_pipelines/jesica')
from savanna.data.data_utils import build_the_dataset
from ds_v2 import GenomicTokenizer
from mlm_masks import get_mlm_masks  # fork di savanna.utils.get_mlm_masks, mask_token_id parametrizzato
from utils.ntv3 import NTv3Config, Core
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader


def collate_savanna(batch):
    # SequenceDataset.__getitem__ -> {"text": np.array(int64)} già in id-space
    return torch.stack([torch.from_numpy(sample["text"]) for sample in batch])


if __name__ == '__main__':
    data_prefix = "/leonardo_scratch/fast/IscrC_KREIOS/JESICA/savanna/prefix_text_GenomicCharTokenizer_document"
    batch_size      = 8
    num_minibatches = 200
    seq_length      = 4096
    device          = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = GenomicTokenizer()
    mask_id   = tokenizer.vocab["[MASK]"]
    pad_id    = tokenizer.vocab["[PAD]"]

    ds = build_the_dataset(
        data_prefix=data_prefix,
        name="bench",
        data_impl="mmap",
        num_samples=num_minibatches * batch_size,
        seq_length=seq_length,
        seed=42,
        skip_warmup=True,
        # ogni read è già paddata a seq_length in bam_to_jsonl.py: senza questo,
        # SequenceDataset concatena read/documenti adiacenti per riempire seq_length
        enforce_sample_length=seq_length,
    )
    loader = DataLoader(ds, batch_size=batch_size, num_workers=4, pin_memory=True,
                        collate_fn=collate_savanna)

    cfg = NTv3Config(
        vocab_size=len(tokenizer.vocab),
        token_embed_dim=16,
        embed_dim=512,
        ffn_dim=1024,
        n_heads=8,
        head_dim=64,
        n_layers=6,
        n_downsamples=5,
        rope_base=10_000,
        pad_token_id=pad_id,
    )
    model = Core(cfg).to(device)
    optim = AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.98), weight_decay=0.03)

    model.train()
    data_it = iter(loader)
    for step in range(1, num_minibatches + 1):
        try:
            tokens = next(data_it)
        except StopIteration:
            data_it = iter(loader)
            tokens  = next(data_it)
        tokens = tokens.to(device)

        # stesso punto in cui Savanna applica il masking nel suo forward_step
        # (training.py:_get_batch_mlm), non nel collate_fn/DataLoader
        input_ids, loss_mask, position_ids, attention_mask = get_mlm_masks(
            data=tokens,
            pad_token=pad_id,
            mask_token=mask_id,          # fork: parametrizzato, vedi mlm_masks.py
            eod_token=None,
            eod_mask_loss=False,
            pad_mask_loss=True,
            padded_vocab_size=len(tokenizer.vocab),
        )

        logits = model(input_ids, attention_mask)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            tokens.view(-1),
            reduction='none',
        )
        loss = (loss * loss_mask.view(-1)).sum() / loss_mask.sum().clamp(min=1)

        optim.zero_grad()
        loss.backward()
        optim.step()

        if step % 10 == 0:
            print(f"step {step:4d}/{num_minibatches} | loss {loss.item():.4f}")
