import math
import torch
import torch.nn.functional as F
import contextlib


####copied as is###

def randomize_and_unmask(
    masked_tokens, data, masking_indices, random_percent, unmask_percent, specific_values
):
    """MLM style randomization and unmasking of a set percent of masked tokens"""
    device = masked_tokens.device
    randomize_mask = torch.bernoulli(torch.full(masked_tokens.shape, random_percent, device=device)).bool()
    randomize_mask = randomize_mask & masking_indices
    keep_mask = torch.bernoulli(torch.full(masked_tokens.shape, unmask_percent, device=device)).bool()
    keep_mask = keep_mask & masking_indices

    # Replace % of masked with random tokens
    indices = torch.randint(low=0, high=len(specific_values), size=masked_tokens.shape, device=device)
    random_tokens = specific_values[indices]

    masked_tokens[randomize_mask] = random_tokens[randomize_mask]

    # Revert % of masked tokens which should be unchanged
    masked_tokens[keep_mask] = data[keep_mask]

    return masked_tokens


####copied as is#####

def mask_helper(mask, prob):
    ### adapted from lucidrains mlm_pytorch

    batch, seq_len, device = *mask.shape, mask.device
    max_masked = math.ceil(prob * seq_len)

    num_tokens = mask.sum(dim=-1, keepdim=True)
    mask_excess = mask.cumsum(dim=-1) > (num_tokens * prob).ceil()
    mask_excess = mask_excess[:, :max_masked]

    rand = torch.rand((batch, seq_len), device=device)
    _, sampled_indices = rand.topk(max_masked, dim=-1)
    sampled_indices = (sampled_indices + 1).masked_fill_(mask_excess, 0)

    new_mask = torch.zeros((batch, seq_len + 1), device=device)
    new_mask.scatter_(-1, sampled_indices, 1)
    return new_mask[:, 1:].bool()

#####added mask token id argument allowing ovveride of the previously defined one######

def get_mlm_masks_override(
    data,
    pad_token,
    eod_token,
    eod_mask_loss,
    pad_mask_loss,
    padded_vocab_size,
    mask_token_id,
    mask_percent=0.15,
    random_percent=0.1,
    unmask_percent=0.1,
):
    """
    Generate masks, position ids, and an attention mask for MLM training.

    Parameters:
        data (torch.Tensor): Input tensor containing token IDs.
        pad_token (int): Token ID used for padding.
        eod_token (int): Token ID used for end of document.
        eod_mask_loss (bool): Whether to mask the loss calculation at EOD tokens.
        pad_mask_loss (bool): Whether to mask the loss calculation at PAD tokens.
        padded_vocab_size (int): From global config, size of vocab for random tokens.
        mask_percent(float): Percent of sequence to be masked
        random_percentage (float): Percent of masked positions to be replaced with random tokens
        unmask_percentage (float): Percent of masked positions to be replaced with original

    Returns:
        tuple: (masked_tokens, loss_mask, position_ids, attention_mask)
    """

    device = data.device

    MASK_TOKEN_ID = mask_token_id  # underscore '_' is the mask token

    # 4 DNA base pairs: 65, 84, 67, 71
    # 20 Amino Acids, eos, pad: 0, 1, 65, 82, 78, 68, 67, 69, 81, 71, 72, 73, 76, 75, 77, 70, 80, 83, 84, 87, 89, 86
    # ESM2 style specific_values = torch.tensor([0, 48, 65, 82, 78, 68, 67, 69, 81, 71, 72, 73, 76, 75, 77, 70, 80, 83, 84, 87, 89, 86, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], device = device)
    specific_values = torch.arange(0, padded_vocab_size, device=device)
    masked_tokens = data.clone()

    masking_indices = mask_helper(masked_tokens, mask_percent)

    if eod_mask_loss:
        masking_indices[data == eod_token] = 0  # Ignore eod
    if pad_mask_loss:
        masking_indices[data == pad_token] = 0  # Ignore pad

    # Set all masked positions to the mask token
    masked_tokens[masking_indices] = MASK_TOKEN_ID

    # Randomize and unmask a % of the masked tokens
    masked_tokens = randomize_and_unmask(
        masked_tokens, data, masking_indices, random_percent, unmask_percent, specific_values
    )

    # Generate position IDs
    position_ids = torch.arange(data.size(1), dtype=torch.long, device=device)
    position_ids = position_ids.unsqueeze(0).repeat(data.size(0), 1)

    # Create attention_mask where True indicates the token should be attended to
    if pad_mask_loss:
        attention_mask = data != pad_token
    else:
        attention_mask = torch.ones(data.size(0), data.size(1), dtype=torch.bool, device=data.device)

    # Loss mask where True indicates the token should have a loss
    loss_mask = masking_indices
    return masked_tokens, loss_mask, position_ids, attention_mask

####added####
def collate_savanna(batch, pad_id, mask_id, vocab_size):
    # SequenceDataset.__getitem__ -> {"text": np.array(int64)} già in id-space
    # masking MLM fatto qui (nel worker del DataLoader, CPU) invece che nel training loop:
    # cosi' e' asincrono/nascosto dietro il compute GPU del batch precedente, come il
    # collator HF usato da JESICA (vedi profiler_asimmetries.md)
    # SequenceDataset._build_sample_idx always packs seq_length + 1 tokens per sample
    # (built for causal LM's input/target shift-by-one); the last token here is spurious,
    # bled in from the start of the next document. Savanna's own _get_batch_mlm drops it
    # the same way (tokens_[:, :-1]) since MLM doesn't need the extra shifted position.
    tokens = torch.stack([torch.from_numpy(sample["text"]) for sample in batch])[:, :-1]
    masked_tokens, loss_mask, position_ids, attention_mask = get_mlm_masks_override(
        tokens,
        pad_token=pad_id,
        eod_token=None,
        eod_mask_loss=False,
        pad_mask_loss=True,
        padded_vocab_size=vocab_size,
        mask_token_id=mask_id,
    )
    return {
        "tokens": tokens,
        "masked_tokens": masked_tokens,
        "loss_mask": loss_mask,
        "position_ids": position_ids,
        "attention_mask": attention_mask,
    }

###added####
def savanna_mlm_fwdbwd(trainer,data_loader,pad_id,mask_id, grad_accum_steps, profile = False):

    device = trainer.device
    model = trainer.model
    optim = trainer.optimizer
    tokenizer = trainer.tokenizer
    profiler = trainer.profiler

    optim.zero_grad()
    loss_accum = 0.0

    for micro in range(grad_accum_steps):
        if profile:
            profiler.start_data_tick()
        try:
            batch = next(trainer.data_it)
        except StopIteration:
            trainer.data_it = iter(data_loader)
            batch           = next(trainer.data_it)
        if profile:
            profiler.stop_data_tick()

        if profile:
            profiler.start_memcpy_tick()

        tokens         = batch["tokens"].to(device)
        input_ids      = batch["masked_tokens"].to(device)
        loss_mask      = batch["loss_mask"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        # position_ids non spostato su device: NucleotideTransformer3 usa RoPE, non lo consuma

        if profile:
            torch.cuda.synchronize()
            profiler.stop_memcpy_tick()

        sync_ctx = contextlib.nullcontext() if (
                    not trainer.ddp or micro == grad_accum_steps - 1
                ) else trainer.model.no_sync()

        with sync_ctx:
            if profile:
                profiler.start_compute_tick()

            logits = model(input_ids, attention_mask)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                tokens.view(-1),
                reduction='none',
            )
            loss = (loss * loss_mask.view(-1)).sum() / loss_mask.sum().clamp(min=1) / grad_accum_steps
            loss.backward()

            if profile:
                torch.cuda.synchronize()
                profiler.stop_compute_tick()

            loss_accum += loss.item()

    if trainer.config.grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), trainer.config.grad_clip)
    optim.step()
    if trainer.scheduler is not None:
        trainer.scheduler.step()

    return loss_accum