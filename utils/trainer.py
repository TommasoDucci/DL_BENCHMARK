"""
trainer.py  —  MLM pre-training per Jesica / NTv3
Struttura simile al Trainer esistente, multi-GPU via torchrun + DDP.

Single GPU:  python trainer.py
Multi  GPU:  torchrun --nproc_per_node=<N> trainer.py
"""

import contextlib
import os
import random
import sys
import time
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from profiler_utils import DataStallProfiler

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from transformers import DataCollatorForLanguageModeling


def _collate_fn(batch, tokenizer, collator):
    encoded = [{"input_ids": tokenizer.convert_tokens_to_ids(seq)} for seq in batch]
    return collator(encoded)



class Trainer:

    @staticmethod
    def get_config_keys():
        return ("device", "num_workers", "seed", "mlm_args", "grad_clip", "compile")

    def __init__(self, config, model, dataset, tokenizer, optimizer, scheduler=None,
                 profiler: "DataStallProfiler | None" = None):
        self.config    = SimpleNamespace(**config)
        self.model     = model
        self.dataset   = dataset
        self.tokenizer = tokenizer
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.history   = None
        self.profiler = profiler

        # ── DDP ───────────────────────────────────────────────────────────────
        self.ddp = int(os.environ.get("RANK", -1)) != -1
        if self.ddp:
            dist.init_process_group("nccl")
            self.rank       = dist.get_rank()
            self.world_size = dist.get_world_size()
            self.local_rank = int(os.environ["LOCAL_RANK"])
            self.device     = f"cuda:{self.local_rank}"
            torch.cuda.set_device(self.device)
        else:
            self.rank, self.world_size, self.local_rank = 0, 1, 0
            if self.config.device == "auto":
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                self.device = self.config.device

        self.master = self.rank == 0
        print(f"[rank {self.rank}] running on {self.device}")

        self.model = self.model.to(self.device)

        if self.ddp:
            self.model = DDP(self.model, device_ids=[self.local_rank])
            if self.config.compile:
                self.model = torch.compile(self.model, dynamic=True)

        self.raw_model = self.model.module if self.ddp else self.model

        # ── MLM collator HF ────────────────────────────────────────────────────
        self.collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=True,
            **(self.config.mlm_args)
        )

    # ── stima loss su N batch ─────────────────────────────────────────────────
    @torch.no_grad()
    def _estimate_loss(self, train_loader, eval_steps: int) -> float:
        self.model.eval()
        losses, it = [], iter(train_loader)
        for _ in range(eval_steps):
            try:
                batch = next(it)
            except StopIteration:
                break
            logits = self.model(
                batch["input_ids"].to(self.device),
                batch["attention_mask"].to(self.device),
            )
            labels = batch["labels"].to(self.device)
            L = min(logits.shape[1], labels.shape[1])  # to handle cropping or padding during fwd_pass
            losses.append(F.cross_entropy(
                logits[:, :L].reshape(-1, logits.size(-1)),
                labels[:, :L].reshape(-1),
                ignore_index=-100,
            ).item())
        self.model.train()
        return sum(losses) / len(losses) if losses else float("nan")
    
    def init_train(self, use_wandb, project_name, batch_size, out_dir, num_steps, grad_accum_steps,
                   split = 0.9):
        self.history = {"train_loss": [], "val_loss": [], "val_step": []}
        profile = self.profiler is not None

        if self.master:
            os.makedirs(out_dir, exist_ok=True)
            if use_wandb:
                import wandb
                wandb.init(
                    project=project_name or "jesica_mlm",
                    config={"batch_size": batch_size,
                            "num_steps": num_steps, "grad_accum": grad_accum_steps},
                )

        random.seed(self.config.seed + self.rank)
        torch.manual_seed(self.config.seed + self.rank)
        collate = partial(_collate_fn, tokenizer=self.tokenizer, collator=self.collator)

        if split is not None:
            ds_train, ds_val = self.dataset.split(split)
            return profile, ds_train, ds_val, collate
        else:
            return profile, self.dataset, None, collate

    def logging(self, step, use_wandb, num_steps, loss_accum,profile):
        ms = (time.perf_counter() - self.t0) * 100  # 1000 ms / 10 steps
        current_lr = self.optimizer.param_groups[0]["lr"]
        print(f"step {step:6d}/{num_steps} | loss {loss_accum:.4f} "
              f"| lr {current_lr:.2e} | {ms:.1f} ms/step")
        self.history["train_loss"].append(loss_accum)
        if use_wandb:
            import wandb
            wandb.log({"train/loss": loss_accum, "train/lr": current_lr}, step=step)
        #if profile:
        #    self.profiler.sample_gpu()
        return

    def save_checkpoint(self,step,out_dir):
        torch.save(
            {"step": step,
             "model":     self.raw_model.state_dict(),
             "optimizer": self.optimizer.state_dict()},
            os.path.join(out_dir, f"ckpt_{step:07d}.pt"),
        )
        return

    def eval(self,step,val_loader,eval_steps,use_wandb):
            val_loss = self._estimate_loss(val_loader, eval_steps)
            print(f"  → val loss: {val_loss:.4f}")
            self.history["val_loss"].append(val_loss)
            self.history["val_step"].append(step)
            if use_wandb:
                import wandb
                wandb.log({"val/loss": val_loss}, step=step)

            return

    def fwd_bwd(self,grad_accum_steps,train_loader,profile):
            self.optimizer.zero_grad()
            loss_accum = 0.0

            for micro in range(grad_accum_steps):
                if profile:
                    self.profiler.start_data_tick()
                try:
                    batch = next(self.data_it)
                except StopIteration:
                    self.data_it = iter(train_loader)
                    batch        = next(self.data_it)
                if profile:
                    self.profiler.stop_data_tick()

                if profile:
                    self.profiler.start_memcpy_tick()

                input_ids = batch["input_ids"].to(self.device)
                attn_mask = batch["attention_mask"].to(self.device)
                labels    = batch["labels"].to(self.device)

                if profile:
                    torch.cuda.synchronize()
                    self.profiler.stop_memcpy_tick()

                sync_ctx = contextlib.nullcontext() if (            
                    not self.ddp or micro == grad_accum_steps - 1   
                ) else self.model.no_sync()

                with sync_ctx:
                    if profile:
                        self.profiler.start_compute_tick()

                    logits = self.model(input_ids, attn_mask)
                    L = min(logits.shape[1], labels.shape[1])  # to handle cropping or padding during fwd_pass
                    loss   = F.cross_entropy(
                        logits[:, :L].reshape(-1, logits.size(-1)),
                        labels[:, :L].reshape(-1),
                        ignore_index=-100,
                    ) / grad_accum_steps
                    loss.backward()
                    
                    if profile:
                        torch.cuda.synchronize()
                        self.profiler.stop_compute_tick()

                loss_accum += loss.item()


            if self.config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.grad_clip
                )
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            
            return loss_accum

    # ── loop di training ──────────────────────────────────────────────────────
    def train(self, batch_size, num_steps, grad_accum_steps=1,
              eval_interval=None, eval_steps=50, save_interval=None,
              out_dir="checkpoints", use_wandb=False, project_name=None, logging = True):

        profile, ds_train, ds_val, collate = self.init_train(use_wandb, project_name, 
                                                    batch_size, out_dir, num_steps, 
                                                    grad_accum_steps, split = 0.9)

        train_loader = DataLoader(                                                      
            ds_train,
            batch_size=batch_size,
            num_workers=self.config.num_workers,
            pin_memory=True,
            collate_fn=collate,
            multiprocessing_context='spawn' if self.config.num_workers > 0 else None,
        )

        val_loader = DataLoader(
            ds_val,
            batch_size=batch_size,
            num_workers=self.config.num_workers,
            pin_memory=True,
            collate_fn=collate,
            multiprocessing_context='spawn' if self.config.num_workers > 0 else None,
        )

        self.model.train()
        self.data_it = iter(train_loader)
        self.t0      = time.perf_counter()

        for step in range(1, num_steps + 1):
            loss_accum = self.fwd_bwd(grad_accum_steps,train_loader,profile)

            # ── logging ───────────────────────────────────────────────────────
            if (self.master) and (step % 10 == 0) and (logging):
                self.logging(step, use_wandb, num_steps, loss_accum, profile)
            # ── eval ──────────────────────────────────────────────────────────
            if eval_interval is not None:
                if self.master and step % eval_interval == 0:
                    self.eval(step,val_loader,eval_steps,use_wandb)
            # ── checkpoint ────────────────────────────────────────────────────
            if save_interval is not None:
                if self.master and step % save_interval == 0:
                    self.save_checkpoint(step,out_dir)

            if (self.master) and (step % 10 == 0) and (logging):
                self.t0 = time.perf_counter()

        if profile:
            self.profiler.stop_profiler()
        if self.ddp:
            dist.destroy_process_group()
        if self.master and use_wandb:
            import wandb
            wandb.finish()

    # ── carica checkpoint ─────────────────────────────────────────────────────
    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.raw_model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        print(f"Loaded checkpoint from step {ckpt['step']}")
        return ckpt["step"]
    
    def synthetic_run(self, batch_size, num_steps):
        sys.path.append("/leonardo/home/userexternal/tducci00/DL_BENCHMARK/utils/DS-Analyzer/tool")
        from synthetic_data import SyntheticClassificationIterator

        self.history = {"train_loss": [], "val_loss": [], "val_step": []}

        random.seed(self.config.seed + self.rank)
        torch.manual_seed(self.config.seed + self.rank)

        args = SimpleNamespace(**{"precreate" : False,"batch_size": batch_size, "num_minibatches": num_steps,
                                   "tensor_type": "seq", "tokenizer" : self.tokenizer, "mask_rate" : 0.15,
                                   "local_rank" : self.profiler.args.local_rank})

        loader = SyntheticClassificationIterator(args)

        self.model.train()
        self.data_it = iter(loader)
        self.t0      = time.perf_counter()

        for step in range(1, num_steps + 1):
            loss_accum = self.fwd_bwd(1,loader,True)
            # ── logging ───────────────────────────────────────────────────────
            if self.master and step % 10 == 0:
                self.logging(step, False, num_steps, loss_accum, True)

        if self.profiler is not None:
            self.profiler.stop_profiler()
        if self.ddp:
            dist.destroy_process_group()

def train_savanna(trainer, profile, batch_size,
                  num_steps, grad_accum_steps=1, save_interval=None,
                  out_dir="checkpoints", use_wandb=False, project_name=None,logging = True):
    sys.path.append("/leonardo/home/userexternal/tducci00/DL_BENCHMARK/data_pipelines/savanna")
    from savanna_overrides_utils import savanna_mlm_fwdbwd, collate_savanna

    if project_name is None:
        project_name = 'savanna'

    profile, ds_train, _, collate = trainer.init_train(use_wandb, project_name,
                                                            batch_size, out_dir, num_steps,
                                                            grad_accum_steps, split = None)
    pad_id = trainer.tokenizer.pad_id
    mask_id = trainer.tokenizer.mask_id
    vocab_size = len(trainer.tokenizer.vocab)

    loader = DataLoader(ds_train,
                        batch_size=batch_size,
                        num_workers=trainer.config.num_workers,
                        pin_memory=True,
                        collate_fn=partial(collate_savanna, pad_id=pad_id, mask_id=mask_id, vocab_size=vocab_size),
                        multiprocessing_context='spawn' if trainer.config.num_workers > 0 else None,
                        shuffle = False
                        )

    trainer.model.train()
    trainer.data_it = iter(loader)
    trainer.t0      = time.perf_counter()
    

    for step in range(1, num_steps + 1):
        loss_accum = savanna_mlm_fwdbwd(trainer,loader,pad_id,mask_id, grad_accum_steps, profile)

        # ── logging ───────────────────────────────────────────────────────
        if (trainer.master) and (step % 10 == 0) and logging:
            trainer.logging(step, use_wandb, num_steps, loss_accum, profile)
        # ── eval ──────────────────────────────────────────────────────────
        #skipped
        # ── checkpoint ──────────────────────────────────────────────────── 
        if save_interval is not None:
            if trainer.master and step % save_interval == 0:
                trainer.save_checkpoint(step,out_dir)

    if profile:
        trainer.profiler.stop_profiler()
    if trainer.ddp:
        dist.destroy_process_group()
    if trainer.master and use_wandb:
        import wandb
        wandb.finish()


class SchedulerWithWarmUp:
    def __init__(self, warmup_steps, scheduler, lr_target):
        self.warmup_steps = warmup_steps
        self.scheduler    = scheduler
        self.optimizer    = scheduler.optimizer
        self.lr_target    = lr_target
        self._step_count  = 0

    def step(self):
        self._step_count += 1
        if self._step_count <= self.warmup_steps:
            for pg in self.optimizer.param_groups:
                pg["lr"] = min(pg["lr"] + self.lr_target / self.warmup_steps, self.lr_target)
            # tiene sincronizzato il contatore interno dello scheduler cosine, senza
            # farlo avanzare col suo .step() (che sovrascriverebbe il lr del warmup)
            self.scheduler.last_epoch = self._step_count
        else:
            self.scheduler.step()

