"""SmaLLM pre-training utilities.

Reusable building blocks for a from-scratch pre-training run: a parameter-grouped
AdamW optimizer, a cosine learning-rate schedule with linear warmup, and a
training loop with bf16 autocast, gradient accumulation, and gradient clipping.

These are written for a single GPU (e.g. an RTX 3090). See ``train.py`` at the
repository root for an end-to-end example that wires them together.

Educational Notes:
########################################

As someone whose deep learning background primarily includes supervised learning,
it's different to not think in terms of epochs. It makes sense, though, that pre-training
doesn't iterate over a dataset multiple times (or maybe it does in some cases?) if you think
that text/tokens is essentially unlimited. I asked Claude for a concise explanation and here's
what it means in my words.

In LLM pre-training, the corpus is effectively unbounded relative to your compute budget.
FineWeb-edu is ~1.3 trillion tokens; the full FineWeb is ~15T. On a single 3090 (my personal GPU)
you will process maybe a few hundred million to a few billion tokens. And therefore, you will see
well under 1% of one epoch.

Chinchilla-optimal is roughly ~20 tokens per parameter for compute-optimall training. So a
124M model -> ~2.B tokens. Modern small models like Llama/Qwen deliberately over-trian far past
the 20:1 to hundreds or thousands of tokens/param because they want a small model that's cheap
at inference.

A useful calculation is

``tokens_seen = max_stps x micro_batch x grad_accum x seq_len``

How do you know when to stop?

1. **Compute budget**: You decide up front "I'll train for X tokens", set the LR schedule to land
its cosine decay exactly at that point, and stop there. The schedule matters: the cosine decay in
``cosine_lr`` is tied to ``max_steps``, so the model is "tuned" to finish at that horizon. If you stop
early you're stopping mod-decay at a higher LR and leave loss on the table; if you blow past ``max_steps``,
the LR is pinned at ``min_lr`` and progress crawls. That coupling is a big practical reason ``max_steps``
is fixed in advance.

2. **Compute-optimal scaling (Chinchilla)**: Some research suggest roughly 20 tokens per parameter
for compute-optimal training.

3. **Validation loss plateau/early stopping**: You hold out a validation set and watch the eval loss curve.
When it flattens, more steps aren't buying you much.

4. **Overfitting basically doesn't happen at this scale**: Classic overfitting doesn't really happen in
LLM pre-training because the model sees almost every token exactly once.
"""

from __future__ import annotations

import math
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn as nn

from tqdm import tqdm

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch.utils.data import DataLoader


def configure_optimizers(
    model: nn.Module,
    weight_decay: float,
    learning_rate: float,
    betas: tuple[float, float],
    device_type: str,
) -> torch.optim.AdamW:
    """Builds an AdamW optimizer with decoupled weight-decay parameter groups.

    Tensors of 2 or more dimensions (linear/embedding weights) are decayed;
    biases and 1-D normalization parameters are not. This is the standard
    GPT/Llama convention and avoids regularizing scales and offsets.

    Args:
        model: The model whose trainable parameters are optimized.
        weight_decay: Weight decay applied to the decay group (e.g. 0.1).
        learning_rate: Peak learning rate (the scheduler scales this).
        betas: AdamW ``(beta1, beta2)``, conventionally ``(0.9, 0.95)`` for LLMs.
        device_type: "cuda" or "cpu". Enables the fused AdamW kernel on CUDA.

    Returns:
        torch.optim.AdamW: The configured optimizer.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    use_fused = device_type == "cuda"
    return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, fused=use_fused)


def cosine_lr(
    step: int,
    warmup_steps: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """Cosine-decay learning rate with linear warmup.

    Warms up linearly from 0 to ``max_lr`` over ``warmup_steps``, then decays
    along a cosine curve to ``min_lr`` at ``max_steps`` and holds there.

    Args:
        step: Current optimizer step (0-indexed).
        warmup_steps: Number of linear warmup steps.
        max_steps: Step at which the cosine decay reaches ``min_lr``.
        max_lr: Peak learning rate.
        min_lr: Floor learning rate held after ``max_steps``.

    Returns:
        float: The learning rate for ``step``.
    """
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


@dataclass
class TrainConfig:
    """Hyperparameters for a pre-training run.

    Attributes:
        max_steps: Total optimizer steps to run.
        warmup_steps: Linear warmup steps for the LR schedule.
        grad_accum_steps: Micro-batches accumulated per optimizer step.
        max_lr: Peak learning rate.
        min_lr: Floor learning rate after cosine decay.
        weight_decay: Weight decay for the decay parameter group.
        betas: AdamW betas.
        grad_clip: Max global grad norm (0 disables clipping).
        log_every: Steps between log lines.
        ckpt_every: Steps between checkpoint saves (0 disables).
        ckpt_path: Where to write checkpoints.
        compile: Whether to wrap the model in ``torch.compile``.
        eval_every: Steps between validation runs (0 disables).
        eval_iters: How many val batches to average over.
        best_ckpt_path: Optional, for best-val checkpoint.
        resume_path: Checkpoint to resume from. Empty (default) starts fresh; a
            path that does not exist is also treated as a fresh start.
    """

    max_steps: int = 1000
    warmup_steps: int = 100
    grad_accum_steps: int = 8
    max_lr: float = 6e-4
    min_lr: float = 6e-5
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    log_every: int = 10
    ckpt_every: int = 500
    ckpt_path: str = "smallm_ckpt.pt"
    compile: bool = True
    eval_every: int = 250
    eval_iters: int = 50
    best_ckpt_path: str = "smallm_best.pt"
    resume_path: str = ""


class Trainer:
    """Drives a single-GPU pre-training run.

    Holds the state that the loop threads together: model, optimizer, the
    (optionally compiled) forward callable, data iterators, and derived device
    flags -- so the individual steps stay free of long argument lists. Uses bf16
    autocast on CUDA (Ampere and newer support bf16 natively, so no
    ``GradScaler`` is needed), gradient accumulation to reach a large effective
    batch size, and gradient-norm clipping.

    Both loaders are expected to be "infinite" iterables of ``(x, y)``
    integer-token batches (e.g. wrapping ``PackedPretrainingDataset``); training
    stops after ``config.max_steps``. Call :meth:`fit` to run.

    Args:
        model: The SmaLLM model. Already moved to ``device`` by the caller.
        train_loader: Infinite iterable yielding ``(x, y)`` LongTensor batches.
        val_loader: Infinite iterable for validation, or ``None`` to disable it.
            Must not run dry: :meth:`_evaluate` pulls ``config.eval_iters``
            batches per eval without re-iterating.
        device: The torch device to train on.
        config: A ``TrainConfig`` of hyperparameters.
    """

    def __init__(
        self,
        model,
        train_loader,
        val_loader: DataLoader | None,
        device: torch.device,
        config: TrainConfig,
    ):
        self.model = model
        self.device = device
        self.config = config
        self.device_type = "cuda" if str(device).startswith("cuda") else "cpu"
        self.use_bf16 = self.device_type == "cuda" and torch.cuda.is_bf16_supported()

        self.optimizer = configure_optimizers(
            model, config.weight_decay, config.max_lr, config.betas, self.device_type
        )
        self.run_model = torch.compile(model) if config.compile else model
        if self.device_type == "cuda":
            torch.set_float32_matmul_precision("high")  # allow TF32 matmuls

        self.train_iter = iter(train_loader)
        # iter(None) raises TypeError, so build val_iter only when a loader is
        # provided. This is what makes validation truly optional.
        self.val_iter = iter(val_loader) if val_loader is not None else None
        self.best_val = float("inf")

    def _autocast_ctx(self):
        """The bf16 autocast context (or a no-op), shared by train and eval."""
        if self.use_bf16:
            return torch.autocast(device_type=self.device_type, dtype=torch.bfloat16)
        return nullcontext()

    def _train_step(self) -> tuple[float, float, int]:
        """Runs one optimizer step over ``grad_accum_steps`` micro-batches.

        Returns:
            (loss_accum, grad_norm, tokens) for the step. ``loss_accum`` is the
            mean micro-batch loss; ``tokens`` is the number of tokens seen.
        """
        self.optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(self.config.grad_accum_steps):
            x, y = next(self.train_iter)
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            with self._autocast_ctx():
                _, loss = self.run_model(x, y)
            # Scale so accumulated grads average (not sum) over micro-batches.
            loss = loss / self.config.grad_accum_steps
            loss_accum += loss.item()
            loss.backward()

        if self.config.grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.grad_clip
            )
        else:
            grad_norm = 0.0
        self.optimizer.step()

        tokens = x.numel() * self.config.grad_accum_steps
        return loss_accum, float(grad_norm), tokens

    @torch.inference_mode()
    def _evaluate(self) -> float:
        """Mean validation loss over ``config.eval_iters`` batches.

        Runs the uncompiled model under the same bf16 autocast as training, so
        the number is directly comparable to the training loss. ``inference_mode``
        covers gradients; ``model.eval()`` covers module behavior (e.g. dropout),
        so we toggle it and restore the caller's mode on exit.
        """
        was_training = self.model.training
        self.model.eval()
        running_loss = 0.0
        for _ in tqdm(range(self.config.eval_iters), desc="evaluating", leave=False):
            x, y = next(self.val_iter)
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            with self._autocast_ctx():
                _, loss = self.model(x, y)
            running_loss += loss.item()
        if was_training:
            self.model.train()
        return running_loss / self.config.eval_iters

    def _save_checkpoint(self, path: str, step: int):
        """Saves model, optimizer, step, best-val, and config to ``path``.

        The optimizer state and ``best_val`` are included (alongside the model
        weights) so a run can resume with AdamW's momentum/variance intact and
        the LR schedule aligned to ``step``.
        """
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "step": step,
                "best_val": self.best_val,
                "config": self.config,
            },
            path,
        )

    def _load_checkpoint(self, path: str) -> int:
        """Restores model, optimizer, and best-val state from ``path``.

        ``weights_only=False`` is required because the checkpoint stores the
        ``TrainConfig`` dataclass, not just tensors. Only load checkpoints you
        trust.

        Args:
            path: Checkpoint file written by :meth:`_save_checkpoint`.

        Returns:
            int: The step to resume training from (one past the saved step).
        """
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.best_val = ckpt.get("best_val", float("inf"))
        return ckpt["step"] + 1

    def fit(self):
        """Runs the training loop to ``config.max_steps`` and checkpoints."""
        cfg = self.config
        self.model.train()

        start_step = 0
        if cfg.resume_path and os.path.exists(cfg.resume_path):
            start_step = self._load_checkpoint(cfg.resume_path)
            print(f"resumed from {cfg.resume_path} at step {start_step}")

        pbar = tqdm(
            range(start_step, cfg.max_steps),
            desc="training",
            initial=start_step,
            total=cfg.max_steps,
        )
        for step in pbar:
            t0 = time.time()
            lr = cosine_lr(
                step, cfg.warmup_steps, cfg.max_steps, cfg.max_lr, cfg.min_lr
            )
            for group in self.optimizer.param_groups:
                group["lr"] = lr

            loss_accum, grad_norm, tokens = self._train_step()

            if self.device_type == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0

            pbar.set_postfix(
                loss=f"{loss_accum:.4f}",
                lr=f"{lr:.2e}",
                tok_s=f"{tokens / dt:,.0f}",
            )

            # Validation. cfg.eval_every is checked before the modulo so
            # eval_every == 0 disables it instead of raising ZeroDivisionError;
            # the whole block is skipped when no val loader was provided.
            if (
                self.val_iter is not None
                and cfg.eval_every
                and (step % cfg.eval_every == 0 or step == cfg.max_steps - 1)
                and step != 0  # Do NOT run on the first step!
            ):
                val_loss = self._evaluate()
                tqdm.write(f"step {step:5d} | val_loss {val_loss:.4f}")
                if val_loss < self.best_val:
                    self.best_val = val_loss
                    self._save_checkpoint(cfg.best_ckpt_path, step)
                    tqdm.write(
                        f"step {step:5d} | new best val_loss {val_loss:.4f} "
                        f"-> {cfg.best_ckpt_path}"
                    )

            if step % cfg.log_every == 0 or step == cfg.max_steps - 1:
                tqdm.write(
                    f"step {step:5d} | loss {loss_accum:.4f} | lr {lr:.2e} | "
                    f"grad_norm {grad_norm:.2f} | {dt * 1000:.0f} ms | "
                    f"{tokens / dt:,.0f} tok/s"
                )

            if cfg.ckpt_every and step > 0 and step % cfg.ckpt_every == 0:
                self._save_checkpoint(cfg.ckpt_path, step)

        self._save_checkpoint(cfg.ckpt_path, cfg.max_steps)
        print(f"done. final checkpoint -> {cfg.ckpt_path}")
