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


@torch.inference_mode()
def estimate_loss(
    model,
    val_iter,
    device: torch.device,
    use_bf16: bool,
    eval_iters: int,
) -> float:
    """Estimates mean validation loss over a fixed number of batches.

    Runs under ``torch.inference_mode`` (no autograd) and the same bf16 autocast
    used in training, so the returned number is directly comparable to the
    training loss. ``inference_mode`` handles gradients; ``model.eval()`` is still
    needed because it controls module behavior (e.g. dropout), so we toggle it and
    restore the caller's mode on exit.

    Args:
        model: The SmaLLM model (the uncompiled module is fine here).
        val_iter: Iterator yielding ``(x, y)`` LongTensor batches from the
            held-out validation set.
        device: The torch device to evaluate on.
        use_bf16: Whether to run the forward pass under bf16 autocast.
        eval_iters: Number of validation batches to average over.

    Returns:
        float: Mean per-batch cross-entropy loss over ``eval_iters`` batches.
    """
    was_training = model.training
    model.eval()
    device_type = "cuda" if str(device).startswith("cuda") else "cpu"

    running_loss = 0.0
    for _ in tqdm(range(eval_iters), desc="evaluating", leave=False):
        x, y = next(val_iter)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        ctx = (
            torch.autocast(device_type=device_type, dtype=torch.bfloat16)
            if use_bf16
            else nullcontext()
        )
        with ctx:
            _, loss = model(x, y)
        running_loss += loss.item()

    if was_training:
        model.train()
    return running_loss / eval_iters


def train(
    model,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    device: torch.device,
    config: TrainConfig,
):
    """Runs the pre-training loop.

    Uses bf16 autocast on CUDA (Ampere and newer support bf16 natively, so no
    ``GradScaler`` is needed), gradient accumulation to reach a large effective
    batch size, and gradient-norm clipping. Both loaders are expected to be
    "infinite" iterables of ``(x, y)`` integer-token batches (e.g. wrapping
    ``PackedPretrainingDataset``); training stops after ``max_steps``.

    Args:
        model: The SmaLLM model. Already moved to ``device`` by the caller.
        train_loader: Infinite iterable yielding ``(x, y)`` LongTensor batches.
        val_loader: Infinite iterable for validation, or ``None`` to disable it.
            Must not run dry: ``estimate_loss`` pulls ``config.eval_iters``
            batches per eval without re-iterating.
        device: The torch device to train on.
        config: A ``TrainConfig`` of hyperparameters.
    """
    device_type = "cuda" if str(device).startswith("cuda") else "cpu"
    use_bf16 = device_type == "cuda" and torch.cuda.is_bf16_supported()

    optimizer = configure_optimizers(
        model, config.weight_decay, config.max_lr, config.betas, device_type
    )

    run_model = torch.compile(model) if config.compile else model
    if device_type == "cuda":
        torch.set_float32_matmul_precision("high")  # allow TF32 matmuls

    train_iter = iter(train_loader)
    # Guard the iter() call: iter(None) raises TypeError, so build val_iter only
    # when a loader is provided. This is what makes validation truly optional.
    val_iter = iter(val_loader) if val_loader is not None else None
    model.train()

    pbar = tqdm(range(config.max_steps), desc="training")
    for step in pbar:
        t0 = time.time()
        lr = cosine_lr(
            step, config.warmup_steps, config.max_steps, config.max_lr, config.min_lr
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(config.grad_accum_steps):
            x, y = next(train_iter)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            ctx = (
                torch.autocast(device_type=device_type, dtype=torch.bfloat16)
                if use_bf16
                else nullcontext()
            )
            with ctx:
                _, loss = run_model(x, y)
            # Scale so accumulated grads average (not sum) over micro-batches.
            loss = loss / config.grad_accum_steps
            loss_accum += loss.item()
            loss.backward()

        if config.grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.grad_clip
            )
        else:
            grad_norm = 0.0
        optimizer.step()

        if device_type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0

        tokens = x.numel() * config.grad_accum_steps
        pbar.set_postfix(
            loss=f"{loss_accum:.4f}",
            lr=f"{lr:.2e}",
            tok_s=f"{tokens / dt:,.0f}",
        )

        # Run validation. ``config.eval_every`` is checked before the modulo so
        # eval_every == 0 disables it instead of raising ZeroDivisionError.
        if (
            val_iter is not None
            and config.eval_every
            and (step % config.eval_every == 0 or step == config.max_steps - 1)
        ):
            val_loss = estimate_loss(
                model, val_iter, device, use_bf16, eval_iters=config.eval_iters
            )
            tqdm.write(f"step {step:5d} | val_loss {val_loss:.4f}")

        if step % config.log_every == 0 or step == config.max_steps - 1:
            tqdm.write(
                f"step {step:5d} | loss {loss_accum:.4f} | lr {lr:.2e} | "
                f"grad_norm {float(grad_norm):.2f} | {dt * 1000:.0f} ms | "
                f"{tokens / dt:,.0f} tok/s"
            )

        if config.ckpt_every and step > 0 and step % config.ckpt_every == 0:
            torch.save(
                {"model": model.state_dict(), "step": step, "config": config},
                config.ckpt_path,
            )

    torch.save(
        {"model": model.state_dict(), "step": config.max_steps, "config": config},
        config.ckpt_path,
    )
    print(f"done. final checkpoint -> {config.ckpt_path}")
