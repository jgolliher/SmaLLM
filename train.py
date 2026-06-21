"""End-to-end pre-training example for SmaLLM.

Streams FineWeb-edu, packs it into fixed-length blocks, and trains a small
decoder-only model on a single GPU. Tuned as a starting point for an RTX 3090
(24 GB); adjust ``MICRO_BATCH`` / ``GRAD_ACCUM`` / model size to taste.

    python train.py
"""

import hashlib

import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer

from smallm.pytorch import SmaLLM, TrainConfig, Trainer
from smallm.data import PackedPretrainingDataset

# --- Config ---------------------------------------------------------------
SEQ_LEN = 1024
MICRO_BATCH = 24  # per-step micro-batch; lower if you hit OOM
GRAD_ACCUM = 8  # effective batch = MICRO_BATCH * GRAD_ACCUM
# Token positions whose logits are materialized at once when computing the loss.
# The output head is the single largest VRAM consumer for a small model with a
# large vocab; chunking caps it (see SmaLLM._chunked_loss). None = full logits.
LOSS_CHUNK_SIZE = 8192
NUM_WORKERS = 4
VAL_MOD = 1000  # ~1/VAL_MOD of documents are held out for validation


def infinite(dataloader):
    """Yields batches forever, restarting the stream when it is exhausted."""
    while True:
        for batch in dataloader:
            yield batch


def in_val(example, mod=VAL_MOD):
    """Returns True for the ~1/mod of documents reserved for validation.

    Assignment is by a stable hash of the document ``id``, so a document always
    lands in the same split regardless of stream order, run, or worker process.
    ``hashlib`` is used rather than the builtin ``hash`` because the latter is
    salted per process and would disagree across DataLoader workers.

    Args:
        example: A dataset record with an ``id`` field.
        mod: Inverse fraction held out (e.g. 1000 holds out ~0.1%).

    Returns:
        bool: True if the document belongs to the validation split.
    """
    digest = hashlib.md5(example["id"].encode()).hexdigest()
    return int(digest, 16) % mod == 0


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")

    # FineWeb-edu ships only a "train" split, so we carve a held-out validation
    # set from it with a deterministic id hash. The two filters partition every
    # document, so train and val are disjoint by construction.
    stream = load_dataset("HuggingFaceFW/fineweb-edu", split="train", streaming=True)

    # --- TRAIN DATASET ---
    train_stream = stream.filter(lambda ex: not in_val(ex))
    train_dataset = PackedPretrainingDataset(train_stream, tokenizer, seq_len=SEQ_LEN)
    train_loader = DataLoader(
        train_dataset,
        batch_size=MICRO_BATCH,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    next(iter(train_loader))

    # --- VAL DATASET ---
    val_stream = stream.filter(in_val)
    val_dataset = PackedPretrainingDataset(val_stream, tokenizer, seq_len=SEQ_LEN)
    val_loader = DataLoader(
        val_dataset,
        batch_size=MICRO_BATCH,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    model = SmaLLM(
        vocab_size=len(tokenizer),
        d_model=768,
        n_heads=12,
        n_layers=12,
        max_seq_len=SEQ_LEN,
        loss_chunk_size=LOSS_CHUNK_SIZE,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model parameters: {n_params:,}  |  device: {device}")

    config = TrainConfig(
        max_steps=2000,
        warmup_steps=100,
        grad_accum_steps=GRAD_ACCUM,
        max_lr=1.5e-3,  # QK-norm tolerates a higher LR than the GPT-2 6e-4 default
        min_lr=1.5e-4,  # keep the conventional 10:1 peak-to-floor ratio
        compile=(device.type == "cuda"),
    )

    trainer = Trainer(
        model=model,
        train_loader=infinite(train_loader),
        val_loader=infinite(val_loader),
        device=device,
        config=config,
    )
    trainer.fit()


if __name__ == "__main__":
    main()
