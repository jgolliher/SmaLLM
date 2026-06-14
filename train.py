"""End-to-end pre-training example for SmaLLM.

Streams FineWeb-edu, packs it into fixed-length blocks, and trains a small
decoder-only model on a single GPU. Tuned as a starting point for an RTX 3090
(24 GB); adjust ``MICRO_BATCH`` / ``GRAD_ACCUM`` / model size to taste.

    python train.py
"""

import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer

from smallm.pytorch import SmaLLM, TrainConfig, Trainer
from smallm.data import PackedPretrainingDataset

# --- Config ---------------------------------------------------------------
SEQ_LEN = 1024
MICRO_BATCH = 8  # per-step micro-batch; lower if you hit OOM
GRAD_ACCUM = 8  # effective batch = MICRO_BATCH * GRAD_ACCUM
NUM_WORKERS = 4


def infinite(dataloader):
    """Yields batches forever, restarting the stream when it is exhausted."""
    while True:
        for batch in dataloader:
            yield batch


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")

    stream = load_dataset("HuggingFaceFW/fineweb-edu", split="train", streaming=True)
    dataset = PackedPretrainingDataset(stream, tokenizer, seq_len=SEQ_LEN)
    dataloader = DataLoader(
        dataset,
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
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model parameters: {n_params:,}  |  device: {device}")

    config = TrainConfig(
        max_steps=2000,
        warmup_steps=100,
        grad_accum_steps=GRAD_ACCUM,
        compile=(device.type == "cuda"),
    )
    # val_loader=None disables validation for now; pass an infinite val loader
    # (e.g. from a held-out stream.take()/skip() split) to enable it.
    trainer = Trainer(
        model=model,
        train_loader=infinite(dataloader),
        val_loader=None,
        device=device,
        config=config,
    )
    trainer.fit()


if __name__ == "__main__":
    main()
