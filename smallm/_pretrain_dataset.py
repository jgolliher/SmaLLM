"""SmaLLM pre-training dataset."""

from __future__ import annotations

import torch
from torch.utils.data import Dataset, DataLoader

from transformers import PreTrainedTokenizer


class PretrainingDataset(Dataset):
    """Dataset wrapper for Hugging Face pre-training data.

    Args:
        hf_dataset (datasets.Dataset or list): The raw Hugging Face dataset
            containing text samples.
    """

    def __init__(self, hf_dataset):
        # Hold the raw HuggingFace Dataset
        # Warning, thought that this *could* create copies of the
        # dataset if multiple workers are used. One solution is to
        # use Polars Parquet files. Try that later, though.
        self.data = hf_dataset

    def __len__(self):
        """Get the total number of samples in the dataset.

        Returns:
            int: The number of samples.
        """
        return len(self.data)

    def __getitem__(self, idx):
        """Retrieve a single sample's text from the dataset.

        Args:
            idx (int): The index of the sample to retrieve.

        Returns:
            str: The text content of the requested sample.
        """
        return self.data[idx]["text"]


class TokenizerCollate:
    """Callable class to tokenize and collate text batches.

    Args:
        tokenizer (PreTrainedTokenizer): The Hugging Face tokenizer to use.
        max_seq_len (int): The maximum sequence length for the model.
    """

    def __init__(self, tokenizer: PreTrainedTokenizer, max_seq_len: int):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    def __call__(self, batch_test: list[str]):
        """Tokenize and pad a batch of text strings into model inputs and targets.

        Called by the PyTorch DataLoader to collate a batch of strings.
        Truncates to `max_seq_len + 1`, creates inputs (`x`) and shifted
        targets (`y`), and pads sequences to a multiple of 8 for Tensor Core
        efficiency. Replaces pad tokens in targets with -100 so they are
        ignored by the loss function.

        Educational Note on Target Shifting:
        In autoregressive language modeling, the model predicts the next token. 
        To train efficiently, we provide the entire sequence (`x`) and the same 
        sequence shifted by one token (`y`). 
        For example, if the tokenized sequence is `[The, cat, sat]`:
            - x (Input):  `[The, cat]`
            - y (Target): `[cat, sat]`
        This perfect alignment means when the model processes `x[0]` ("The"), 
        the target `y[0]` is correctly "cat", and so on.

        Args:
            batch_test (list[str]): A list of text strings representing the batch.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - x (torch.Tensor): The input token IDs of shape (batch_size, seq_len).
                - y (torch.Tensor): The target token IDs of shape (batch_size, seq_len),
                  shifted by one position, with pad tokens masked as -100.
        """
        import torch.nn.functional as F

        tokenized = self.tokenizer(
            batch_test,
            padding="longest",
            truncation=True,
            max_length=self.max_seq_len + 1,  # +1 so we can shift targets
            return_tensors="pt",
        )

        input_ids = tokenized["input_ids"]

        # Create inputs and shifted targets
        x = input_ids[:, :-1]
        y = input_ids[:, 1:].clone()

        # Pad to multiple of 8 for tensor core efficiency
        seq_len = x.size(1)
        pad_len = (8 - (seq_len % 8)) % 8
        if pad_len > 0:
            pad_token_id = self.tokenizer.pad_token_id
            x = F.pad(x, (0, pad_len), value=pad_token_id)
            y = F.pad(y, (0, pad_len), value=pad_token_id)

        # We don't want to calculate loss on <PAD> tokens,
        # PyTorch CrossEntropy ignores targets marked as -100.
        pad_token_id = self.tokenizer.pad_token_id
        y[y == pad_token_id] = -100

        return x, y
