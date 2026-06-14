"""SmaLLM pre-training dataset.

Educational Notes:
########################################

The original classes `PreTrainingDataset` and `TokenizerCollate`, which I am keeping for
illustration, is roughly how I usually work when fine-tuning an encoder model. Tensors
need to be rectangular, so we pad to the longest sequence in the batch. This wastes
compute as computation is still done over the padded tokens, we just ignore their calculations
(via masking) if the loss. So it's essentially a nothing burger.

**Padding**:

```
doc A: [11, 42,  7, 99, PAD, PAD, PAD, PAD, PAD, PAD, PAD]
doc B: [ 8,  3, 71,  5,  60,  22,  14,  9,  88,  31,   2]
doc C: [ 4, 17, PAD, PAD, PAD, PAD, PAD, PAD, PAD, PAD, PAD]
```

For long sequences (i.e., exactly what LLMs look at), this is not a desired behavior. So a
trick is to pack instead of padding. Packing concatenates *all* the documents into one long
continuous stream of tokens, with an ``EOS`` marker betwene them so the model can see where
one ends.

``stream: 11 42 7 99 EOS 8 3 71 5 60 22 14 9 88 31 2 EOS 4 17 EOS ...``

Then slice that stream into fixed-length chunks of exactly ``seq_len``:

```
seq_len = 6:
block 1: [11, 42,  7, 99, EOS,  8]
block 2: [ 3, 71,  5, 60,  22, 14]
block 3: [ 9, 88, 31,  2, EOS,  4]
...
```

Every block is exactly the right width with zero padding. Every cell is a real token contributing
to loss. So padding makes data fit the rectangle and packing makes a rectangle out of a continuous
stream so there's nothing to pad.

But, block 1 mixes the end of doc A with the start of doc B. And that's okay (and on purpose).
Two things make it work:

1. The ``EOS`` token is the boundary signal. The model learns "when I see EOS, the previous topic is
over, something new starts." I've always wondered how models learn to stop generating text
during prediction time. I knew it was the ``EOS`` token, but this is *how* that process is learned.

2. Causal attention limits cross-contamination. Within a block, attention is causal, so a token can
only look backward. Some attention does bleed across the EOS into the previous document, which is
imperfect. But at pre-training scale it's negligible and accepted as a tradeoff for the throughput.
Claude notes that production setups sometimes add "document masking / blocking-diagonal attention to
forbid attending across EOS.
"""

from __future__ import annotations

import itertools

import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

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


class PackedPretrainingDataset(IterableDataset):
    """Streams text and packs tokens into fixed-length training blocks.

    This is the canonical pre-training pipeline. Rather than padding each batch
    to its longest member (which wastes compute on padding for documents of
    varying length), it concatenates the tokenized documents into one continuous
    stream, separated by the end-of-sequence token, and slices that stream into
    contiguous blocks of ``seq_len + 1`` tokens. Every token contributes to the
    loss, so GPU utilization is effectively 100%.

    Because EOS is inserted between documents (rather than treated as padding to
    be masked), the model learns where documents end. The remainder of the buffer
    that does not fill a final block is dropped.

    Args:
        text_iterable: Any iterable of samples. Each sample is either a string or
            a dict with a ``text_key`` field (e.g. a streamed Hugging Face
            ``IterableDataset``).
        tokenizer (PreTrainedTokenizer): The Hugging Face tokenizer to use.
        seq_len (int): The model context length. Each yielded ``x``/``y`` has
            this length.
        text_key (str): Field to read when samples are dicts. Defaults to "text".
        add_eos (bool): If True, append the tokenizer's EOS id after each
            document. Defaults to True.
    """

    def __init__(
        self,
        text_iterable,
        tokenizer: PreTrainedTokenizer,
        seq_len: int,
        text_key: str = "text",
        add_eos: bool = True,
    ):
        self.text_iterable = text_iterable
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.text_key = text_key
        self.eos_id = tokenizer.eos_token_id if add_eos else None

    def _texts(self):
        """Yields raw text strings, sharded across DataLoader workers.

        When multiple workers are used, each worker takes a disjoint slice of the
        document stream (worker ``i`` of ``n`` reads documents ``i, i+n, ...``) so
        that workers do not produce duplicate samples.
        """
        worker = get_worker_info()
        it = iter(self.text_iterable)
        if worker is not None:
            it = itertools.islice(it, worker.id, None, worker.num_workers)
        for sample in it:
            yield sample[self.text_key] if isinstance(sample, dict) else sample

    def __iter__(self):
        """Yields (x, y) pairs of shape (seq_len,) with shifted targets."""
        block = self.seq_len + 1  # +1 so targets can be shifted by one
        buffer: list[int] = []
        for text in self._texts():
            buffer.extend(self.tokenizer(text, add_special_tokens=False)["input_ids"])
            if self.eos_id is not None:
                buffer.append(self.eos_id)

            while len(buffer) >= block:
                chunk = buffer[:block]
                buffer = buffer[block:]
                x = torch.tensor(chunk[:-1], dtype=torch.long)
                y = torch.tensor(chunk[1:], dtype=torch.long)
                yield x, y
