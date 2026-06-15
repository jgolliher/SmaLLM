"""SmaLLM datasets.

PyTorch and JAX can share the PyTorch Dataset. I likely will
never build a TensorFlow implementation (unless I get super bored)
but if I did, then I'd have to build dataset for that since
TensorFlow's API is... quite horrible!
"""

from ._pretrain_dataset import (
    PretrainingDataset,
    TokenizerCollate,
    PackedPretrainingDataset,
)
