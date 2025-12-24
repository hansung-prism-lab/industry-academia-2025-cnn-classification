"""
CNN Classification - Core Module
Audio classification using CNN for neurological condition detection.
"""

from .model import SimpleCNN, train, evaluate
from .data import (
    extract_mel_spectrogram,
    build_mel_dataset,
    split_dataset,
    ImageDataset
)
from .utils import log_return

__all__ = [
    "SimpleCNN",
    "train",
    "evaluate",
    "extract_mel_spectrogram",
    "build_mel_dataset",
    "split_dataset",
    "ImageDataset",
    "log_return",
]
