"""
PyTorch Dataset and DataLoader factories for protein function prediction.

Supports both ESM-2 and ProtT5 tokenisation schemes.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, T5Tokenizer

from config.settings import SUPPORTED_BACKBONES, Config

logger = logging.getLogger(__name__)


class ProteinFunctionDataset(Dataset):
    """
    Dataset that tokenises amino-acid sequences on-the-fly using
    the appropriate HuggingFace tokeniser for the chosen backbone.
    """

    def __init__(
        self,
        records: List[Dict],
        tokenizer,
        max_length: int = 1024,
        is_t5: bool = False,
    ):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.is_t5 = is_t5

    def __len__(self):
        return len(self.records)

    def _prepare_sequence(self, seq: str) -> str:
        """ProtT5 expects space-separated amino acids; ESM does not."""
        if self.is_t5:
            return " ".join(list(seq))
        return seq

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        seq = self._prepare_sequence(rec["sequence"])

        encoding = self.tokenizer(
            seq,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        item = {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(rec["labels"], dtype=torch.float32),
        }

        return item


def get_tokenizer(config: Config):
    """Load the correct tokenizer for the chosen backbone."""
    model_id = SUPPORTED_BACKBONES[config.model.backbone]
    is_t5 = "t5" in config.model.backbone.lower()

    if is_t5:
        tokenizer = T5Tokenizer.from_pretrained(model_id, do_lower_case=False)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id)

    return tokenizer, is_t5


def build_dataloaders(
    train_data: List[Dict],
    val_data: List[Dict],
    test_data: Optional[List[Dict]],
    config: Config,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """Build DataLoaders for train / val / test splits."""

    tokenizer, is_t5 = get_tokenizer(config)

    train_ds = ProteinFunctionDataset(
        train_data, tokenizer, config.data.max_sequence_length, is_t5
    )
    val_ds = ProteinFunctionDataset(
        val_data, tokenizer, config.data.max_sequence_length, is_t5
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.training.batch_size * 2,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=True,
    )

    test_loader = None
    if test_data:
        test_ds = ProteinFunctionDataset(
            test_data, tokenizer, config.data.max_sequence_length, is_t5
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=config.training.batch_size * 2,
            shuffle=False,
            num_workers=config.data.num_workers,
            pin_memory=True,
        )

    logger.info(
        f"DataLoaders built — train: {len(train_ds)}, val: {len(val_ds)}, "
        f"test: {len(test_data) if test_data else 0}"
    )
    return train_loader, val_loader, test_loader
