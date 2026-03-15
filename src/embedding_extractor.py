"""
Stage 1: Extract fixed-size embeddings from pre-trained protein language models.

Supported backbones:
  - ESM-2 (facebook/esm2_t6_8M .. esm2_t33_650M)
  - ProtBERT (Rostlab/prot_bert, Rostlab/prot_bert_bfd)

Sequences are tokenised, passed through the frozen backbone, and the
per-residue hidden states are mean-pooled into a single vector per protein.
The resulting embeddings are saved to disk as .npz files for fast loading
by the sklearn classifier stage.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, T5EncoderModel, T5Tokenizer

from config.settings import SUPPORTED_BACKBONES, Config, PROCESSED_DATA_DIR

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────
# Dataset for batch tokenisation
# ────────────────────────────────────────────────
class _SeqDataset(Dataset):
    """Thin dataset that returns (index, tokenised_sequence)."""

    def __init__(self, records: List[Dict], tokenizer, max_length: int, is_t5: bool):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.is_t5 = is_t5

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        seq = self.records[idx]["sequence"]
        if self.is_t5:
            seq = " ".join(list(seq))
        enc = self.tokenizer(
            seq,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        labels = self.records[idx]["labels"]
        if isinstance(labels, list):
            labels = np.array(labels, dtype=np.float32)
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(labels, dtype=torch.float32),
        }


# ────────────────────────────────────────────────
# Core extractor
# ────────────────────────────────────────────────
class EmbeddingExtractor:
    """
    Extract protein embeddings from a frozen pre-trained backbone.

    Usage::

        extractor = EmbeddingExtractor(config)
        X_train, y_train = extractor.extract(train_records)
        extractor.save(X_train, y_train, "train", experiment_name)
    """

    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        backbone_key = config.model.backbone
        model_id = SUPPORTED_BACKBONES[backbone_key]
        self.is_t5 = "t5" in backbone_key.lower()

        logger.info(f"Loading backbone: {model_id} (device={self.device})")

        # Load tokenizer
        if self.is_t5:
            self.tokenizer = T5Tokenizer.from_pretrained(model_id, do_lower_case=False)
            self.model = T5EncoderModel.from_pretrained(model_id)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.model = AutoModel.from_pretrained(model_id)

        self.model.to(self.device)
        self.model.eval()

        # Freeze everything
        for param in self.model.parameters():
            param.requires_grad = False

        # Determine hidden dim
        if hasattr(self.model.config, "hidden_size"):
            self.hidden_dim = self.model.config.hidden_size
        elif hasattr(self.model.config, "d_model"):
            self.hidden_dim = self.model.config.d_model
        else:
            raise ValueError("Cannot determine backbone hidden size")

        logger.info(f"Backbone hidden dim: {self.hidden_dim}")

    @torch.no_grad()
    def extract(
        self,
        records: List[Dict],
        batch_size: int = 16,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract mean-pooled embeddings for all records.

        Args:
            records: list of dicts with 'sequence' and 'labels' keys
            batch_size: inference batch size

        Returns:
            X: (N, D) float32 embeddings
            y: (N, C) float32 multi-hot label matrix
        """
        ds = _SeqDataset(
            records, self.tokenizer,
            self.config.data.max_sequence_length, self.is_t5,
        )
        loader = DataLoader(
            ds, batch_size=batch_size, shuffle=False,
            num_workers=0, pin_memory=(self.device.type == "cuda"),
        )

        n_samples = len(records)
        n_labels = records[0]["labels"].shape[0] if isinstance(records[0]["labels"], np.ndarray) else len(records[0]["labels"])
        X = np.empty((n_samples, self.hidden_dim), dtype=np.float32)
        y = np.empty((n_samples, n_labels), dtype=np.float32)
        offset = 0

        for batch in tqdm(loader, desc="Extracting embeddings"):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)

            if self.is_t5:
                out = self.model(input_ids=input_ids, attention_mask=attention_mask)
            else:
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=False,
                )
            hidden = out.last_hidden_state  # (B, L, D)

            # Mean pooling (respecting attention mask)
            mask = attention_mask.unsqueeze(-1).float()  # (B, L, 1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)  # (B, D)

            bs = pooled.shape[0]
            X[offset:offset + bs] = pooled.cpu().numpy()
            y[offset:offset + bs] = batch["labels"].numpy()
            offset += bs

        logger.info(f"Extracted embeddings: X={X.shape}, y={y.shape}")
        return X, y

    @staticmethod
    def save(
        X: np.ndarray,
        y: np.ndarray,
        split_name: str,
        experiment_name: str,
        backbone_key: str,
    ) -> Path:
        """Save embeddings + labels to a compressed .npz file."""
        out_dir = PROCESSED_DATA_DIR / experiment_name / "embeddings" / backbone_key
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{split_name}.npz"
        np.savez_compressed(path, X=X, y=y)
        logger.info(f"Saved {split_name} embeddings to {path}  ({X.shape[0]} samples, dim={X.shape[1]})")
        return path

    @staticmethod
    def load(
        split_name: str,
        experiment_name: str,
        backbone_key: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Load embeddings + labels from a .npz file."""
        path = PROCESSED_DATA_DIR / experiment_name / "embeddings" / backbone_key / f"{split_name}.npz"
        data = np.load(path)
        X, y = data["X"], data["y"]
        logger.info(f"Loaded {split_name} embeddings from {path}  ({X.shape[0]} samples, dim={X.shape[1]})")
        return X, y
