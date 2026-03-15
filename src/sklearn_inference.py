"""
Inference for the sklearn-based embedding pipeline.

Usage::

    predictor = SklearnPredictor(config, classifier_name="logistic_regression")
    result = predictor.predict("MKTLLVAVT...")
    results = predictor.predict_batch(["MKTLL...", "GGVKR..."])
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, T5EncoderModel, T5Tokenizer

from config.settings import Config, SUPPORTED_BACKBONES
from src.data_processing import LabelEncoder
from src.sklearn_trainer import load_sklearn_model

logger = logging.getLogger(__name__)


class SklearnPredictor:
    """
    End-to-end inference: sequence → backbone embedding → sklearn prediction.
    """

    def __init__(
        self,
        config: Config,
        classifier_name: str = "logistic_regression",
        label_encoder: Optional[LabelEncoder] = None,
    ):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classifier_name = classifier_name

        # Load backbone for embedding extraction
        backbone_key = config.model.backbone
        model_id = SUPPORTED_BACKBONES[backbone_key]
        self.is_t5 = "t5" in backbone_key.lower()

        logger.info(f"Loading backbone: {model_id}")
        if self.is_t5:
            self.tokenizer = T5Tokenizer.from_pretrained(model_id, do_lower_case=False)
            self.backbone = T5EncoderModel.from_pretrained(model_id)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.backbone = AutoModel.from_pretrained(model_id)

        self.backbone.to(self.device)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Load sklearn model + scaler
        self.clf, self.scaler = load_sklearn_model(config.experiment_name, classifier_name)

        # Label encoder
        self.label_encoder = label_encoder

    def _prepare_sequence(self, seq: str) -> str:
        from src.validation import validate_sequence
        cleaned, warnings = validate_sequence(seq)
        for w in warnings:
            logger.warning(w)
        valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
        cleaned = "".join(c if c in valid_aa else "X" for c in cleaned)
        if self.is_t5:
            return " ".join(list(cleaned))
        return cleaned

    @torch.no_grad()
    def _embed(self, sequences: List[str]) -> np.ndarray:
        """Extract mean-pooled embeddings for a list of raw sequences."""
        prepared = [self._prepare_sequence(s) for s in sequences]
        enc = self.tokenizer(
            prepared,
            max_length=self.config.data.max_sequence_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)

        if self.is_t5:
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        else:
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=False)
        hidden = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return pooled.cpu().numpy()

    def predict(
        self,
        sequence: str,
        threshold: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> Dict:
        """Predict function for a single protein sequence."""
        if threshold is None:
            threshold = self.config.inference.threshold
        if top_k is None:
            top_k = self.config.inference.top_k

        X = self._embed([sequence])
        X_s = self.scaler.transform(X)

        # Get probabilities
        from src.sklearn_trainer import SklearnTrainer
        n_labels = self.label_encoder.num_labels if self.label_encoder else X_s.shape[1]
        probs = SklearnTrainer._predict_proba(self.clf, X_s, n_labels)[0]

        result = {
            "sequence_length": len(sequence),
            "classifier": self.classifier_name,
            "threshold": threshold,
            "num_predicted": int((probs >= threshold).sum()),
        }

        if self.label_encoder:
            result["predictions"] = self.label_encoder.decode(probs, threshold)
            result["top_k"] = self.label_encoder.decode_topk(probs, top_k)
        else:
            indices = np.where(probs >= threshold)[0]
            result["predictions"] = [f"label_{i}" for i in indices]
            top_indices = np.argsort(probs)[::-1][:top_k]
            result["top_k"] = [(f"label_{i}", float(probs[i])) for i in top_indices]

        result["probabilities"] = probs
        return result

    def predict_batch(
        self,
        sequences: List[str],
        threshold: Optional[float] = None,
        top_k: Optional[int] = None,
        batch_size: int = 32,
    ) -> List[Dict]:
        """Predict functions for a batch of sequences."""
        if threshold is None:
            threshold = self.config.inference.threshold
        if top_k is None:
            top_k = self.config.inference.top_k

        results = []
        for i in range(0, len(sequences), batch_size):
            batch_seqs = sequences[i:i + batch_size]
            X = self._embed(batch_seqs)
            X_s = self.scaler.transform(X)

            from src.sklearn_trainer import SklearnTrainer
            n_labels = self.label_encoder.num_labels if self.label_encoder else X_s.shape[1]
            probs_batch = SklearnTrainer._predict_proba(self.clf, X_s, n_labels)

            for j, seq in enumerate(batch_seqs):
                probs = probs_batch[j]
                result = {
                    "sequence_length": len(seq),
                    "classifier": self.classifier_name,
                    "threshold": threshold,
                    "num_predicted": int((probs >= threshold).sum()),
                }
                if self.label_encoder:
                    result["predictions"] = self.label_encoder.decode(probs, threshold)
                    result["top_k"] = self.label_encoder.decode_topk(probs, top_k)
                results.append(result)

        return results
