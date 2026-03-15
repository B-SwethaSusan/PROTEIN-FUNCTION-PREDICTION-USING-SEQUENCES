"""
Inference pipeline for Protein Function Prediction.

Provides:
  - Single sequence prediction
  - Batch prediction from FASTA files
  - Embedding extraction
  - User-friendly output formatting
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from tqdm import tqdm

from config.settings import SUPPORTED_BACKBONES, Config
from src.data_processing import LabelEncoder
from src.model import ProteinFunctionPredictor
from src.validation import (
    validate_sequence,
    validate_fasta_file,
    validate_checkpoint_path,
    validate_label_encoder_path,
    SequenceValidationError,
)

logger = logging.getLogger(__name__)


class Predictor:
    """
    High-level inference API for protein function prediction.

    Usage:
        predictor = Predictor.from_checkpoint("models/best.pt")
        results = predictor.predict("MKTLLVAVT...")
        results = predictor.predict_fasta("input.fasta")
    """

    def __init__(
        self,
        model: ProteinFunctionPredictor,
        tokenizer,
        label_encoder: LabelEncoder,
        config: Config,
        device: torch.device,
        is_t5: bool = False,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.label_encoder = label_encoder
        self.config = config
        self.device = device
        self.is_t5 = is_t5
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        label_encoder_path: str,
        device: str = "cuda",
    ) -> "Predictor":
        """Load a trained model from checkpoint."""
        device = torch.device(device if torch.cuda.is_available() else "cpu")
        validate_checkpoint_path(checkpoint_path)
        validate_label_encoder_path(label_encoder_path)
        logger.info(f"Loading checkpoint: {checkpoint_path}")

        ckpt = torch.load(checkpoint_path, map_location=device)
        config = ckpt["config"]

        # Load label encoder
        encoder = LabelEncoder().load(Path(label_encoder_path))
        config.model.num_labels = encoder.num_labels

        # Build model
        model = ProteinFunctionPredictor(config)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        model.eval()

        # Load tokenizer
        from src.dataset import get_tokenizer
        tokenizer, is_t5 = get_tokenizer(config)

        return cls(model, tokenizer, encoder, config, device, is_t5)

    def _prepare_sequence(self, seq: str) -> str:
        """Validate and prepare sequence for tokenizer."""
        cleaned, warnings = validate_sequence(seq)
        for w in warnings:
            logger.warning(w)
        # Replace non-standard AAs with X for the tokenizer
        valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
        cleaned = "".join(c if c in valid_aa else "X" for c in cleaned)
        if self.is_t5:
            return " ".join(list(cleaned))
        return cleaned

    @torch.no_grad()
    def predict(
        self,
        sequence: str,
        threshold: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> Dict:
        """
        Predict function for a single protein sequence.

        Args:
            sequence: amino acid sequence string
            threshold: probability threshold (default from config)
            top_k: return top-K predictions

        Returns:
            Dict with predictions, probabilities, and embeddings
        """
        if threshold is None:
            threshold = self.config.inference.threshold
        if top_k is None:
            top_k = self.config.inference.top_k

        seq = self._prepare_sequence(sequence)
        encoding = self.tokenizer(
            seq,
            max_length=self.config.data.max_sequence_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs["logits"].float().cpu().numpy()[0]
        probs = 1 / (1 + np.exp(-logits))  # sigmoid
        embedding = outputs["embeddings"].float().cpu().numpy()[0]

        # Threshold predictions
        threshold_predictions = self.label_encoder.decode(probs, threshold)

        # Top-K predictions
        topk_predictions = self.label_encoder.decode_topk(probs, top_k)

        return {
            "sequence_length": len(sequence),
            "threshold": threshold,
            "predictions": threshold_predictions,
            "top_k": topk_predictions,
            "probabilities": probs,
            "embedding": embedding,
            "num_predicted": len(threshold_predictions),
        }

    @torch.no_grad()
    def predict_batch(
        self,
        sequences: List[str],
        threshold: Optional[float] = None,
        top_k: Optional[int] = None,
        batch_size: Optional[int] = None,
    ) -> List[Dict]:
        """Predict for a batch of sequences."""
        if threshold is None:
            threshold = self.config.inference.threshold
        if top_k is None:
            top_k = self.config.inference.top_k
        if batch_size is None:
            batch_size = self.config.inference.batch_size

        results = []
        for i in tqdm(range(0, len(sequences), batch_size), desc="Predicting"):
            batch_seqs = sequences[i: i + batch_size]
            prepared = [self._prepare_sequence(s) for s in batch_seqs]

            encodings = self.tokenizer(
                prepared,
                max_length=self.config.data.max_sequence_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

            input_ids = encodings["input_ids"].to(self.device)
            attention_mask = encodings["attention_mask"].to(self.device)

            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs["logits"].float().cpu().numpy()
            probs = 1 / (1 + np.exp(-logits))

            for j in range(len(batch_seqs)):
                threshold_preds = self.label_encoder.decode(probs[j], threshold)
                topk_preds = self.label_encoder.decode_topk(probs[j], top_k)
                results.append({
                    "sequence_length": len(batch_seqs[j]),
                    "threshold": threshold,
                    "predictions": threshold_preds,
                    "top_k": topk_preds,
                    "num_predicted": len(threshold_preds),
                })

        return results

    def predict_fasta(
        self,
        fasta_path: str,
        output_path: Optional[str] = None,
        threshold: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> List[Dict]:
        """
        Predict functions for all sequences in a FASTA file.

        Args:
            fasta_path: path to input FASTA file
            output_path: if provided, save results as JSON
            threshold: probability threshold
            top_k: number of top predictions

        Returns:
            List of prediction dicts with sequence IDs
        """
        from Bio import SeqIO

        validate_fasta_file(fasta_path)
        records = list(SeqIO.parse(fasta_path, "fasta"))
        if len(records) == 0:
            raise SequenceValidationError(
                f"No sequences found in FASTA file: {fasta_path}. "
                f"Check the file format."
            )
        logger.info(f"Loaded {len(records)} sequences from {fasta_path}")

        sequences = [str(r.seq) for r in records]
        ids = [r.id for r in records]

        results = self.predict_batch(sequences, threshold, top_k)

        # Attach IDs
        for r, seq_id in zip(results, ids):
            r["protein_id"] = seq_id

        if output_path:
            # Remove numpy arrays for JSON serialization
            serialisable = []
            for r in results:
                s = {k: v for k, v in r.items() if k not in ("probabilities", "embedding")}
                serialisable.append(s)
            with open(output_path, "w") as f:
                json.dump(serialisable, f, indent=2)
            logger.info(f"Results saved to {output_path}")

        return results

    @torch.no_grad()
    def extract_embeddings(
        self,
        sequences: List[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """
        Extract protein embeddings (pooled representations).

        Useful for downstream tasks like clustering, visualization, etc.

        Returns:
            np.ndarray of shape (N, D)
        """
        all_embeddings = []

        for i in tqdm(range(0, len(sequences), batch_size), desc="Extracting embeddings"):
            batch = sequences[i: i + batch_size]
            prepared = [self._prepare_sequence(s) for s in batch]

            encodings = self.tokenizer(
                prepared,
                max_length=self.config.data.max_sequence_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

            input_ids = encodings["input_ids"].to(self.device)
            attention_mask = encodings["attention_mask"].to(self.device)

            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            embeddings = outputs["embeddings"].float().cpu().numpy()
            all_embeddings.append(embeddings)

        return np.concatenate(all_embeddings, axis=0)


def format_prediction(result: Dict, go_ontology=None) -> str:
    """Format a prediction result for human-readable display."""
    lines = []
    lines.append(f"Sequence length: {result['sequence_length']} aa")
    lines.append(f"Predictions (threshold={result['threshold']}):")
    lines.append(f"  Found {result['num_predicted']} function terms\n")
    lines.append("Top predictions:")
    lines.append("-" * 60)

    for label, prob in result["top_k"]:
        name = ""
        if go_ontology and hasattr(go_ontology, "id_to_name"):
            name = go_ontology.id_to_name.get(label, "")
        if name:
            lines.append(f"  {label}  {prob:.4f}  {name}")
        else:
            lines.append(f"  {label}  {prob:.4f}")

    return "\n".join(lines)
