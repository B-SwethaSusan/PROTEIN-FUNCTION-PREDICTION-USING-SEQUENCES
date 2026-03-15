"""
Model architectures for Protein Function Prediction.

Architecture overview
─────────────────────
  Protein Sequence
        │
        ▼
  ┌──────────────┐
  │  Backbone     │  ESM-2  or  ProtT5 (encoder)
  │  (frozen /    │
  │   fine-tuned) │
  └──────┬───────┘
         │  per-residue embeddings  (B, L, D)
         ▼
  ┌──────────────┐
  │  Pooling      │  Attention pooling  /  Mean pooling
  └──────┬───────┘
         │  (B, D)
         ▼
  ┌──────────────┐
  │  Classifier   │  MLP with dropout → multi-label sigmoid
  │  Head         │
  └──────┬───────┘
         │  (B, num_labels)
         ▼
    Predicted GO / EC probabilities
"""

import logging
import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, T5EncoderModel

from config.settings import SUPPORTED_BACKBONES, Config

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
#  Pooling layers
# ═══════════════════════════════════════════════
class AttentionPooling(nn.Module):
    """Learnable attention-weighted mean pooling over residue embeddings."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1, bias=False),
        )

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: (B, L, D)
            attention_mask: (B, L) — 1 for real tokens, 0 for padding
        Returns:
            pooled: (B, D)
        """
        attn_weights = self.attention(hidden_states).squeeze(-1)        # (B, L)
        attn_weights = attn_weights.masked_fill(attention_mask == 0, -1e9)
        attn_weights = F.softmax(attn_weights, dim=-1).unsqueeze(-1)    # (B, L, 1)
        pooled = (hidden_states * attn_weights).sum(dim=1)              # (B, D)
        return pooled


class MeanPooling(nn.Module):
    """Mean pooling that respects the attention mask."""

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).float()                       # (B, L, 1)
        pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return pooled


# ═══════════════════════════════════════════════
#  Classifier head
# ═══════════════════════════════════════════════
class ClassifierHead(nn.Module):
    """Multi-layer MLP classifier for multi-label prediction."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_labels: int,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        layers = []
        in_dim = input_dim
        for i in range(num_layers - 1):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, num_labels))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


# ═══════════════════════════════════════════════
#  Full model
# ═══════════════════════════════════════════════
class ProteinFunctionPredictor(nn.Module):
    """
    End-to-end protein function prediction model.

    Backbone (ESM-2 / ProtT5)  →  Pooling  →  Classifier Head
    """

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        model_id = SUPPORTED_BACKBONES[config.model.backbone]
        self.is_t5 = "t5" in config.model.backbone.lower()

        # --- Load backbone ---
        logger.info(f"Loading backbone: {model_id}")
        if self.is_t5:
            self.backbone = T5EncoderModel.from_pretrained(model_id)
        else:
            self.backbone = AutoModel.from_pretrained(model_id)

        # Determine hidden size from backbone config
        if hasattr(self.backbone.config, "hidden_size"):
            backbone_dim = self.backbone.config.hidden_size
        elif hasattr(self.backbone.config, "d_model"):
            backbone_dim = self.backbone.config.d_model
        else:
            raise ValueError("Cannot determine backbone hidden size")

        self.backbone_dim = backbone_dim
        logger.info(f"Backbone hidden dim: {backbone_dim}")

        # --- Freeze backbone ---
        if config.model.freeze_backbone:
            self._freeze_backbone()
        elif config.model.freeze_backbone_layers > 0:
            self._freeze_backbone_layers(config.model.freeze_backbone_layers)

        # --- Pooling ---
        if config.model.use_attention_pooling:
            self.pooling = AttentionPooling(backbone_dim)
        else:
            self.pooling = MeanPooling()

        # --- Classifier ---
        self.classifier = ClassifierHead(
            input_dim=backbone_dim,
            hidden_dim=config.model.classifier_hidden_dim,
            num_labels=config.model.num_labels,
            num_layers=config.model.num_classifier_layers,
            dropout=config.model.classifier_dropout,
        )

    def _freeze_backbone(self):
        """Freeze all backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        logger.info("Backbone fully frozen")

    def _freeze_backbone_layers(self, n_layers: int):
        """Freeze the embeddings and first n_layers transformer layers."""
        # Freeze embeddings
        if hasattr(self.backbone, "embeddings"):
            for param in self.backbone.embeddings.parameters():
                param.requires_grad = False

        # Freeze encoder layers
        encoder = None
        if hasattr(self.backbone, "encoder") and hasattr(self.backbone.encoder, "layer"):
            encoder = self.backbone.encoder.layer
        elif hasattr(self.backbone, "layers"):
            encoder = self.backbone.layers

        if encoder is not None:
            for i, layer in enumerate(encoder):
                if i < n_layers:
                    for param in layer.parameters():
                        param.requires_grad = False
            logger.info(f"Froze first {n_layers} backbone layers")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Returns dict with:
          - logits: (B, num_labels)
          - loss: scalar (if labels provided)
          - embeddings: (B, D) pooled representations
        """
        # --- Backbone ---
        if self.is_t5:
            backbone_out = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            hidden_states = backbone_out.last_hidden_state
        else:
            backbone_out = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False,
            )
            hidden_states = backbone_out.last_hidden_state  # (B, L, D)

        # --- Pooling ---
        pooled = self.pooling(hidden_states, attention_mask)  # (B, D)

        # --- Classifier ---
        logits = self.classifier(pooled)  # (B, num_labels)

        output = {"logits": logits, "embeddings": pooled}

        if labels is not None:
            output["loss"] = self._compute_loss(logits, labels)

        return output

    def _compute_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute BCE or Focal loss."""
        if self.config.training.use_focal_loss:
            return self._focal_loss(logits, labels)
        else:
            loss = F.binary_cross_entropy_with_logits(
                logits, labels,
                label_smoothing=self.config.training.label_smoothing
                if hasattr(F, "binary_cross_entropy_with_logits") else 0.0,
            )
            return loss

    def _focal_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Focal loss for imbalanced multi-label classification."""
        gamma = self.config.training.focal_loss_gamma
        bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * labels + (1 - probs) * (1 - labels)
        focal_weight = (1 - p_t) ** gamma
        loss = (focal_weight * bce).mean()
        return loss

    def get_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ═══════════════════════════════════════════════
#  Model factory
# ═══════════════════════════════════════════════
def build_model(config: Config) -> ProteinFunctionPredictor:
    """Build a ProteinFunctionPredictor from configuration."""
    model = ProteinFunctionPredictor(config)
    total = model.get_total_params()
    trainable = model.get_trainable_params()
    logger.info(
        f"Model built — Total: {total:,} params, Trainable: {trainable:,} params "
        f"({100*trainable/total:.1f}%)"
    )
    return model
