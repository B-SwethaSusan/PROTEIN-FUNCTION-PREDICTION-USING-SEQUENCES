"""
Project configuration for Protein Function Prediction from Sequence.

Supports:
  - Gene Ontology (GO) term prediction (MF, BP, CC)
  - Enzyme Commission (EC) number prediction
  - Backbone models: ESM-2, ProtT5
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"
RESULTS_DIR = PROJECT_ROOT / "results"

for _dir in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, LOGS_DIR, RESULTS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)


# ──────────────────────────────────────────────
# Model backbone catalogue
# ──────────────────────────────────────────────
SUPPORTED_BACKBONES = {
    "esm2_t6":   "facebook/esm2_t6_8M_UR50D",       # 8 M params   — fast prototyping
    "esm2_t12":  "facebook/esm2_t12_35M_UR50D",      # 35 M params
    "esm2_t30":  "facebook/esm2_t30_150M_UR50D",     # 150 M params
    "esm2_t33":  "facebook/esm2_t33_650M_UR50D",     # 650 M params — best quality
    "esm2_t36":  "facebook/esm2_t36_3B_UR50D",       # 3 B params
    "esm2_t48":  "facebook/esm2_t48_15B_UR50D",      # 15 B params
    "prot_t5_xl": "Rostlab/prot_t5_xl_uniref50",     # ProtT5-XL
    "prot_t5_base": "Rostlab/prot_t5_base_mt_uniref50",
    "protbert":    "Rostlab/prot_bert",                # ProtBERT
    "protbert_bfd": "Rostlab/prot_bert_bfd",           # ProtBERT-BFD (larger pre-training)
}


# ──────────────────────────────────────────────
# GO ontology namespaces
# ──────────────────────────────────────────────
GO_NAMESPACES = {
    "MF": "molecular_function",
    "BP": "biological_process",
    "CC": "cellular_component",
}


@dataclass
class DataConfig:
    """Configuration for data processing."""
    max_sequence_length: int = 1024
    min_sequence_length: int = 10
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    num_workers: int = 4
    go_namespace: str = "MF"  # MF, BP, CC, or ALL
    min_term_count: int = 50  # minimum annotations per GO term to keep
    use_ec_numbers: bool = False
    swissprot_url: str = "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.dat.gz"
    go_obo_url: str = "https://current.geneontology.org/ontology/go.obo"


@dataclass
class ModelConfig:
    """Configuration for the prediction model."""
    backbone: str = "esm2_t6"           # key into SUPPORTED_BACKBONES
    freeze_backbone: bool = False
    freeze_backbone_layers: int = 0     # freeze first N layers (0 = none)
    classifier_hidden_dim: int = 512
    classifier_dropout: float = 0.3
    num_classifier_layers: int = 2
    use_attention_pooling: bool = True
    num_labels: int = 0                 # set at runtime
    label_type: str = "go"              # "go" or "ec"


@dataclass
class TrainingConfig:
    """Configuration for training."""
    epochs: int = 50
    batch_size: int = 16
    learning_rate: float = 1e-4
    backbone_lr: float = 1e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    scheduler: str = "cosine"           # cosine, linear, step
    early_stopping_patience: int = 7
    label_smoothing: float = 0.0
    focal_loss_gamma: float = 2.0
    use_focal_loss: bool = True
    gradient_accumulation_steps: int = 1
    fp16: bool = True
    seed: int = 42
    save_top_k: int = 3
    log_every_n_steps: int = 50


@dataclass
class SklearnConfig:
    """Configuration for sklearn classifiers (embedding-based pipeline)."""
    # Logistic Regression
    lr_C: float = 1.0
    lr_max_iter: int = 1000
    # Random Forest
    rf_n_estimators: int = 100
    rf_max_depth: Optional[int] = 15
    rf_min_samples_leaf: int = 5
    # MLP
    mlp_hidden_layers: List[int] = field(default_factory=lambda: [512, 256])
    mlp_learning_rate: float = 1e-3
    mlp_max_iter: int = 300
    # Extraction
    extraction_batch_size: int = 16


@dataclass
class InferenceConfig:
    """Configuration for inference."""
    checkpoint_path: Optional[str] = None
    threshold: float = 0.5
    top_k: int = 20
    batch_size: int = 32
    device: str = "cuda"


@dataclass
class Config:
    """Master configuration container."""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    sklearn: SklearnConfig = field(default_factory=SklearnConfig)
    experiment_name: str = "protein_func_pred"
    
    def backbone_id(self) -> str:
        return SUPPORTED_BACKBONES[self.model.backbone]
    
    def save_dir(self) -> Path:
        return MODELS_DIR / self.experiment_name

    def log_dir(self) -> Path:
        return LOGS_DIR / self.experiment_name


def get_default_config() -> Config:
    """Return a Config with sensible defaults for quick experimentation."""
    return Config()
