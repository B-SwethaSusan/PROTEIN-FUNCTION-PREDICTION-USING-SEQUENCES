# Protein Function Prediction from Sequence

> Predict Gene Ontology (GO) terms and Enzyme Commission (EC) numbers from amino acid sequences using state-of-the-art protein language models (ESM-2, ProtT5).

---

## Architecture

```
Protein Sequence (amino acids)
         │
         ▼
┌─────────────────────┐
│   Protein Language   │   ESM-2 (8M → 15B params)
│   Model Backbone     │   or ProtT5-XL
│   (frozen/fine-tuned)│
└──────────┬──────────┘
           │  Per-residue embeddings (B, L, D)
           ▼
┌─────────────────────┐
│  Attention Pooling   │   Learnable weighted aggregation
│  / Mean Pooling      │
└──────────┬──────────┘
           │  Protein-level embedding (B, D)
           ▼
┌─────────────────────┐
│  MLP Classifier      │   LayerNorm + GELU + Dropout
│  Head                │   Multi-label sigmoid output
└──────────┬──────────┘
           │  (B, num_labels)
           ▼
    GO / EC Predictions
```

## Features

- **Multiple backbone models**: ESM-2 (8M to 15B parameters), ProtT5-XL/Base
- **GO term prediction**: Molecular Function (MF), Biological Process (BP), Cellular Component (CC)
- **EC number prediction**: Enzyme Commission classification
- **Attention pooling**: Learnable per-residue importance weighting
- **Focal loss**: Handles severe class imbalance in GO annotations
- **CAFA metrics**: F_max, S_min — official CAFA evaluation metrics
- **Differential LR**: Separate backbone and head learning rates
- **Mixed precision**: FP16 training for faster iteration
- **Checkpointing**: Save top-K models by validation F_max
- **Early stopping**: Patience-based with configurable window

## Project Structure

```
Protein Function Prediction from Sequence/
├── config/
│   ├── __init__.py
│   └── settings.py           # All configuration dataclasses
├── src/
│   ├── __init__.py
│   ├── data_processing.py    # Swiss-Prot parsing, GO ontology, label encoding
│   ├── dataset.py            # PyTorch Dataset and DataLoader factories
│   ├── model.py              # ESM-2/ProtT5 backbone + classifier architecture
│   ├── trainer.py            # Training loop with eval, checkpointing, logging
│   ├── inference.py          # Single/batch/FASTA prediction pipeline
│   ├── metrics.py            # F_max, S_min, AUROC, AUPRC, F1 scores
│   └── visualization.py     # Training curves, t-SNE, label distributions
├── notebooks/
│   └── demo.ipynb            # Interactive Jupyter notebook demo
├── main.py                   # CLI entry point
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## Quick Start

### 1. Installation

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 2. Quick Demo (no data download required)

Run with synthetic data to verify everything works:

```bash
python main.py demo --backbone esm2_t6 --epochs 3 --n-samples 200
```

This will:
- Generate 200 synthetic protein sequences
- Load the ESM-2 (8M) model
- Train for 3 epochs
- Run a sample prediction

### 3. Full Pipeline with Real Data

#### Step 1: Download & Prepare Data

```bash
# Download Swiss-Prot + GO ontology, parse, filter, split
python main.py prepare \
    --experiment-name go_mf_v1 \
    --namespace MF \
    --min-count 50 \
    --max-seq-len 1024
```

#### Step 2: Train

```bash
# Fine-tune ESM-2 (35M) with attention pooling and focal loss
python main.py train \
    --experiment-name go_mf_v1 \
    --backbone esm2_t12 \
    --epochs 50 \
    --batch-size 16 \
    --lr 1e-4 \
    --backbone-lr 1e-5 \
    --focal-loss \
    --fp16 \
    --patience 7
```

#### Step 3: Evaluate

```bash
python main.py evaluate \
    --checkpoint models/go_mf_v1/checkpoint_best.pt
```

#### Step 4: Predict

```bash
# Single sequence
python main.py predict \
    --checkpoint models/go_mf_v1/checkpoint_best.pt \
    --label-encoder data/processed/go_mf_v1/label_encoder.pkl \
    --sequence "MKTLLVAVTGFAALASASAAANPWGQNSSYSSNWGQANNYWY..." \
    --top-k 10

# FASTA file
python main.py predict \
    --checkpoint models/go_mf_v1/checkpoint_best.pt \
    --label-encoder data/processed/go_mf_v1/label_encoder.pkl \
    --fasta input_proteins.fasta \
    --output predictions.json \
    --threshold 0.5
```

## Supported Backbone Models

| Model Key | Model Name | Params | Best For |
|-----------|-----------|--------|----------|
| `esm2_t6` | ESM-2 8M | 8M | Quick prototyping |
| `esm2_t12` | ESM-2 35M | 35M | Good balance |
| `esm2_t30` | ESM-2 150M | 150M | Better accuracy |
| `esm2_t33` | ESM-2 650M | 650M | Best ESM-2 quality |
| `esm2_t36` | ESM-2 3B | 3B | Maximum quality |
| `esm2_t48` | ESM-2 15B | 15B | SOTA (needs multi-GPU) |
| `prot_t5_xl` | ProtT5-XL | ~3B | Strong alternative |
| `prot_t5_base` | ProtT5-Base | ~580M | Smaller T5 option |

## Key Metrics

The model is evaluated using **CAFA competition metrics**:

- **F_max**: Maximum protein-centric F1 across all thresholds (primary metric)
- **S_min**: Minimum semantic distance (considers GO term specificity)
- **Micro/Macro AUROC**: Area under the ROC curve
- **Micro/Macro AUPRC**: Area under the precision-recall curve

## Configuration

All settings are in `config/settings.py` with sensible defaults. Key options:

```python
# Model
config.model.backbone = "esm2_t12"        # Which PLM backbone
config.model.freeze_backbone = False       # Freeze backbone weights
config.model.freeze_backbone_layers = 6    # Freeze first N layers
config.model.classifier_hidden_dim = 512   # MLP hidden dim
config.model.use_attention_pooling = True  # Attention vs mean pooling

# Training
config.training.learning_rate = 1e-4       # Head learning rate
config.training.backbone_lr = 1e-5         # Backbone learning rate
config.training.use_focal_loss = True      # Focal loss for imbalance
config.training.focal_loss_gamma = 2.0     # Focal loss focusing parameter
config.training.batch_size = 16
config.training.epochs = 50
config.training.early_stopping_patience = 7

# Data
config.data.go_namespace = "MF"            # MF, BP, CC, or ALL
config.data.min_term_count = 50            # Min annotations per GO term
config.data.max_sequence_length = 1024     # Max AA length
```

## Training Tips

1. **Start small**: Use `esm2_t6` (8M) for debugging, then scale up
2. **Freeze backbone first**: Train only the head for a few epochs with frozen backbone, then unfreeze
3. **Use gradient accumulation**: For larger models when GPU memory is limited
4. **Monitor F_max**: This is the standard CAFA metric — look for plateu/decline
5. **EC numbers are easier**: EC classification typically achieves higher accuracy than GO
6. **MF > BP**: Molecular Function is generally easier to predict than Biological Process
7. **Use focal loss**: GO term distribution is extremely long-tailed

## Hardware Requirements

| Backbone | GPU VRAM (train, bs=16) | GPU VRAM (inference) |
|----------|------------------------|---------------------|
| ESM-2 8M | ~4 GB | ~2 GB |
| ESM-2 35M | ~8 GB | ~4 GB |
| ESM-2 150M | ~16 GB | ~8 GB |
| ESM-2 650M | ~40 GB | ~16 GB |
| ProtT5-XL | ~32 GB | ~12 GB |

## References

- [ESM-2: Language models of protein sequences at the scale of evolution](https://doi.org/10.1126/science.ade2574)
- [ProtTrans: Toward Understanding the Language of Life Through Self-Supervised Learning](https://doi.org/10.1109/TPAMI.2021.3095381)
- [CAFA Challenge](https://www.kaggle.com/competitions/cafa-5-protein-function-prediction)
- [Gene Ontology Consortium](http://geneontology.org/)
- [UniProt](https://www.uniprot.org/)

## License

This project is for research and educational purposes.
