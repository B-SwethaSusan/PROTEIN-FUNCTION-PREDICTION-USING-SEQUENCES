"""
Utility script providing helper functions used across the project.
"""

import random
import logging
import os
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42):
    """Set random seed for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    logger.info(f"Random seed set to {seed}")


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Get the best available compute device."""
    if prefer_cuda and torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU")
    return device


def count_parameters(model: torch.nn.Module) -> dict:
    """Count total and trainable parameters in a model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
        "trainable_pct": 100 * trainable / total if total > 0 else 0,
    }


def format_number(n: int) -> str:
    """Format large numbers with K/M/B suffixes."""
    if n >= 1e9:
        return f"{n / 1e9:.1f}B"
    elif n >= 1e6:
        return f"{n / 1e6:.1f}M"
    elif n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return str(n)


def estimate_memory_usage(
    model: torch.nn.Module,
    batch_size: int = 16,
    seq_len: int = 1024,
    fp16: bool = True,
) -> dict:
    """Estimate GPU memory usage for training."""
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    
    # Gradients (same size as params)
    grad_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters() if p.requires_grad
    )
    
    # Optimizer states (AdamW: 2 states per param)
    optim_bytes = grad_bytes * 2
    
    # Activations (rough estimate)
    # Per layer: batch_size * seq_len * hidden_dim * bytes_per_element
    if hasattr(model, "backbone_dim"):
        hidden_dim = model.backbone_dim
    else:
        hidden_dim = 320  # default ESM-2 small
    
    bytes_per_elem = 2 if fp16 else 4
    n_layers = 6  # rough estimate
    activation_bytes = batch_size * seq_len * hidden_dim * bytes_per_elem * n_layers
    
    total = param_bytes + grad_bytes + optim_bytes + activation_bytes
    
    return {
        "params_gb": param_bytes / 1e9,
        "gradients_gb": grad_bytes / 1e9,
        "optimizer_gb": optim_bytes / 1e9,
        "activations_gb": activation_bytes / 1e9,
        "total_gb": total / 1e9,
    }
