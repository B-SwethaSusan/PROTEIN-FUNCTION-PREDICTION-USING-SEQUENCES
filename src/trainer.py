"""
Training pipeline for Protein Function Prediction.

Features:
  - Mixed precision training (fp16/bf16)
  - Gradient accumulation
  - Differential learning rates (backbone vs. head)
  - Cosine / linear / step LR scheduling with warmup
  - Early stopping
  - Checkpointing (save top-K by F_max)
  - TensorBoard + optional W&B logging
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    SequentialLR,
    StepLR,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from config.settings import Config
from src.metrics import compute_all_metrics, compute_fmax, format_metrics
from src.model import ProteinFunctionPredictor

logger = logging.getLogger(__name__)


class Trainer:
    """Full training loop with evaluation, checkpointing, and logging."""

    def __init__(
        self,
        model: ProteinFunctionPredictor,
        config: Config,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: Optional[DataLoader] = None,
    ):
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

        # Device
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)
        logger.info(f"Training on device: {self.device}")

        # Optimizer with differential LR
        self.optimizer = self._build_optimizer()

        # Scheduler
        self.scheduler = self._build_scheduler()

        # Mixed precision
        self.scaler = GradScaler(enabled=config.training.fp16 and self.device.type == "cuda")
        self.use_amp = config.training.fp16 and self.device.type == "cuda"

        # Checkpointing
        self.save_dir = config.save_dir()
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Tracking
        self.best_fmax = 0.0
        self.best_epoch = 0
        self.patience_counter = 0
        self.history: List[Dict] = []
        self.top_k_checkpoints: List[Tuple[float, Path]] = []

        # TensorBoard
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=str(config.log_dir()))
            logger.info(f"TensorBoard logging to {config.log_dir()}")
        except ImportError:
            self.writer = None
            logger.warning("TensorBoard not available")

    def _build_optimizer(self) -> AdamW:
        """Build AdamW with differential learning rates."""
        backbone_params = []
        head_params = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "backbone" in name:
                backbone_params.append(param)
            else:
                head_params.append(param)

        param_groups = [
            {
                "params": backbone_params,
                "lr": self.config.training.backbone_lr,
                "weight_decay": self.config.training.weight_decay,
            },
            {
                "params": head_params,
                "lr": self.config.training.learning_rate,
                "weight_decay": self.config.training.weight_decay,
            },
        ]

        optimizer = AdamW(param_groups)
        logger.info(
            f"Optimizer: AdamW — backbone LR={self.config.training.backbone_lr}, "
            f"head LR={self.config.training.learning_rate}"
        )
        return optimizer

    def _build_scheduler(self):
        """Build LR scheduler with warmup."""
        total_steps = len(self.train_loader) * self.config.training.epochs
        warmup_steps = int(total_steps * self.config.training.warmup_ratio)

        warmup = LinearLR(
            self.optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=warmup_steps,
        )

        if self.config.training.scheduler == "cosine":
            main = CosineAnnealingLR(self.optimizer, T_max=total_steps - warmup_steps)
        elif self.config.training.scheduler == "step":
            main = StepLR(self.optimizer, step_size=total_steps // 3, gamma=0.1)
        else:  # linear
            main = LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=0.01,
                total_iters=total_steps - warmup_steps,
            )

        scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup, main],
            milestones=[warmup_steps],
        )
        logger.info(
            f"Scheduler: warmup({warmup_steps}) + {self.config.training.scheduler}"
        )
        return scheduler

    # ─────────────────────────────────
    #  Training loop
    # ─────────────────────────────────
    def train(self) -> Dict:
        """Run the full training loop. Returns final test metrics."""
        logger.info("=" * 60)
        logger.info("Starting training")
        logger.info(f"  Epochs:           {self.config.training.epochs}")
        logger.info(f"  Batch size:       {self.config.training.batch_size}")
        logger.info(f"  Grad accum steps: {self.config.training.gradient_accumulation_steps}")
        logger.info(f"  FP16:             {self.use_amp}")
        logger.info(f"  Total params:     {self.model.get_total_params():,}")
        logger.info(f"  Trainable params: {self.model.get_trainable_params():,}")
        logger.info("=" * 60)

        for epoch in range(1, self.config.training.epochs + 1):
            t0 = time.time()

            # Train one epoch
            train_loss = self._train_epoch(epoch)

            # Validate
            val_metrics = self._validate(epoch)

            elapsed = time.time() - t0

            # Log
            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_fmax": val_metrics["fmax"],
                "val_micro_auroc": val_metrics.get("micro_auroc", 0),
                "val_micro_f1": val_metrics.get("micro_f1", 0),
                "elapsed_sec": elapsed,
            }
            self.history.append(record)

            logger.info(
                f"Epoch {epoch}/{self.config.training.epochs}  "
                f"loss={train_loss:.4f}  "
                f"F_max={val_metrics['fmax']:.4f}  "
                f"AUROC={val_metrics.get('micro_auroc', 0):.4f}  "
                f"({elapsed:.1f}s)"
            )

            if self.writer:
                self.writer.add_scalar("train/loss", train_loss, epoch)
                for k, v in val_metrics.items():
                    self.writer.add_scalar(f"val/{k}", v, epoch)

            # Checkpointing
            self._save_checkpoint(epoch, val_metrics["fmax"])

            # Early stopping
            if val_metrics["fmax"] > self.best_fmax:
                self.best_fmax = val_metrics["fmax"]
                self.best_epoch = epoch
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            if self.patience_counter >= self.config.training.early_stopping_patience:
                logger.info(
                    f"Early stopping at epoch {epoch} "
                    f"(best F_max={self.best_fmax:.4f} at epoch {self.best_epoch})"
                )
                break

        # Save training history
        history_path = self.save_dir / "training_history.json"
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)

        # Final test evaluation
        test_metrics = {}
        if self.test_loader:
            logger.info("=" * 60)
            logger.info("Running final test evaluation with best checkpoint")
            self._load_best_checkpoint()
            test_metrics = self._validate(epoch=0, loader=self.test_loader, split="test")
            logger.info("Test metrics:")
            logger.info(format_metrics(test_metrics))

            # Save test metrics
            with open(self.save_dir / "test_metrics.json", "w") as f:
                json.dump(test_metrics, f, indent=2)

        if self.writer:
            self.writer.close()

        return test_metrics

    def _train_epoch(self, epoch: int) -> float:
        """Train for one epoch. Returns average loss."""
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        pbar = tqdm(
            self.train_loader,
            desc=f"Train epoch {epoch}",
            leave=False,
        )

        self.optimizer.zero_grad()

        for step, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)

            with autocast(enabled=self.use_amp):
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs["loss"] / self.config.training.gradient_accumulation_steps

            self.scaler.scale(loss).backward()

            if (step + 1) % self.config.training.gradient_accumulation_steps == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.max_grad_norm,
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                self.scheduler.step()

            total_loss += loss.item() * self.config.training.gradient_accumulation_steps
            n_batches += 1
            pbar.set_postfix(loss=f"{total_loss / n_batches:.4f}")

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def _validate(
        self,
        epoch: int,
        loader: Optional[DataLoader] = None,
        split: str = "val",
    ) -> Dict[str, float]:
        """Validate and compute metrics."""
        self.model.eval()
        if loader is None:
            loader = self.val_loader

        all_preds = []
        all_labels = []

        for batch in tqdm(loader, desc=f"Eval ({split})", leave=False):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"]

            with autocast(enabled=self.use_amp):
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)

            logits = outputs["logits"].float().cpu()
            preds = torch.sigmoid(logits).numpy()
            all_preds.append(preds)
            all_labels.append(labels.numpy())

        y_pred = np.concatenate(all_preds, axis=0)
        y_true = np.concatenate(all_labels, axis=0)

        metrics = compute_all_metrics(y_true, y_pred)
        return metrics

    # ─────────────────────────────────
    #  Checkpointing
    # ─────────────────────────────────
    def _save_checkpoint(self, epoch: int, fmax: float):
        """Save checkpoint; keep only top-K by F_max."""
        ckpt_path = self.save_dir / f"checkpoint_epoch{epoch}_fmax{fmax:.4f}.pt"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "fmax": fmax,
                "config": self.config,
            },
            ckpt_path,
        )

        self.top_k_checkpoints.append((fmax, ckpt_path))
        self.top_k_checkpoints.sort(key=lambda x: x[0], reverse=True)

        # Remove old checkpoints beyond top-K
        while len(self.top_k_checkpoints) > self.config.training.save_top_k:
            _, old_path = self.top_k_checkpoints.pop()
            if old_path.exists():
                old_path.unlink()

    def _load_best_checkpoint(self):
        """Load the best checkpoint (highest F_max)."""
        if not self.top_k_checkpoints:
            logger.warning("No checkpoints found")
            return
        best_fmax, best_path = self.top_k_checkpoints[0]
        logger.info(f"Loading best checkpoint: {best_path} (F_max={best_fmax:.4f})")
        ckpt = torch.load(best_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
