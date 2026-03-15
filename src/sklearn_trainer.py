"""
Stage 2: Train lightweight sklearn classifiers on pre-extracted embeddings.

Classifiers:
  - Logistic Regression  (OneVsRestClassifier)
  - Random Forest         (multi-output native)
  - MLP                   (MLPClassifier, multi-label via OneVsRest)

Each classifier is evaluated with the same CAFA metrics (F_max, S_min, AUROC,
AUPRC) used in the deep-learning pipeline so results are directly comparable.
"""

import json
import logging
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from config.settings import MODELS_DIR, Config
from src.metrics import compute_all_metrics, format_metrics

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────
# Classifier factory
# ────────────────────────────────────────────────
def _build_classifier(name: str, config: Config) -> Any:
    """Return a scikit-learn estimator wrapped for multi-label output."""
    clf_cfg = config.sklearn

    if name == "logistic_regression":
        base = LogisticRegression(
            C=clf_cfg.lr_C,
            max_iter=clf_cfg.lr_max_iter,
            solver="lbfgs",
            n_jobs=-1,
        )
        return OneVsRestClassifier(base, n_jobs=-1)

    elif name == "random_forest":
        # Cap max_depth to prevent memory explosion with large datasets
        max_depth = clf_cfg.rf_max_depth if clf_cfg.rf_max_depth is not None else 15
        base = RandomForestClassifier(
            n_estimators=clf_cfg.rf_n_estimators,
            max_depth=max_depth,
            min_samples_leaf=clf_cfg.rf_min_samples_leaf,
            n_jobs=-1,
            random_state=config.training.seed,
        )
        # n_jobs=1 on wrapper to avoid data duplication across processes
        return MultiOutputClassifier(base, n_jobs=1)

    elif name == "mlp":
        base = MLPClassifier(
            hidden_layer_sizes=tuple(clf_cfg.mlp_hidden_layers),
            activation="relu",
            solver="adam",
            learning_rate_init=clf_cfg.mlp_learning_rate,
            max_iter=clf_cfg.mlp_max_iter,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=config.training.seed,
            verbose=False,
        )
        return OneVsRestClassifier(base, n_jobs=-1)

    else:
        raise ValueError(f"Unknown classifier: {name}. Choose from: logistic_regression, random_forest, mlp")


# ────────────────────────────────────────────────
# Trainer
# ────────────────────────────────────────────────
class SklearnTrainer:
    """
    Train and evaluate sklearn classifiers on pre-extracted embeddings.

    Usage::

        trainer = SklearnTrainer(config)
        results = trainer.train_and_evaluate(
            X_train, y_train, X_val, y_val, X_test, y_test,
            classifiers=["logistic_regression", "random_forest", "mlp"],
        )
    """

    def __init__(self, config: Config):
        self.config = config
        self.scaler = StandardScaler()
        self.save_dir = MODELS_DIR / config.experiment_name / "sklearn"
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def train_and_evaluate(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None,
        classifiers: Optional[List[str]] = None,
    ) -> Dict[str, Dict]:
        """
        Train each classifier sequentially, evaluate on val (and test if given).

        Returns:
            {classifier_name: {"val_metrics": {...}, "test_metrics": {...}, "train_time_s": float}}
        """
        if classifiers is None:
            classifiers = ["logistic_regression", "random_forest", "mlp"]

        # Fit scaler on training data
        logger.info(f"Fitting StandardScaler on {X_train.shape[0]} samples …")
        self.scaler.fit(X_train)
        # In-place transform to save memory
        X_train_s = X_train
        X_train_s -= self.scaler.mean_
        X_train_s /= np.clip(self.scaler.scale_, 1e-10, None)
        X_val_s = X_val.copy()
        X_val_s -= self.scaler.mean_
        X_val_s /= np.clip(self.scaler.scale_, 1e-10, None)
        if X_test is not None:
            X_test_s = X_test.copy()
            X_test_s -= self.scaler.mean_
            X_test_s /= np.clip(self.scaler.scale_, 1e-10, None)
        else:
            X_test_s = None

        # Save scaler
        scaler_path = self.save_dir / "scaler.pkl"
        with open(scaler_path, "wb") as f:
            pickle.dump(self.scaler, f)
        logger.info(f"Scaler saved to {scaler_path}")

        all_results: Dict[str, Dict] = {}

        for clf_name in classifiers:
            logger.info("=" * 60)
            logger.info(f"Training: {clf_name}")
            logger.info("=" * 60)

            clf = _build_classifier(clf_name, self.config)

            t0 = time.time()
            clf.fit(X_train_s, y_train)
            train_time = time.time() - t0
            logger.info(f"  Training completed in {train_time:.1f}s")

            # Predict probabilities on val set
            y_val_pred = self._predict_proba(clf, X_val_s, y_val.shape[1])
            val_metrics = compute_all_metrics(y_val, y_val_pred)
            logger.info(f"  Validation metrics:\n{format_metrics(val_metrics)}")

            result: Dict[str, Any] = {
                "val_metrics": val_metrics,
                "train_time_s": round(train_time, 2),
            }

            # Test set
            if X_test_s is not None and y_test is not None:
                y_test_pred = self._predict_proba(clf, X_test_s, y_test.shape[1])
                test_metrics = compute_all_metrics(y_test, y_test_pred)
                logger.info(f"  Test metrics:\n{format_metrics(test_metrics)}")
                result["test_metrics"] = test_metrics

            # Save trained model
            model_path = self.save_dir / f"{clf_name}.pkl"
            with open(model_path, "wb") as f:
                pickle.dump(clf, f)
            logger.info(f"  Model saved to {model_path}")

            all_results[clf_name] = result

        # Save comparison summary
        self._save_summary(all_results)
        return all_results

    @staticmethod
    def _predict_proba(
        clf: Any,
        X: np.ndarray,
        n_labels: int,
    ) -> np.ndarray:
        """
        Get probability predictions. Handles both predict_proba and
        decision_function, falling back to hard predictions if neither exists.
        """
        if hasattr(clf, "predict_proba"):
            proba = clf.predict_proba(X)
            # OneVsRestClassifier returns (N, C) directly
            if isinstance(proba, np.ndarray) and proba.ndim == 2:
                return proba
            # MultiOutputClassifier returns a list of (N, 2) arrays
            if isinstance(proba, list):
                out = np.zeros((X.shape[0], n_labels), dtype=np.float32)
                for j, p in enumerate(proba):
                    if p.ndim == 2 and p.shape[1] == 2:
                        out[:, j] = p[:, 1]
                    else:
                        out[:, j] = p.ravel()
                return out
            return proba
        elif hasattr(clf, "decision_function"):
            scores = clf.decision_function(X)
            # Sigmoid to convert decision scores to [0, 1]
            return 1.0 / (1.0 + np.exp(-np.clip(scores, -500, 500)))
        else:
            return clf.predict(X).astype(np.float32)

    def _save_summary(self, results: Dict[str, Dict]):
        """Save a JSON comparison of all classifiers."""
        summary_path = self.save_dir / "comparison.json"
        # Make JSON-serialisable
        serialisable = {}
        for name, res in results.items():
            serialisable[name] = {
                "train_time_s": res["train_time_s"],
                "val_fmax": res["val_metrics"]["fmax"],
                "val_micro_auroc": res["val_metrics"].get("micro_auroc", 0.0),
            }
            if "test_metrics" in res:
                serialisable[name]["test_fmax"] = res["test_metrics"]["fmax"]
                serialisable[name]["test_micro_auroc"] = res["test_metrics"].get("micro_auroc", 0.0)

        with open(summary_path, "w") as f:
            json.dump(serialisable, f, indent=2)
        logger.info(f"Comparison summary saved to {summary_path}")

        # Print comparison table
        logger.info("\n" + "=" * 70)
        logger.info("CLASSIFIER COMPARISON")
        logger.info("=" * 70)
        header = f"  {'Classifier':<25s} {'Val F_max':>10s} {'Val AUROC':>10s} {'Time (s)':>10s}"
        logger.info(header)
        logger.info("  " + "-" * 55)
        for name, s in serialisable.items():
            logger.info(
                f"  {name:<25s} {s['val_fmax']:>10.4f} {s['val_micro_auroc']:>10.4f} {s['train_time_s']:>10.1f}"
            )
        if any("test_fmax" in s for s in serialisable.values()):
            logger.info("")
            header2 = f"  {'Classifier':<25s} {'Test F_max':>10s} {'Test AUROC':>10s}"
            logger.info(header2)
            logger.info("  " + "-" * 45)
            for name, s in serialisable.items():
                if "test_fmax" in s:
                    logger.info(
                        f"  {name:<25s} {s['test_fmax']:>10.4f} {s['test_micro_auroc']:>10.4f}"
                    )
        logger.info("=" * 70)


def load_sklearn_model(
    experiment_name: str,
    classifier_name: str,
) -> Tuple[Any, StandardScaler]:
    """Load a trained sklearn classifier and its scaler."""
    model_dir = MODELS_DIR / experiment_name / "sklearn"
    with open(model_dir / f"{classifier_name}.pkl", "rb") as f:
        clf = pickle.load(f)
    with open(model_dir / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    logger.info(f"Loaded {classifier_name} from {model_dir}")
    return clf, scaler
