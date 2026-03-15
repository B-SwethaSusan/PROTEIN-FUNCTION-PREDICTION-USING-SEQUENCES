"""
FastAPI server for Protein Function Prediction.

Supports two inference backends:
  1. Deep learning: fine-tuned ESM-2 checkpoint (Predictor)
  2. Sklearn: frozen backbone embeddings + sklearn classifier (SklearnPredictor)

The backend is auto-detected from available artifacts, or set via
the INFERENCE_BACKEND env var ("deep" | "sklearn").
"""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import (
    GOPrediction,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)

logger = logging.getLogger(__name__)

# ── Paths (relative to project root) ────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

LABEL_ENCODER_PATH = os.environ.get(
    "LABEL_ENCODER_PATH",
    str(PROJECT_ROOT / "data" / "processed" / "production" / "label_encoder.pkl"),
)
GO_OBO_PATH = os.environ.get(
    "GO_OBO_PATH",
    str(PROJECT_ROOT / "data" / "raw" / "go.obo"),
)
STATIC_DIR = Path(__file__).resolve().parent / "static"

# Backend selection: "deep", "sklearn", or "auto" (default)
INFERENCE_BACKEND = os.environ.get("INFERENCE_BACKEND", "auto")

# Deep-learning backend paths
CHECKPOINT_PATH = os.environ.get("CHECKPOINT_PATH", "")

# Sklearn backend paths
SKLEARN_EXPERIMENT = os.environ.get("SKLEARN_EXPERIMENT", "production")
SKLEARN_CLASSIFIER = os.environ.get("SKLEARN_CLASSIFIER", "logistic_regression")
SKLEARN_BACKBONE = os.environ.get("SKLEARN_BACKBONE", "esm2_t6")


def _detect_backend() -> str:
    """Auto-detect which inference backend to use based on available files."""
    # Check sklearn artifacts first (lighter, preferred for deployment)
    sklearn_dir = PROJECT_ROOT / "models" / SKLEARN_EXPERIMENT / "sklearn"
    clf_path = sklearn_dir / f"{SKLEARN_CLASSIFIER}.pkl"
    scaler_path = sklearn_dir / "scaler.pkl"
    enc_path = Path(LABEL_ENCODER_PATH)

    if clf_path.exists() and scaler_path.exists() and enc_path.exists():
        logger.info(f"Auto-detected sklearn backend: {clf_path}")
        return "sklearn"

    # Check deep-learning checkpoint
    if CHECKPOINT_PATH and Path(CHECKPOINT_PATH).exists():
        return "deep"

    # Fallback: look for production or demo checkpoints
    for candidate in [
        PROJECT_ROOT / "models" / "production" / "best_checkpoint.pt",
        PROJECT_ROOT / "models" / "demo" / "checkpoint_epoch1_fmax0.4564.pt",
    ]:
        if candidate.exists():
            return "deep"

    return "sklearn"  # Will fail at load time with a clear error


def _find_deep_checkpoint() -> str:
    """Find the best deep-learning checkpoint."""
    if CHECKPOINT_PATH and Path(CHECKPOINT_PATH).exists():
        return CHECKPOINT_PATH
    for candidate in [
        PROJECT_ROOT / "models" / "production" / "best_checkpoint.pt",
        PROJECT_ROOT / "models" / "demo" / "checkpoint_epoch1_fmax0.4564.pt",
    ]:
        if candidate.exists():
            return str(candidate)
    return CHECKPOINT_PATH or ""


# ── Application lifespan ────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model & ontology once at startup."""
    from src.data_processing import GOOntology, LabelEncoder

    backend = INFERENCE_BACKEND if INFERENCE_BACKEND != "auto" else _detect_backend()
    logger.info(f"Inference backend: {backend}")
    app.state.backend = backend

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load label encoder
    enc_path = Path(LABEL_ENCODER_PATH)
    if not enc_path.exists():
        # Try default location
        enc_path = PROJECT_ROOT / "data" / "processed" / "default" / "label_encoder.pkl"

    encoder = LabelEncoder().load(enc_path)

    if backend == "sklearn":
        from config.settings import get_default_config
        from src.sklearn_inference import SklearnPredictor

        config = get_default_config()
        config.experiment_name = SKLEARN_EXPERIMENT
        config.model.backbone = SKLEARN_BACKBONE

        # Fix encoder if empty (demo mode)
        if encoder.num_labels == 0:
            sklearn_dir = PROJECT_ROOT / "models" / SKLEARN_EXPERIMENT / "sklearn"
            import pickle
            with open(sklearn_dir / "scaler.pkl", "rb") as f:
                scaler = pickle.load(f)
            n_features = scaler.n_features_in_
            logger.warning(f"Label encoder empty; check your label_encoder.pkl")

        predictor = SklearnPredictor(
            config,
            classifier_name=SKLEARN_CLASSIFIER,
            label_encoder=encoder,
        )
        app.state.predictor = predictor
        app.state.num_labels = encoder.num_labels
        app.state.backbone = SKLEARN_BACKBONE
        logger.info(
            f"Sklearn predictor loaded: {SKLEARN_CLASSIFIER} "
            f"(backbone={SKLEARN_BACKBONE}, labels={encoder.num_labels})"
        )

    else:  # deep
        from src.inference import Predictor

        ckpt_path = _find_deep_checkpoint()
        logger.info(f"Loading deep checkpoint: {ckpt_path}")

        # Inspect checkpoint for num_labels
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        ckpt_num_labels = ckpt["config"].model.num_labels

        if encoder.num_labels == 0 and ckpt_num_labels > 0:
            logger.warning(
                f"Label encoder empty; reconstructing {ckpt_num_labels} "
                "placeholder labels from checkpoint."
            )
            labels = [f"GO:{7000000 + i}" for i in range(ckpt_num_labels)]
            encoder.label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
            encoder.idx_to_label = {i: lbl for i, lbl in enumerate(labels)}
            encoder.num_labels = ckpt_num_labels
            encoder.save(enc_path)

        predictor = Predictor.from_checkpoint(
            checkpoint_path=ckpt_path,
            label_encoder_path=str(enc_path),
            device=device,
        )
        app.state.predictor = predictor
        app.state.num_labels = encoder.num_labels
        app.state.backbone = predictor.config.model.backbone
        logger.info("Deep predictor loaded successfully.")

    # Load GO ontology for human-readable names
    go_ontology = None
    obo = Path(GO_OBO_PATH)
    if obo.exists():
        try:
            go_ontology = GOOntology(obo)
            logger.info(f"GO ontology loaded: {len(go_ontology.id_to_name):,} terms")
        except Exception as exc:
            logger.warning(f"Could not load GO ontology: {exc}")
    app.state.go_ontology = go_ontology

    yield
    logger.info("Shutting down.")


# ── FastAPI app ─────────────────────────────────────────────────
app = FastAPI(
    title="Protein Function Predictor",
    description="Predict Gene Ontology (GO) function terms from amino acid sequences "
    "using a fine-tuned ESM-2 protein language model.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── API routes ──────────────────────────────────────────────────
@app.post("/api/predict", response_model=PredictionResponse)
async def predict(req: PredictionRequest):
    """Run protein function prediction on a single amino acid sequence."""
    predictor = app.state.predictor
    go_ontology = app.state.go_ontology

    try:
        result = predictor.predict(
            sequence=req.sequence,
            threshold=req.threshold,
            top_k=req.top_k,
        )
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}")

    # Filter out uninformative root/shallow GO terms
    filtered_predictions = result["predictions"]
    if go_ontology:
        filtered_predictions = [
            gid for gid in result["predictions"]
            if go_ontology.is_informative(gid, min_depth=3)
        ]

    # Build enriched top-K list (skip shallow terms)
    top_k_enriched = []
    for go_id, prob in result["top_k"]:
        if go_ontology and not go_ontology.is_informative(go_id, min_depth=3):
            continue
        name = ""
        namespace = ""
        if go_ontology:
            name = go_ontology.id_to_name.get(go_id, "")
            ns_raw = go_ontology.id_to_namespace.get(go_id, "")
            namespace = {
                "molecular_function": "MF",
                "biological_process": "BP",
                "cellular_component": "CC",
            }.get(ns_raw, ns_raw)
        top_k_enriched.append(
            GOPrediction(
                go_id=go_id,
                name=name,
                probability=round(float(prob), 6),
                namespace=namespace,
            )
        )

    return PredictionResponse(
        sequence_length=result["sequence_length"],
        threshold=result["threshold"],
        num_predicted=len(filtered_predictions),
        predictions=filtered_predictions,
        top_k=top_k_enriched,
    )


@app.get("/api/health", response_model=HealthResponse)
async def health():
    """Health-check endpoint."""
    predictor = getattr(app.state, "predictor", None)
    if predictor is None:
        return HealthResponse(status="loading", model_loaded=False)
    return HealthResponse(
        status="healthy",
        model_loaded=True,
        num_labels=getattr(app.state, "num_labels", 0),
        backbone=getattr(app.state, "backbone", ""),
    )


# ── Static frontend ────────────────────────────────────────────
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    """Serve the frontend single-page application."""
    return FileResponse(str(STATIC_DIR / "index.html"))
