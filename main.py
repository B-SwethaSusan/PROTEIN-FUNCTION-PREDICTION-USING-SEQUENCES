"""
Main entry point for the Protein Function Prediction pipeline.

Commands:
  python main.py prepare        — Download & process Swiss-Prot + GO data
  python main.py train           — Train the deep model (end-to-end)
  python main.py evaluate        — Evaluate on test set
  python main.py predict         — Predict from FASTA file
  python main.py demo            — Run quick demo with synthetic data

  Embedding-based pipeline (NEW):
  python main.py extract         — Extract embeddings from a frozen backbone
  python main.py train-sklearn   — Train sklearn classifiers on embeddings
  python main.py demo-sklearn    — Full demo: synthetic data → embeddings → sklearn
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

# ── Setup paths ──
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.settings import Config, get_default_config, SUPPORTED_BACKBONES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ProtFuncPred")


def cmd_prepare(args):
    """Download and prepare data."""
    from src.data_processing import (
        download_go_obo,
        download_swissprot,
        GOOntology,
        parse_swissprot,
        process_and_split,
        save_processed_data,
    )

    config = get_default_config()
    config.experiment_name = args.experiment_name
    config.data.go_namespace = args.namespace
    config.data.min_term_count = args.min_count
    config.data.max_sequence_length = args.max_seq_len
    config.data.use_ec_numbers = args.ec_numbers

    logger.info("=" * 60)
    logger.info("STEP 1: Downloading data")
    logger.info("=" * 60)

    swissprot_path = download_swissprot(config)
    obo_path = download_go_obo(config)

    logger.info("=" * 60)
    logger.info("STEP 2: Loading GO ontology")
    logger.info("=" * 60)

    go_ontology = GOOntology(obo_path)

    logger.info("=" * 60)
    logger.info("STEP 3: Parsing Swiss-Prot")
    logger.info("=" * 60)

    records = parse_swissprot(swissprot_path, config)

    logger.info("=" * 60)
    logger.info("STEP 4: Processing and splitting")
    logger.info("=" * 60)

    train, val, test, encoder = process_and_split(records, config, go_ontology)

    logger.info("=" * 60)
    logger.info("STEP 5: Saving processed data")
    logger.info("=" * 60)

    save_processed_data(train, val, test, encoder, config)

    logger.info("Data preparation complete!")
    logger.info(f"  Train: {len(train):,} proteins")
    logger.info(f"  Val:   {len(val):,} proteins")
    logger.info(f"  Test:  {len(test):,} proteins")
    logger.info(f"  Labels: {encoder.num_labels}")


def cmd_train(args):
    """Train the model."""
    from src.data_processing import load_processed_data
    from src.dataset import build_dataloaders
    from src.model import build_model
    from src.trainer import Trainer

    # Validate processed data exists
    from config.settings import PROCESSED_DATA_DIR
    data_dir = PROCESSED_DATA_DIR / args.experiment_name
    if not data_dir.exists():
        logger.error(
            f"Processed data not found at {data_dir}. "
            f"Run 'python main.py prepare --experiment-name {args.experiment_name}' first."
        )
        sys.exit(1)

    config = get_default_config()
    config.experiment_name = args.experiment_name
    config.model.backbone = args.backbone
    config.model.freeze_backbone = args.freeze_backbone
    config.model.freeze_backbone_layers = args.freeze_layers
    config.model.classifier_hidden_dim = args.hidden_dim
    config.model.classifier_dropout = args.dropout
    config.model.use_attention_pooling = not args.mean_pooling
    config.training.epochs = args.epochs
    config.training.batch_size = args.batch_size
    config.training.learning_rate = args.lr
    config.training.backbone_lr = args.backbone_lr
    config.training.fp16 = args.fp16
    config.training.use_focal_loss = args.focal_loss
    config.training.early_stopping_patience = args.patience
    config.training.gradient_accumulation_steps = args.grad_accum

    # Load data
    logger.info("Loading processed data...")
    train, val, test, encoder = load_processed_data(args.experiment_name)
    config.model.num_labels = encoder.num_labels

    # Optionally limit data size (useful for CPU training)
    if args.max_samples and args.max_samples > 0:
        train = train[:args.max_samples]
        val = val[:max(len(val), args.max_samples // 8)]
        test = test[:max(len(test), args.max_samples // 8)]
        logger.info(f"Limiting data to {len(train)} train / {len(val)} val / {len(test)} test")

    # Build dataloaders
    logger.info("Building dataloaders...")
    train_loader, val_loader, test_loader = build_dataloaders(
        train, val, test, config
    )

    # Build model
    logger.info("Building model...")
    model = build_model(config)

    # Train
    trainer = Trainer(model, config, train_loader, val_loader, test_loader)
    test_metrics = trainer.train()

    logger.info("Training complete!")
    if test_metrics:
        logger.info(f"Test F_max: {test_metrics.get('fmax', 0):.4f}")


def cmd_evaluate(args):
    """Evaluate a trained model on the test set."""
    from src.data_processing import load_processed_data
    from src.dataset import build_dataloaders
    from src.metrics import compute_all_metrics, format_metrics
    from src.model import ProteinFunctionPredictor
    from src.validation import validate_checkpoint_path, SequenceValidationError

    try:
        validate_checkpoint_path(args.checkpoint)
    except SequenceValidationError as e:
        logger.error(str(e))
        sys.exit(1)

    # Load checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    config = ckpt["config"]

    # Load data
    _, _, test, encoder = load_processed_data(config.experiment_name)
    config.model.num_labels = encoder.num_labels

    # Build model
    model = ProteinFunctionPredictor(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    # Build test loader
    _, _, test_loader = build_dataloaders([], [], test, config)

    # Evaluate
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.sigmoid(outputs["logits"]).cpu().numpy()
            all_preds.append(probs)
            all_labels.append(batch["labels"].numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)

    metrics = compute_all_metrics(y_true, y_pred)
    logger.info("Test Metrics:")
    logger.info(format_metrics(metrics))

    # Save
    out_path = Path(args.checkpoint).parent / "evaluation_metrics.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved to {out_path}")


def cmd_predict(args):
    """Predict functions from a FASTA file."""
    from src.inference import Predictor, format_prediction
    from src.validation import (
        validate_sequence,
        validate_fasta_file,
        validate_checkpoint_path,
        validate_label_encoder_path,
        SequenceValidationError,
    )

    if not args.sequence and not args.fasta:
        logger.error("Provide either --sequence or --fasta. Run with -h for help.")
        sys.exit(1)

    # Validate files before loading model (fail fast)
    try:
        validate_checkpoint_path(args.checkpoint)
        validate_label_encoder_path(args.label_encoder)
    except SequenceValidationError as e:
        logger.error(str(e))
        sys.exit(1)

    # Validate sequence early before loading model
    if args.sequence:
        try:
            validate_sequence(args.sequence)
        except SequenceValidationError as e:
            logger.error(f"Invalid input sequence: {e}")
            sys.exit(1)

    # Validate FASTA file early
    if args.fasta:
        try:
            validate_fasta_file(args.fasta)
        except SequenceValidationError as e:
            logger.error(f"Invalid FASTA file: {e}")
            sys.exit(1)

    predictor = Predictor.from_checkpoint(
        args.checkpoint,
        args.label_encoder,
        device=args.device,
    )

    if args.sequence:
        try:
            result = predictor.predict(args.sequence, threshold=args.threshold, top_k=args.top_k)
            print(format_prediction(result))
        except SequenceValidationError as e:
            logger.error(f"Invalid input sequence: {e}")
            sys.exit(1)
    elif args.fasta:
        try:
            results = predictor.predict_fasta(
                args.fasta,
                output_path=args.output,
                threshold=args.threshold,
                top_k=args.top_k,
            )
            for r in results:
                print(f"\n{'='*60}")
                print(f"Protein: {r.get('protein_id', 'N/A')}")
                print(format_prediction(r))
        except SequenceValidationError as e:
            logger.error(f"Invalid input: {e}")
            sys.exit(1)


def cmd_demo(args):
    """Run a quick demo with synthetic data."""
    from src.data_processing import generate_demo_data
    from src.dataset import build_dataloaders
    from src.model import build_model
    from src.trainer import Trainer

    logger.info("=" * 60)
    logger.info("DEMO MODE — synthetic data + small model")
    logger.info("=" * 60)

    config = get_default_config()
    config.experiment_name = "demo"
    config.model.backbone = args.backbone
    config.training.epochs = args.epochs
    config.training.batch_size = args.batch_size
    config.data.max_sequence_length = 256
    config.training.fp16 = False  # safer for demo

    # Generate synthetic data
    records, encoder = generate_demo_data(
        n_samples=args.n_samples,
        n_labels=args.n_labels,
        max_seq_len=200,
        min_seq_len=50,
    )
    config.model.num_labels = encoder.num_labels

    # Split
    n = len(records)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    train = records[:n_train]
    val = records[n_train: n_train + n_val]
    test = records[n_train + n_val:]

    logger.info(f"Demo data: train={len(train)}, val={len(val)}, test={len(test)}")
    logger.info(f"Labels: {encoder.num_labels}")

    # Build dataloaders
    train_loader, val_loader, test_loader = build_dataloaders(
        train, val, test, config
    )

    # Build model
    model = build_model(config)

    # Train
    trainer = Trainer(model, config, train_loader, val_loader, test_loader)
    test_metrics = trainer.train()

    logger.info("=" * 60)
    logger.info("DEMO COMPLETE")
    logger.info("=" * 60)

    # Quick prediction demo
    logger.info("\nSample prediction:")
    from src.inference import Predictor, format_prediction
    from src.dataset import get_tokenizer

    tokenizer, is_t5 = get_tokenizer(config)
    predictor = Predictor(model, tokenizer, encoder, config,
                          torch.device("cpu"), is_t5)

    sample_seq = records[0]["sequence"]
    result = predictor.predict(sample_seq, threshold=0.3, top_k=10)
    print(format_prediction(result))


# ────────────────────────────────────────────────────────────
# New: Embedding-based sklearn pipeline commands
# ────────────────────────────────────────────────────────────
def cmd_extract(args):
    """Extract embeddings from a frozen backbone and save to disk."""
    import gc
    from src.data_processing import load_single_split, LabelEncoder
    from src.embedding_extractor import EmbeddingExtractor
    from config.settings import PROCESSED_DATA_DIR

    config = get_default_config()
    config.experiment_name = args.experiment_name
    config.model.backbone = args.backbone
    config.data.max_sequence_length = args.max_seq_len

    logger.info("=" * 60)
    logger.info(f"EXTRACTING EMBEDDINGS  backbone={args.backbone}")
    logger.info("=" * 60)

    encoder = LabelEncoder().load(
        PROCESSED_DATA_DIR / args.experiment_name / "label_encoder.pkl"
    )
    config.model.num_labels = encoder.num_labels

    extractor = EmbeddingExtractor(config)

    # Load one split at a time to save memory
    for split_name in ["train", "val", "test"]:
        records = load_single_split(args.experiment_name, split_name, num_labels=encoder.num_labels)
        X, y = extractor.extract(records, batch_size=args.batch_size)
        EmbeddingExtractor.save(X, y, split_name, args.experiment_name, args.backbone)
        del X, y, records
        gc.collect()

    logger.info("Embedding extraction complete!")


def cmd_train_sklearn(args):
    """Train sklearn classifiers on pre-extracted embeddings."""
    from src.embedding_extractor import EmbeddingExtractor
    from src.sklearn_trainer import SklearnTrainer

    config = get_default_config()
    config.experiment_name = args.experiment_name
    config.model.backbone = args.backbone
    config.sklearn.lr_C = args.lr_C
    config.sklearn.rf_n_estimators = args.rf_n_estimators
    config.sklearn.mlp_hidden_layers = [int(x) for x in args.mlp_hidden.split(",")]
    config.sklearn.mlp_max_iter = args.mlp_max_iter

    classifiers = [c.strip() for c in args.classifiers.split(",")]

    logger.info("=" * 60)
    logger.info(f"TRAINING SKLEARN CLASSIFIERS: {classifiers}")
    logger.info("=" * 60)

    X_train, y_train = EmbeddingExtractor.load("train", args.experiment_name, args.backbone)
    X_val, y_val = EmbeddingExtractor.load("val", args.experiment_name, args.backbone)
    X_test, y_test = EmbeddingExtractor.load("test", args.experiment_name, args.backbone)

    trainer = SklearnTrainer(config)
    results = trainer.train_and_evaluate(
        X_train, y_train, X_val, y_val, X_test, y_test,
        classifiers=classifiers,
    )

    logger.info("sklearn training complete!")


def cmd_demo_sklearn(args):
    """Full demo: synthetic data → extract embeddings → train sklearn classifiers."""
    from src.data_processing import generate_demo_data
    from src.embedding_extractor import EmbeddingExtractor
    from src.sklearn_trainer import SklearnTrainer

    logger.info("=" * 60)
    logger.info("DEMO: Embedding + sklearn pipeline")
    logger.info("=" * 60)

    config = get_default_config()
    config.experiment_name = "demo_sklearn"
    config.model.backbone = args.backbone
    config.data.max_sequence_length = 256

    # 1) Generate synthetic data
    records, encoder = generate_demo_data(
        n_samples=args.n_samples,
        n_labels=args.n_labels,
        max_seq_len=200,
        min_seq_len=50,
    )
    config.model.num_labels = encoder.num_labels

    n = len(records)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    train = records[:n_train]
    val = records[n_train: n_train + n_val]
    test = records[n_train + n_val:]

    logger.info(f"Demo data: train={len(train)}, val={len(val)}, test={len(test)}, labels={encoder.num_labels}")

    # 2) Extract embeddings
    logger.info("\n" + "=" * 60)
    logger.info("STEP 1: Extracting embeddings")
    logger.info("=" * 60)

    extractor = EmbeddingExtractor(config)
    X_train, y_train = extractor.extract(train, batch_size=args.batch_size)
    X_val, y_val = extractor.extract(val, batch_size=args.batch_size)
    X_test, y_test = extractor.extract(test, batch_size=args.batch_size)

    logger.info(f"Embedding dimensions: {X_train.shape[1]}")

    # 3) Train classifiers
    logger.info("\n" + "=" * 60)
    logger.info("STEP 2: Training sklearn classifiers")
    logger.info("=" * 60)

    trainer = SklearnTrainer(config)
    results = trainer.train_and_evaluate(
        X_train, y_train, X_val, y_val, X_test, y_test,
        classifiers=["logistic_regression", "random_forest", "mlp"],
    )

    # 4) Quick inference demo
    logger.info("\n" + "=" * 60)
    logger.info("STEP 3: Sample prediction")
    logger.info("=" * 60)

    from src.sklearn_inference import SklearnPredictor
    best_clf = max(results, key=lambda k: results[k]["val_metrics"]["fmax"])
    logger.info(f"Best classifier by val F_max: {best_clf}")

    predictor = SklearnPredictor(config, classifier_name=best_clf, label_encoder=encoder)
    sample_result = predictor.predict(records[0]["sequence"], threshold=0.3, top_k=10)
    logger.info(f"  Sequence length: {sample_result['sequence_length']}")
    logger.info(f"  Predictions (threshold=0.3): {sample_result['num_predicted']}")
    if sample_result.get("top_k"):
        logger.info("  Top-5 predictions:")
        for label, prob in sample_result["top_k"][:5]:
            logger.info(f"    {label}: {prob:.4f}")

    logger.info("\n" + "=" * 60)
    logger.info("DEMO COMPLETE")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Protein Function Prediction from Sequence",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command")

    # ── prepare ──
    p_prepare = subparsers.add_parser("prepare", help="Download & preprocess data")
    p_prepare.add_argument("--experiment-name", default="default", help="Experiment name")
    p_prepare.add_argument("--namespace", default="MF", choices=["MF", "BP", "CC", "ALL"])
    p_prepare.add_argument("--min-count", type=int, default=50, help="Min annotations per term")
    p_prepare.add_argument("--max-seq-len", type=int, default=1024, help="Max sequence length")
    p_prepare.add_argument("--ec-numbers", action="store_true", help="Use EC numbers instead of GO")

    # ── train ──
    p_train = subparsers.add_parser("train", help="Train the model")
    p_train.add_argument("--experiment-name", default="default")
    p_train.add_argument("--backbone", default="esm2_t6", choices=[
        "esm2_t6", "esm2_t12", "esm2_t30", "esm2_t33", "esm2_t36", "esm2_t48",
        "prot_t5_xl", "prot_t5_base",
    ])
    p_train.add_argument("--freeze-backbone", action="store_true")
    p_train.add_argument("--freeze-layers", type=int, default=0)
    p_train.add_argument("--hidden-dim", type=int, default=512)
    p_train.add_argument("--dropout", type=float, default=0.3)
    p_train.add_argument("--mean-pooling", action="store_true")
    p_train.add_argument("--epochs", type=int, default=50)
    p_train.add_argument("--batch-size", type=int, default=16)
    p_train.add_argument("--lr", type=float, default=1e-4)
    p_train.add_argument("--backbone-lr", type=float, default=1e-5)
    p_train.add_argument("--fp16", action="store_true", default=True)
    p_train.add_argument("--focal-loss", action="store_true", default=True)
    p_train.add_argument("--patience", type=int, default=7)
    p_train.add_argument("--grad-accum", type=int, default=1)
    p_train.add_argument("--max-samples", type=int, default=0,
                         help="Limit training data to N samples (0 = use all)")

    # ── evaluate ──
    p_eval = subparsers.add_parser("evaluate", help="Evaluate on test set")
    p_eval.add_argument("--checkpoint", required=True, help="Path to model checkpoint")

    # ── predict ──
    p_pred = subparsers.add_parser("predict", help="Predict from sequence/FASTA")
    p_pred.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    p_pred.add_argument("--label-encoder", required=True, help="Path to label_encoder.pkl")
    p_pred.add_argument("--sequence", help="Single amino acid sequence")
    p_pred.add_argument("--fasta", help="Path to FASTA file")
    p_pred.add_argument("--output", help="Output JSON path")
    p_pred.add_argument("--threshold", type=float, default=0.5)
    p_pred.add_argument("--top-k", type=int, default=20)
    p_pred.add_argument("--device", default="cuda")

    # ── demo ──
    p_demo = subparsers.add_parser("demo", help="Quick demo with synthetic data (end-to-end deep model)")
    p_demo.add_argument("--backbone", default="esm2_t6")
    p_demo.add_argument("--epochs", type=int, default=3)
    p_demo.add_argument("--batch-size", type=int, default=8)
    p_demo.add_argument("--n-samples", type=int, default=200)
    p_demo.add_argument("--n-labels", type=int, default=20)

    # ── extract ──
    p_extract = subparsers.add_parser("extract", help="Extract embeddings from a frozen backbone")
    p_extract.add_argument("--experiment-name", default="default")
    p_extract.add_argument("--backbone", default="esm2_t6", choices=list(SUPPORTED_BACKBONES.keys()))
    p_extract.add_argument("--batch-size", type=int, default=16)
    p_extract.add_argument("--max-seq-len", type=int, default=1024)

    # ── train-sklearn ──
    p_tsk = subparsers.add_parser("train-sklearn", help="Train sklearn classifiers on pre-extracted embeddings")
    p_tsk.add_argument("--experiment-name", default="default")
    p_tsk.add_argument("--backbone", default="esm2_t6", help="Backbone used during extraction")
    p_tsk.add_argument("--classifiers", default="logistic_regression,random_forest,mlp",
                       help="Comma-separated list of classifiers")
    p_tsk.add_argument("--lr-C", type=float, default=1.0, help="Logistic Regression regularisation")
    p_tsk.add_argument("--rf-n-estimators", type=int, default=100)
    p_tsk.add_argument("--mlp-hidden", default="512,256", help="MLP hidden layer sizes")
    p_tsk.add_argument("--mlp-max-iter", type=int, default=300)

    # ── demo-sklearn ──
    p_dsk = subparsers.add_parser("demo-sklearn", help="Full demo: synthetic data → embeddings → sklearn")
    p_dsk.add_argument("--backbone", default="esm2_t6", choices=list(SUPPORTED_BACKBONES.keys()))
    p_dsk.add_argument("--batch-size", type=int, default=8)
    p_dsk.add_argument("--n-samples", type=int, default=200)
    p_dsk.add_argument("--n-labels", type=int, default=20)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    command_map = {
        "prepare": cmd_prepare,
        "train": cmd_train,
        "evaluate": cmd_evaluate,
        "predict": cmd_predict,
        "demo": cmd_demo,
        "extract": cmd_extract,
        "train-sklearn": cmd_train_sklearn,
        "demo-sklearn": cmd_demo_sklearn,
    }

    command_map[args.command](args)


if __name__ == "__main__":
    main()
