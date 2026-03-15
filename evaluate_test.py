"""Evaluate best checkpoint on test set and run sample inference."""
import sys, logging, json, torch
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
logger = logging.getLogger("evaluate")

from pathlib import Path
from src.data_processing import load_processed_data
from src.dataset import build_dataloaders
from src.model import build_model
from src.trainer import Trainer
from src.metrics import compute_all_metrics as compute_metrics
from config.settings import get_default_config

MODEL_DIR = Path("models/protein_func_pred")

def find_best_checkpoint():
    pts = sorted(MODEL_DIR.glob("checkpoint_*.pt"), key=lambda p: p.stat().st_mtime)
    if pts:
        return pts[-1]  # latest = best fmax
    return None

def main():
    logger.info("Loading data (subset)...")
    train, val, test, encoder = load_processed_data("default")
    train = train[:100]
    val = val[:100]
    test = test[:100]
    logger.info(f"Using {len(test)} test samples, {encoder.num_labels} labels")

    config = get_default_config()
    config.model.num_labels = encoder.num_labels
    config.model.backbone = "esm2_t6"
    config.model.freeze_backbone = True
    config.training.batch_size = 8
    config.data.max_sequence_length = 512

    _, _, test_loader = build_dataloaders(train, val, test, config)
    model = build_model(config)

    best_ckpt = find_best_checkpoint()
    if not best_ckpt:
        logger.error("No checkpoint found!")
        return

    logger.info(f"Loading checkpoint: {best_ckpt.name}")
    state = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    # Run evaluation
    logger.info("Running test evaluation...")
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            labels = batch["labels"]
            output = model(input_ids, attention_mask)
            probs = torch.sigmoid(output["logits"])
            all_preds.append(probs.cpu())
            all_labels.append(labels.cpu())

    preds = torch.cat(all_preds, dim=0).numpy()
    labels = torch.cat(all_labels, dim=0).numpy()
    
    metrics = compute_metrics(labels, preds)
    logger.info("="*60)
    logger.info("TEST RESULTS")
    logger.info("="*60)
    for k, v in metrics.items():
        logger.info(f"  {k}: {v:.4f}")

    with open(MODEL_DIR / "test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Saved to {MODEL_DIR / 'test_metrics.json'}")

    # Sample inference
    logger.info("="*60)
    logger.info("SAMPLE INFERENCE")
    logger.info("="*60)
    sample = test[0]
    seq = sample["sequence"][:80]
    logger.info(f"Protein: {sample.get('id', 'unknown')}")
    logger.info(f"Sequence: {seq}...")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
    tokens = tokenizer(sample["sequence"][:512], return_tensors="pt", padding=True, truncation=True, max_length=512)
    with torch.no_grad():
        output = model(tokens["input_ids"], tokens["attention_mask"])
        probs = torch.sigmoid(output["logits"])[0]

    top_k = 10
    top_indices = probs.argsort(descending=True)[:top_k]
    logger.info(f"Top {top_k} predicted GO terms:")
    for idx in top_indices:
        go_term = encoder.idx_to_label.get(idx.item(), f"idx_{idx.item()}")
        logger.info(f"  {go_term}: {probs[idx].item():.4f}")

    # Show true labels for this protein
    true_indices = [i for i, v in enumerate(sample["labels"]) if v > 0]
    true_terms = [encoder.idx_to_label.get(i, f"idx_{i}") for i in true_indices[:10]]
    logger.info(f"True GO terms (first 10): {true_terms}")

if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    main()
