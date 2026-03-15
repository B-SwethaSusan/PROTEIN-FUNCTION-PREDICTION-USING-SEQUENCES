"""Quick training test on a small subset of real data."""
import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
logger = logging.getLogger("test_train")

from src.data_processing import load_processed_data

logger.info("Loading data...")
try:
    train, val, test, encoder = load_processed_data("default")
    logger.info(f"Loaded: train={len(train)}, val={len(val)}, test={len(test)}, labels={encoder.num_labels}")

    # Subset
    train = train[:500]
    val = val[:100]
    test = test[:100]
    logger.info(f"Subsetted: train={len(train)}, val={len(val)}, test={len(test)}")

    from src.dataset import build_dataloaders
    from config.settings import get_default_config

    config = get_default_config()
    config.model.num_labels = encoder.num_labels
    config.model.backbone = "esm2_t6"
    config.model.freeze_backbone = True
    config.training.batch_size = 4
    config.training.epochs = 3
    config.data.max_sequence_length = 512

    logger.info("Building dataloaders...")
    train_loader, val_loader, test_loader = build_dataloaders(train, val, test, config)
    logger.info(f"DataLoaders: train={len(train_loader)}, val={len(val_loader)}, test={len(test_loader)}")

    from src.model import build_model
    logger.info("Building model...")
    model = build_model(config)

    from src.trainer import Trainer
    trainer = Trainer(model, config, train_loader, val_loader, test_loader)
    test_metrics = trainer.train()

    logger.info("Training complete!")
    if test_metrics:
        logger.info(f"Test F_max: {test_metrics.get('fmax', 0):.4f}")

except Exception as e:
    logger.error(f"Error: {e}", exc_info=True)
