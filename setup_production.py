"""
Setup script for deploying with trained model artifacts from Colab.

Usage (sklearn pipeline):
    python setup_production.py --sklearn --label-encoder label_encoder.pkl --sklearn-dir sklearn/
    python setup_production.py --sklearn --label-encoder label_encoder.pkl --sklearn-zip sklearn_models.zip

Usage (deep pipeline):
    python setup_production.py --checkpoint best_checkpoint.pt --label-encoder label_encoder.pkl

After setup, start the server:
    uvicorn app.server:app --host 0.0.0.0 --port 8000
"""

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def _copy_label_encoder(encoder_src: str) -> Path:
    enc_src = Path(encoder_src)
    if not enc_src.exists():
        print(f"Error: label encoder not found: {enc_src}")
        sys.exit(1)
    data_dir = PROJECT_ROOT / "data" / "processed" / "production"
    data_dir.mkdir(parents=True, exist_ok=True)
    enc_dest = data_dir / "label_encoder.pkl"
    print(f"Copying label encoder → {enc_dest}")
    shutil.copy2(enc_src, enc_dest)
    print(f"  ✓ {enc_dest.stat().st_size / 1e3:.1f} KB")
    return enc_dest


def setup_deep(checkpoint_src: str, encoder_src: str):
    """Setup deep-learning pipeline artifacts."""
    ckpt_src = Path(checkpoint_src)
    if not ckpt_src.exists():
        print(f"Error: checkpoint not found: {ckpt_src}")
        sys.exit(1)

    enc_dest = _copy_label_encoder(encoder_src)

    model_dir = PROJECT_ROOT / "models" / "production"
    model_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dest = model_dir / "best_checkpoint.pt"

    print(f"Copying checkpoint → {ckpt_dest}")
    shutil.copy2(ckpt_src, ckpt_dest)
    print(f"  ✓ {ckpt_dest.stat().st_size / 1e6:.1f} MB")

    print("\n--- Ready to launch ---")
    print("uvicorn app.server:app --host 0.0.0.0 --port 8000")


def setup_sklearn(encoder_src: str, sklearn_dir: str = None, sklearn_zip: str = None):
    """Setup sklearn pipeline artifacts."""
    enc_dest = _copy_label_encoder(encoder_src)

    target_dir = PROJECT_ROOT / "models" / "production" / "sklearn"
    target_dir.mkdir(parents=True, exist_ok=True)

    if sklearn_zip:
        zip_path = Path(sklearn_zip)
        if not zip_path.exists():
            print(f"Error: sklearn zip not found: {zip_path}")
            sys.exit(1)
        print(f"Extracting {zip_path} → {target_dir}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                # Extract files to target dir (flatten if needed)
                filename = Path(member).name
                if not filename or filename.startswith("."):
                    continue
                data = zf.read(member)
                dest = target_dir / filename
                dest.write_bytes(data)
                print(f"  ✓ {filename} ({len(data) / 1e6:.1f} MB)")
    elif sklearn_dir:
        src_dir = Path(sklearn_dir)
        if not src_dir.exists():
            print(f"Error: sklearn directory not found: {src_dir}")
            sys.exit(1)
        print(f"Copying {src_dir} → {target_dir}")
        for f in src_dir.iterdir():
            if f.is_file():
                shutil.copy2(f, target_dir / f.name)
                print(f"  ✓ {f.name} ({f.stat().st_size / 1e6:.1f} MB)")
    else:
        print("Error: provide --sklearn-dir or --sklearn-zip")
        sys.exit(1)

    print("\n--- Ready to launch ---")
    print("uvicorn app.server:app --host 0.0.0.0 --port 8000")


def main():
    parser = argparse.ArgumentParser(description="Setup production model artifacts")
    parser.add_argument("--sklearn", action="store_true", help="Use sklearn pipeline")
    parser.add_argument("--checkpoint", help="Path to best_checkpoint.pt (deep pipeline)")
    parser.add_argument("--label-encoder", required=True, help="Path to label_encoder.pkl")
    parser.add_argument("--sklearn-dir", help="Path to sklearn model directory")
    parser.add_argument("--sklearn-zip", help="Path to sklearn_models.zip")
    args = parser.parse_args()

    if args.sklearn:
        setup_sklearn(args.label_encoder, args.sklearn_dir, args.sklearn_zip)
    else:
        if not args.checkpoint:
            args.checkpoint = input("Path to best_checkpoint.pt: ").strip().strip('"')
        setup_deep(args.checkpoint, args.label_encoder)


if __name__ == "__main__":
    main()
