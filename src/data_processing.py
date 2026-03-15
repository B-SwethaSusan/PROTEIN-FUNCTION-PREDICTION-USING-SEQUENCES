"""
Data downloading, parsing, and preprocessing for protein function prediction.

Handles:
  1. Downloading Swiss-Prot data from UniProt
  2. Downloading GO ontology (OBO file)
  3. Parsing Swiss-Prot flat files to extract sequences + GO / EC annotations
  4. Filtering, splitting, and serialising datasets
"""

import gzip
import json
import logging
import pickle
import ssl
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import obonet
from Bio import SeqIO
from tqdm import tqdm

from config.settings import (
    Config,
    GO_NAMESPACES,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    get_default_config,
)

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────
# 1. Download helpers
# ────────────────────────────────────────────────
def _get_ssl_context():
    """Create an SSL context that bypasses certificate verification.
    
    Needed in environments with corporate proxies / self-signed certs.
    """
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def _build_opener():
    """Build a urllib opener with SSL bypass, redirect support, and User-Agent."""
    ssl_handler = urllib.request.HTTPSHandler(context=_get_ssl_context())
    opener = urllib.request.build_opener(
        ssl_handler,
        urllib.request.HTTPRedirectHandler(),
    )
    opener.addheaders = [
        ("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ProtFuncPred/1.0"),
    ]
    return opener


def download_file(url: str, dest: Path, desc: str = "Downloading", max_retries: int = 3) -> Path:
    """Download a file with SSL bypass, size verification, and retry logic."""
    if dest.exists():
        logger.info(f"File already exists: {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"{desc}: {url} → {dest}")

    # Use a temp file so interrupted downloads don't leave corrupt files
    tmp_dest = dest.with_suffix(dest.suffix + ".tmp")

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"Download attempt {attempt}/{max_retries}")
            opener = _build_opener()
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ProtFuncPred/1.0"},
            )
            with opener.open(req, timeout=300) as response, open(tmp_dest, "wb") as out_file:
                total = int(response.headers.get("Content-Length", 0))
                downloaded = 0
                chunk_size = 1024 * 1024  # 1 MB chunks
                while True:
                    try:
                        chunk = response.read(chunk_size)
                    except Exception as read_err:
                        logger.warning(f"Read error at {downloaded / 1e6:.1f} MB: {read_err}")
                        break
                    if not chunk:
                        break
                    out_file.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = 100 * downloaded / total
                        if downloaded % (10 * chunk_size) == 0 or pct >= 100:
                            logger.info(f"  {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.0f}%)")
                    else:
                        if downloaded % (5 * chunk_size) == 0:
                            logger.info(f"  {downloaded / 1e6:.1f} MB downloaded")

            # Verify file size matches Content-Length
            if total > 0 and downloaded < total:
                logger.warning(
                    f"Incomplete download: got {downloaded / 1e6:.1f} MB "
                    f"of {total / 1e6:.1f} MB ({100 * downloaded / total:.0f}%)"
                )
                if tmp_dest.exists():
                    tmp_dest.unlink()
                if attempt < max_retries:
                    import time
                    wait = 10 * attempt
                    logger.info(f"Retrying in {wait}s...")
                    time.sleep(wait)
                    continue
                else:
                    raise RuntimeError(f"Download incomplete after {max_retries} attempts")

            # Rename temp → final only on success
            tmp_dest.rename(dest)
            logger.info(f"Download complete: {dest} ({downloaded / 1e6:.1f} MB)")
            return dest

        except RuntimeError:
            raise
        except Exception as e:
            logger.warning(f"Download attempt {attempt} failed: {e}")
            if tmp_dest.exists():
                tmp_dest.unlink()
            if attempt < max_retries:
                import time
                wait = 10 * attempt
                logger.info(f"Retrying in {wait}s...")
                time.sleep(wait)
            else:
                raise

    return dest


def download_swissprot(config: Config) -> Path:
    """Download Swiss-Prot .dat.gz from UniProt."""
    dest = RAW_DATA_DIR / "uniprot_sprot.dat.gz"
    return download_file(config.data.swissprot_url, dest, "Downloading Swiss-Prot")


def download_go_obo(config: Config) -> Path:
    """Download GO ontology OBO file, trying multiple mirror URLs."""
    dest = RAW_DATA_DIR / "go.obo"
    if dest.exists():
        logger.info(f"File already exists: {dest}")
        return dest

    # Try multiple URLs in order of reliability
    urls = [
        config.data.go_obo_url,
        "https://current.geneontology.org/ontology/go.obo",
        "https://release.geneontology.org/2024-06-17/ontology/go.obo",
        "https://raw.githubusercontent.com/geneontology/go-ontology/master/src/ontology/go.obo",
    ]

    last_error = None
    for url in urls:
        try:
            logger.info(f"Trying GO OBO from: {url}")
            return download_file(url, dest, "Downloading GO ontology")
        except Exception as e:
            last_error = e
            logger.warning(f"Failed to download from {url}: {e}")
            continue

    raise RuntimeError(
        f"Could not download GO OBO from any mirror. Last error: {last_error}"
    )


# ────────────────────────────────────────────────
# 2. GO ontology helpers
# ────────────────────────────────────────────────
class GOOntology:
    """Lightweight wrapper around the GO OBO graph."""

    def __init__(self, obo_path: Path):
        logger.info(f"Loading GO ontology from {obo_path}")
        self.graph = obonet.read_obo(str(obo_path))
        self.id_to_name: Dict[str, str] = {}
        self.id_to_namespace: Dict[str, str] = {}
        for node, data in self.graph.nodes(data=True):
            self.id_to_name[node] = data.get("name", "")
            self.id_to_namespace[node] = data.get("namespace", "")

    def get_ancestors(self, go_id: str) -> Set[str]:
        """Return all ancestor GO terms (via is_a edges)."""
        import networkx as nx
        try:
            return nx.descendants(self.graph, go_id)  # obonet reverses edges
        except Exception:
            return set()

    def propagate_annotations(self, go_ids: Set[str]) -> Set[str]:
        """Propagate annotations up the GO DAG (true-path rule)."""
        propagated = set(go_ids)
        for go_id in go_ids:
            propagated |= self.get_ancestors(go_id)
        return propagated

    def filter_by_namespace(self, go_ids: Set[str], namespace: str) -> Set[str]:
        """Keep only GO terms from a specific namespace."""
        ns_full = GO_NAMESPACES.get(namespace, namespace)
        return {gid for gid in go_ids if self.id_to_namespace.get(gid) == ns_full}

    def get_depth(self, go_id: str) -> int:
        """Return depth of a GO term from its root (0 = root)."""
        import networkx as nx
        roots = {"GO:0003674", "GO:0008150", "GO:0005575"}
        if go_id in roots:
            return 0
        try:
            ancestors = nx.descendants(self.graph, go_id)  # obonet reverses edges
            root_ancestors = ancestors & roots
            if not root_ancestors:
                return -1
            return min(
                nx.shortest_path_length(self.graph, go_id, r)
                for r in root_ancestors
            )
        except Exception:
            return -1

    def is_informative(self, go_id: str, min_depth: int = 3) -> bool:
        """Return True if the GO term is specific enough (not a root/shallow term)."""
        depth = self.get_depth(go_id)
        return depth >= min_depth


# ────────────────────────────────────────────────
# 3. Swiss-Prot parser
# ────────────────────────────────────────────────
def parse_swissprot(dat_gz_path: Path, config: Config) -> List[Dict]:
    """
    Parse a Swiss-Prot .dat.gz file.

    Returns list of dicts:
      {
        "id": str,
        "sequence": str,
        "go_terms": [str, ...],
        "ec_numbers": [str, ...],
        "organism": str,
        "length": int
      }
    """
    records = []
    logger.info(f"Parsing Swiss-Prot: {dat_gz_path}")

    handle = gzip.open(str(dat_gz_path), "rt")
    for record in tqdm(SeqIO.parse(handle, "swiss"), desc="Parsing Swiss-Prot"):
        seq = str(record.seq)

        # Length filter
        if len(seq) < config.data.min_sequence_length:
            continue
        if len(seq) > config.data.max_sequence_length:
            continue

        # Extract GO terms
        go_terms = set()
        ec_numbers = set()
        for ref in record.dbxrefs:
            if ref.startswith("GO:"):
                # dbxrefs format is "GO:GO:0046782" — extract the "GO:NNNNNNN" part
                go_id = ref.split(":", 1)[1]  # "GO:0046782"
                go_terms.add(go_id)
            # EC from dbxrefs
            if ref.startswith("EC:"):
                ec_numbers.add(ref.replace("EC:", ""))

        # EC from description
        if hasattr(record, "description"):
            import re
            ec_matches = re.findall(r"EC[= ]([\d\-]+\.[\d\-]+\.[\d\-]+\.[\d\-]+)", record.description)
            ec_numbers.update(ec_matches)

        # Skip if no annotations
        if not go_terms and not ec_numbers:
            continue

        organism = ""
        if hasattr(record, "annotations") and "organism" in record.annotations:
            organism = record.annotations["organism"]

        records.append({
            "id": record.id,
            "sequence": seq,
            "go_terms": sorted(go_terms),
            "ec_numbers": sorted(ec_numbers),
            "organism": organism,
            "length": len(seq),
        })

    handle.close()
    logger.info(f"Parsed {len(records):,} annotated proteins")
    return records


# ────────────────────────────────────────────────
# 4. Label encoding
# ────────────────────────────────────────────────
class LabelEncoder:
    """Multi-label encoder for GO terms or EC numbers."""

    def __init__(self):
        self.label_to_idx: Dict[str, int] = {}
        self.idx_to_label: Dict[int, str] = {}
        self.num_labels: int = 0

    def fit(self, all_labels: List[List[str]], min_count: int = 1) -> "LabelEncoder":
        counter = Counter(lbl for labels in all_labels for lbl in labels)
        filtered = sorted([lbl for lbl, cnt in counter.items() if cnt >= min_count])
        self.label_to_idx = {lbl: i for i, lbl in enumerate(filtered)}
        self.idx_to_label = {i: lbl for lbl, i in self.label_to_idx.items()}
        self.num_labels = len(filtered)
        logger.info(f"LabelEncoder: {self.num_labels} labels (min_count={min_count})")
        return self

    def encode(self, labels: List[str]) -> np.ndarray:
        vec = np.zeros(self.num_labels, dtype=np.float32)
        for lbl in labels:
            if lbl in self.label_to_idx:
                vec[self.label_to_idx[lbl]] = 1.0
        return vec

    def decode(self, vec: np.ndarray, threshold: float = 0.5) -> List[str]:
        indices = np.where(vec >= threshold)[0]
        return [self.idx_to_label[i] for i in indices if i in self.idx_to_label]

    def decode_topk(self, vec: np.ndarray, k: int = 10) -> List[Tuple[str, float]]:
        top_indices = np.argsort(vec)[::-1][:k]
        return [(self.idx_to_label[i], float(vec[i])) for i in top_indices if i in self.idx_to_label]

    def save(self, path: Path):
        with open(path, "wb") as f:
            pickle.dump({"l2i": self.label_to_idx, "i2l": self.idx_to_label}, f)
        logger.info(f"LabelEncoder saved to {path}")

    def load(self, path: Path) -> "LabelEncoder":
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.label_to_idx = data["l2i"]
        self.idx_to_label = data["i2l"]
        self.num_labels = len(self.label_to_idx)
        logger.info(f"LabelEncoder loaded: {self.num_labels} labels")
        return self


# ────────────────────────────────────────────────
# 5. Pipeline: process & split
# ────────────────────────────────────────────────
def process_and_split(
    records: List[Dict],
    config: Config,
    go_ontology: Optional[GOOntology] = None,
) -> Tuple[List[Dict], List[Dict], List[Dict], LabelEncoder]:
    """
    Process raw records → filter labels → encode → train/val/test split.

    Returns (train, val, test, label_encoder).
    """
    label_key = "ec_numbers" if config.data.use_ec_numbers else "go_terms"

    # --- namespace filter for GO ---
    if not config.data.use_ec_numbers and go_ontology and config.data.go_namespace != "ALL":
        for rec in records:
            rec["go_terms"] = sorted(
                go_ontology.filter_by_namespace(set(rec["go_terms"]), config.data.go_namespace)
            )

    # --- propagate GO annotations ---
    if not config.data.use_ec_numbers and go_ontology:
        for rec in records:
            rec["go_terms"] = sorted(
                go_ontology.propagate_annotations(set(rec["go_terms"]))
            )

    # Remove records with no annotations after filtering
    records = [r for r in records if len(r[label_key]) > 0]
    logger.info(f"Records after namespace/propagation filter: {len(records):,}")

    # --- fit label encoder ---
    encoder = LabelEncoder()
    encoder.fit([r[label_key] for r in records], min_count=config.data.min_term_count)

    # Refilter: only keep records that have at least 1 surviving label
    filtered = []
    for r in records:
        encoded = encoder.encode(r[label_key])
        if encoded.sum() > 0:
            r["labels"] = encoded
            filtered.append(r)
    records = filtered
    logger.info(f"Records after min-count filter: {len(records):,}")

    # --- deterministic shuffle & split ---
    rng = np.random.RandomState(config.training.seed)
    indices = rng.permutation(len(records))
    n = len(records)
    n_train = int(n * config.data.train_ratio)
    n_val = int(n * config.data.val_ratio)

    train = [records[i] for i in indices[:n_train]]
    val = [records[i] for i in indices[n_train: n_train + n_val]]
    test = [records[i] for i in indices[n_train + n_val:]]

    logger.info(f"Split → train: {len(train)}, val: {len(val)}, test: {len(test)}")
    return train, val, test, encoder


# ────────────────────────────────────────────────
# 6. Serialization helpers
# ────────────────────────────────────────────────
def save_processed_data(
    train: List[Dict],
    val: List[Dict],
    test: List[Dict],
    encoder: LabelEncoder,
    config: Config,
):
    """Save processed splits and encoder to disk."""
    out_dir = PROCESSED_DATA_DIR / config.experiment_name
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, data in [("train", train), ("val", val), ("test", test)]:
        path = out_dir / f"{name}.json"
        # Store label indices (sparse) instead of full dense vectors to save space
        with open(path, "w") as f:
            f.write("[\n")
            for i, rec in enumerate(data):
                r = {k: v for k, v in rec.items() if k != "labels"}
                r["label_indices"] = np.where(rec["labels"] > 0)[0].tolist()
                line = json.dumps(r)
                if i < len(data) - 1:
                    f.write(line + ",\n")
                else:
                    f.write(line + "\n")
            f.write("]")
        logger.info(f"Saved {len(data)} records to {path}")

    encoder.save(out_dir / "label_encoder.pkl")

    # Save config snapshot
    import dataclasses, json as _json
    cfg_dict = dataclasses.asdict(config)
    with open(out_dir / "config.json", "w") as f:
        _json.dump(cfg_dict, f, indent=2)
    logger.info(f"Config saved to {out_dir / 'config.json'}")


def load_processed_data(
    experiment_name: str,
) -> Tuple[List[Dict], List[Dict], List[Dict], LabelEncoder]:
    """Load previously processed splits and encoder."""
    out_dir = PROCESSED_DATA_DIR / experiment_name

    encoder = LabelEncoder().load(out_dir / "label_encoder.pkl")

    splits = {}
    for name in ["train", "val", "test"]:
        splits[name] = load_single_split(experiment_name, name, num_labels=encoder.num_labels)

    return splits["train"], splits["val"], splits["test"], encoder


def load_single_split(
    experiment_name: str,
    split_name: str,
    num_labels: Optional[int] = None,
) -> List[Dict]:
    """Load a single processed split from disk."""
    path = PROCESSED_DATA_DIR / experiment_name / f"{split_name}.json"
    with open(path) as f:
        data = json.load(f)
    for rec in data:
        if "label_indices" in rec:
            # Sparse format: reconstruct dense vector from indices
            vec = np.zeros(num_labels, dtype=np.float32) if num_labels else np.zeros(1)
            for idx in rec["label_indices"]:
                vec[idx] = 1.0
            rec["labels"] = vec
            del rec["label_indices"]
        else:
            # Legacy dense format
            rec["labels"] = np.array(rec["labels"], dtype=np.float32)
    logger.info(f"Loaded {len(data)} records from {path}")
    return data


# ────────────────────────────────────────────────
# 7. Generate synthetic demo data (for quick testing)
# ────────────────────────────────────────────────
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def generate_demo_data(
    n_samples: int = 1000,
    n_labels: int = 50,
    max_seq_len: int = 512,
    min_seq_len: int = 50,
    seed: int = 42,
) -> Tuple[List[Dict], LabelEncoder]:
    """
    Generate synthetic protein sequences and random GO-like labels
    for rapid prototyping without downloading real data.
    """
    rng = np.random.RandomState(seed)
    label_names = [f"GO:{7000000 + i}" for i in range(n_labels)]
    
    encoder = LabelEncoder()
    encoder.label_to_idx = {lbl: i for i, lbl in enumerate(label_names)}
    encoder.idx_to_label = {i: lbl for i, lbl in enumerate(label_names)}
    encoder.num_labels = n_labels

    records = []
    for i in range(n_samples):
        seq_len = rng.randint(min_seq_len, max_seq_len + 1)
        seq = "".join(rng.choice(list(AMINO_ACIDS), size=seq_len))

        # Each protein has ~3-8 labels
        n_pos = rng.randint(3, 9)
        chosen = rng.choice(n_labels, size=n_pos, replace=False)
        labels = np.zeros(n_labels, dtype=np.float32)
        labels[chosen] = 1.0

        records.append({
            "id": f"DEMO_{i:05d}",
            "sequence": seq,
            "go_terms": [label_names[j] for j in chosen],
            "ec_numbers": [],
            "organism": "Synthetic",
            "length": seq_len,
            "labels": labels,
        })

    logger.info(f"Generated {n_samples} synthetic protein records with {n_labels} labels")
    return records, encoder
