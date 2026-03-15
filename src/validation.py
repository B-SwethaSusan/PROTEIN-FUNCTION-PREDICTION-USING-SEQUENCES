"""
Input validation for protein sequences and pipeline arguments.

Validates that user-provided sequences are valid amino acid sequences,
not DNA/RNA, not random text, and within acceptable length bounds.
"""

import re
import logging
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

# Standard 20 amino acids
VALID_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")

# Ambiguous / non-standard amino acid codes (IUPAC)
AMBIGUOUS_AMINO_ACIDS = set("BJOUXZ")

# All characters that can appear in a protein sequence
ALL_PROTEIN_CHARS = VALID_AMINO_ACIDS | AMBIGUOUS_AMINO_ACIDS

# DNA/RNA-only characters (not in standard amino acids)
# T is shared between DNA and protein. We detect DNA by checking
# if the sequence is composed almost entirely of {A, T/U, G, C, N}.
DNA_BASES = set("ATGCN")
RNA_BASES = set("AUGCN")

# Minimum meaningful protein length (dipeptide = 2, but realistically ≥10)
MIN_SEQUENCE_LENGTH = 10

# Maximum sequence length the model can handle
MAX_SEQUENCE_LENGTH = 10000


class SequenceValidationError(ValueError):
    """Raised when a protein sequence fails validation."""
    pass


def validate_sequence(
    sequence: str,
    min_length: int = MIN_SEQUENCE_LENGTH,
    max_length: int = MAX_SEQUENCE_LENGTH,
    allow_ambiguous: bool = True,
) -> Tuple[str, List[str]]:
    """
    Validate a protein sequence and return the cleaned version.

    Args:
        sequence: raw input string
        min_length: minimum acceptable length
        max_length: maximum acceptable length
        allow_ambiguous: whether to allow ambiguous AA codes (B, J, O, U, X, Z)

    Returns:
        Tuple of (cleaned_sequence, list_of_warnings)

    Raises:
        SequenceValidationError: if the sequence is invalid
    """
    warnings = []

    if sequence is None:
        raise SequenceValidationError("Sequence is None. Provide a valid amino acid sequence.")

    if not isinstance(sequence, str):
        raise SequenceValidationError(
            f"Sequence must be a string, got {type(sequence).__name__}."
        )

    # Strip whitespace, newlines, FASTA header lines
    cleaned = sequence.strip()

    # Remove FASTA header if present
    if cleaned.startswith(">"):
        lines = cleaned.split("\n")
        header = lines[0]
        cleaned = "".join(lines[1:])
        warnings.append(f"FASTA header removed: {header[:60]}")

    # --- Detect natural language (words separated by spaces) ---
    # Numbered format like "MKTL LVAV 10 TGFG" is allowed — those are AA blocks
    # Natural language has words with non-AA characters (b, j, etc.) or lowercase
    words = cleaned.split()
    if len(words) >= 3:
        alpha_words = [w for w in words if w.isalpha()]
        if len(alpha_words) >= 3:
            avg_word_len = sum(len(w) for w in alpha_words) / len(alpha_words)
            # Check if words contain characters not found in amino acids
            non_aa_chars = set("bjouxz")  # lowercase non-standard
            non_protein_words = sum(
                1 for w in alpha_words
                if set(w.lower()) & non_aa_chars
            )
            # If most words have non-AA chars and are short, it's natural language
            if avg_word_len < 6 and non_protein_words > len(alpha_words) * 0.3:
                raise SequenceValidationError(
                    "Input appears to be natural language text, not a protein sequence. "
                    "Protein sequences are continuous strings of amino acid letters "
                    "without spaces between words (e.g., 'MKTLLVAVTGFGR...')."
                )

    # Remove all whitespace and digits (some formats include position numbers)
    cleaned = re.sub(r"[\s\d]", "", cleaned)

    # Convert to uppercase
    cleaned = cleaned.upper()

    # --- Check if input was mostly non-alphabetic before cleaning ---
    raw_stripped = re.sub(r"\s", "", sequence.lstrip(">").split("\n", 1)[-1] if ">" in sequence else sequence)
    if len(raw_stripped) > 0:
        alpha_count = sum(1 for c in raw_stripped if c.isalpha())
        if alpha_count < len(raw_stripped) * 0.7:
            raise SequenceValidationError(
                f"Input is mostly non-alphabetic characters ({alpha_count}/{len(raw_stripped)} letters). "
                f"Expected a protein amino acid sequence (e.g., 'MKTLLVAVTGFGR...')."
            )

    # --- Empty check ---
    if len(cleaned) == 0:
        raise SequenceValidationError(
            "Empty sequence provided. Provide a valid amino acid sequence "
            "(e.g., 'MKTLLVAVTGFGR...')."
        )

    # --- Length checks ---
    if len(cleaned) < min_length:
        raise SequenceValidationError(
            f"Sequence too short ({len(cleaned)} residues). "
            f"Minimum length is {min_length} residues. "
            f"Protein sequences typically have 50-2000 amino acids."
        )

    if len(cleaned) > max_length:
        raise SequenceValidationError(
            f"Sequence too long ({len(cleaned)} residues). "
            f"Maximum supported length is {max_length} residues. "
            f"Consider trimming or using a different approach for very long proteins."
        )

    # --- Character validation ---
    invalid_chars = set(cleaned) - ALL_PROTEIN_CHARS
    if invalid_chars:
        # Check if it looks like DNA/RNA
        if _looks_like_nucleotide(cleaned):
            raise SequenceValidationError(
                "Input appears to be a DNA/RNA sequence, not a protein sequence. "
                "This model predicts protein function from amino acid sequences. "
                "If you have a nucleotide sequence, translate it to protein first "
                "(e.g., using Biopython's Seq.translate())."
            )

        # Check if it looks like random text / numbers
        alpha_ratio = sum(1 for c in cleaned if c.isalpha()) / len(cleaned)
        if alpha_ratio < 0.8:
            raise SequenceValidationError(
                f"Input contains too many non-alphabetic characters ({1-alpha_ratio:.0%}). "
                f"Expected a protein sequence using standard amino acid letters "
                f"(ACDEFGHIKLMNPQRSTVWY)."
            )

        raise SequenceValidationError(
            f"Sequence contains invalid characters: {sorted(invalid_chars)}. "
            f"Valid amino acid characters are: {sorted(VALID_AMINO_ACIDS)}. "
            f"Check that you are providing a protein (amino acid) sequence."
        )

    # --- DNA/RNA detection (sequences using only ATGC are ambiguous) ---
    if _looks_like_nucleotide(cleaned):
        raise SequenceValidationError(
            "Input appears to be a DNA/RNA sequence, not a protein sequence. "
            "The sequence is composed almost entirely of nucleotide characters "
            "(A, T/U, G, C). This model requires amino acid sequences. "
            "Translate your nucleotide sequence to protein first."
        )

    # --- Ambiguous residue check ---
    if not allow_ambiguous:
        ambiguous_found = set(cleaned) & AMBIGUOUS_AMINO_ACIDS
        if ambiguous_found:
            raise SequenceValidationError(
                f"Sequence contains ambiguous amino acid codes: {sorted(ambiguous_found)}. "
                f"Only standard 20 amino acids are accepted when allow_ambiguous=False."
            )

    # --- Warnings for common issues ---
    ambiguous_in_seq = set(cleaned) & AMBIGUOUS_AMINO_ACIDS
    if ambiguous_in_seq:
        warnings.append(
            f"Sequence contains ambiguous residues: {sorted(ambiguous_in_seq)}. "
            f"These will be treated as unknown (X) by the model."
        )

    x_count = cleaned.count("X")
    if x_count > 0:
        x_pct = x_count / len(cleaned) * 100
        if x_pct > 20:
            raise SequenceValidationError(
                f"Sequence has {x_pct:.0f}% unknown residues (X). "
                f"Too many unknowns will produce unreliable predictions. "
                f"Provide a higher-quality sequence."
            )
        elif x_pct > 5:
            warnings.append(
                f"{x_pct:.1f}% of residues are unknown (X). "
                f"Predictions may be less reliable."
            )

    # --- Check for repetitive sequences ---
    if _is_low_complexity(cleaned):
        warnings.append(
            "Sequence appears to have low complexity (highly repetitive). "
            "Predictions may be less reliable for low-complexity regions."
        )

    return cleaned, warnings


def _looks_like_nucleotide(seq: str) -> bool:
    """Check if a sequence looks like DNA/RNA rather than protein."""
    if len(seq) < 20:
        return False
    # Protein-specific AAs that never appear in DNA/RNA alphabets
    protein_only = set("DEFHIKLMPQRSVWY")
    protein_count = sum(1 for c in seq if c in protein_only)
    protein_ratio = protein_count / len(seq)
    # If sequence has meaningful protein-only characters, it's protein
    if protein_ratio > 0.05:
        return False
    # Check diversity — DNA has ≤5 unique chars (A,T/U,G,C,N)
    unique_chars = set(seq)
    if len(unique_chars) <= 5 and unique_chars <= (DNA_BASES | RNA_BASES):
        # Could still be a low-complexity protein (e.g., poly-A)
        # Require at least 2 of the 4 core bases to call it nucleotide
        core_bases = unique_chars & set("TGCU")
        if len(core_bases) >= 2:
            return True
        # If only 1 core base (e.g., just A), it's ambiguous — treat as protein
        return False
    # High ratio of nucleotide chars, very few protein-specific chars
    dna_chars = sum(1 for c in seq if c in DNA_BASES)
    rna_chars = sum(1 for c in seq if c in RNA_BASES)
    ratio = max(dna_chars, rna_chars) / len(seq)
    return ratio > 0.90


def _is_low_complexity(seq: str, window: int = 20, threshold: float = 0.8) -> bool:
    """Check if sequence has low complexity (e.g., polyA, repeats)."""
    if len(seq) < window:
        return False
    # Check if any single amino acid dominates
    from collections import Counter
    counts = Counter(seq)
    most_common_frac = counts.most_common(1)[0][1] / len(seq)
    if most_common_frac > 0.5:
        return True
    # Check for short repeats
    for repeat_len in range(1, 4):
        repeat = seq[:repeat_len]
        if repeat * (len(seq) // repeat_len) == seq[:repeat_len * (len(seq) // repeat_len)]:
            if len(seq) / repeat_len > 10:
                return True
    return False


def validate_fasta_file(fasta_path: str) -> Path:
    """
    Validate that a FASTA file exists and is readable.

    Returns:
        Path object for the validated file

    Raises:
        SequenceValidationError: if the file is invalid
    """
    path = Path(fasta_path)

    if not path.exists():
        raise SequenceValidationError(
            f"FASTA file not found: {fasta_path}. "
            f"Check the file path and try again."
        )

    if not path.is_file():
        raise SequenceValidationError(
            f"Path is not a file: {fasta_path}."
        )

    if path.stat().st_size == 0:
        raise SequenceValidationError(
            f"FASTA file is empty: {fasta_path}."
        )

    # Check it looks like FASTA (first non-empty line should start with >)
    try:
        with open(path, "r", errors="replace") as f:
            for line in f:
                line = line.strip()
                if line:
                    if not line.startswith(">"):
                        raise SequenceValidationError(
                            f"File does not appear to be in FASTA format: {fasta_path}. "
                            f"FASTA files must start with a header line beginning with '>'."
                        )
                    break
    except UnicodeDecodeError:
        raise SequenceValidationError(
            f"File does not appear to be a text file: {fasta_path}. "
            f"FASTA files must be plain text."
        )

    return path


def validate_checkpoint_path(checkpoint_path: str) -> Path:
    """
    Validate that a model checkpoint file exists.

    Raises:
        SequenceValidationError: if the checkpoint is invalid
    """
    path = Path(checkpoint_path)

    if not path.exists():
        raise SequenceValidationError(
            f"Checkpoint file not found: {checkpoint_path}. "
            f"Check the path and ensure training has completed."
        )

    if not path.is_file():
        raise SequenceValidationError(
            f"Checkpoint path is not a file: {checkpoint_path}."
        )

    if path.suffix not in (".pt", ".pth", ".bin"):
        raise SequenceValidationError(
            f"Unexpected checkpoint format: {path.suffix}. "
            f"Expected .pt, .pth, or .bin file."
        )

    return path


def validate_label_encoder_path(encoder_path: str) -> Path:
    """
    Validate that a label encoder file exists.

    Raises:
        SequenceValidationError: if the encoder file is invalid
    """
    path = Path(encoder_path)

    if not path.exists():
        raise SequenceValidationError(
            f"Label encoder file not found: {encoder_path}. "
            f"Run 'python main.py prepare' first to generate the label encoder."
        )

    if not path.is_file():
        raise SequenceValidationError(
            f"Label encoder path is not a file: {encoder_path}."
        )

    return path
