"""Pydantic models for request/response validation."""

import re
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


VALID_AA = set("ACDEFGHIKLMNPQRSTVWXY")


class PredictionRequest(BaseModel):
    """Input schema for protein function prediction."""

    sequence: str = Field(
        ...,
        min_length=10,
        max_length=10000,
        description="Amino acid sequence (10–1024 residues). "
        "Standard single-letter codes: ACDEFGHIKLMNPQRSTVWY. "
        "FASTA headers and whitespace are automatically stripped.",
    )
    threshold: float = Field(
        default=0.5,
        ge=0.01,
        le=0.99,
        description="Probability threshold for positive predictions.",
    )
    top_k: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Number of top predictions to return.",
    )

    @field_validator("sequence")
    @classmethod
    def clean_and_validate_sequence(cls, v: str) -> str:
        # Strip FASTA header lines
        lines = v.strip().splitlines()
        seq_lines = [l.strip() for l in lines if not l.startswith(">")]
        seq = "".join(seq_lines).upper()
        # Remove whitespace / digits / dashes
        seq = re.sub(r"[\s\d\-]", "", seq)
        if len(seq) < 10:
            raise ValueError("Sequence must be at least 10 amino acids after cleaning.")
        if len(seq) > 10000:
            raise ValueError("Sequence exceeds 10 000 residues.")
        invalid = set(seq) - VALID_AA
        if invalid:
            raise ValueError(
                f"Invalid characters: {', '.join(sorted(invalid))}. "
                "Only standard amino acid letters are accepted (ACDEFGHIKLMNPQRSTVWXY)."
            )
        return seq


class GOPrediction(BaseModel):
    """A single GO term prediction."""

    go_id: str
    name: str = ""
    probability: float
    namespace: str = ""


class PredictionResponse(BaseModel):
    """Output schema for protein function prediction."""

    sequence_length: int
    threshold: float
    num_predicted: int
    predictions: List[str] = Field(description="GO IDs above threshold")
    top_k: List[GOPrediction] = Field(description="Top-K predictions with details")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    num_labels: int = 0
    backbone: str = ""
