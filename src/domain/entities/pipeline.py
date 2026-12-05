"""
domain/entities/pipeline.py
----------------------------
Shared state passed between all LangGraph nodes.
"""

from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, Field
from src.domain.entities.clinical import (
    StructuredClinicalReport, ClinicalEntity,
    ClinicalRelation, PHIEntity
)


class PipelineState(BaseModel):
    """
    Immutable-ish state shared across all pipeline nodes.
    Each node receives this, updates relevant fields, returns updated copy.
    """
    # Input
    raw_text:             str
    patient_id:           str
    generate_synthetic:   bool = False

    # Tradução PT→EN
    source_language:        Optional[str] = None
    original_language_text: Optional[str] = None
    was_translated:         bool          = False

    # Node 1: Preprocessor
    preprocessed_text:    Optional[str]       = None
    sentences:            list[str]           = Field(default_factory=list)

    # Node 2: Anonymizer
    anonymized_text:      Optional[str]       = None
    phi_detected:         list[PHIEntity]     = Field(default_factory=list)

    # Node 3: NER
    ner_entities:         list[ClinicalEntity]= Field(default_factory=list)

    # Node 4: RE
    relations:            list[ClinicalRelation] = Field(default_factory=list)

    # Node 5: Structured extraction
    structured_report:    Optional[StructuredClinicalReport] = None

    # Node 6: Synthetic generation
    synthetic_case:       Optional[str]       = None

    # Control
    errors:               list[str]           = Field(default_factory=list)
    ner_approach:         str                 = "auto"
    use_deid_model:       bool                = True
