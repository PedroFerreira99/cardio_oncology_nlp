"""
domain/entities/clinical.py
----------------------------
Core domain entities — pure Pydantic models with no external dependencies.
These are the "truth" of the system. Nothing else defines what a clinical
entity or relation is — this file does.

Clean Architecture: Domain layer has zero dependencies on infrastructure.
"""

from __future__ import annotations
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────
# Enumerations
# ─────────────────────────────────────────────────────

class EntityType(str, Enum):
    DIAGNOSIS        = "diagnóstico"
    MEDICATION       = "medicamento"
    PROCEDURE        = "procedimento"
    EXAM             = "exame"
    FINDING          = "achado_clinico"
    CARDIOTOXICITY   = "cardiotoxicidade"
    CANCER_TYPE      = "tipo_cancro"
    OTHER            = "outro"


class RelationType(str, Enum):
    """
    Relation types relevant to cardio-oncology.
    Based on standard biomedical RE ontologies (BioRED, n2c2).
    """
    CAUSES           = "CAUSES"           # drug → causes → adverse_event
    TREATS           = "TREATS"           # drug → treats → disease
    INDICATES        = "INDICATES"        # finding → indicates → diagnosis
    CONTRAINDICATED  = "CONTRAINDICATED"  # drug → contraindicated → condition
    ASSOCIATED_WITH  = "ASSOCIATED_WITH"  # entity → associated_with → entity
    ADMINISTERED_TO  = "ADMINISTERED_TO"  # drug → administered_to → patient
    REVEALS          = "REVEALS"          # exam → reveals → finding
    REDUCES          = "REDUCES"          # drug → reduces → biomarker
    INCREASES        = "INCREASES"        # condition → increases → risk


class Severity(str, Enum):
    MILD     = "leve"
    MODERATE = "moderado"
    SEVERE   = "grave"
    UNKNOWN  = "desconhecido"


class Temporality(str, Enum):
    CURRENT  = "atual"
    PAST     = "passado"
    PLANNED  = "planeado"
    UNKNOWN  = "desconhecido"


# ─────────────────────────────────────────────────────
# Core entities
# ─────────────────────────────────────────────────────

class ClinicalEntity(BaseModel):
    """A named entity extracted from clinical text."""
    text:             str
    entity_type:      EntityType
    normalized_term:  Optional[str]  = None
    umls_cui:         Optional[str]  = None
    snomed_id:        Optional[str]  = None
    temporality:      Temporality    = Temporality.UNKNOWN
    severity:         Optional[Severity] = None
    negated:          bool           = False
    confidence:       float          = Field(0.0, ge=0.0, le=1.0)
    start:            Optional[int]  = None
    end:              Optional[int]  = None
    source:           Optional[str]  = None  # "gliner", "regex", etc.


class ClinicalRelation(BaseModel):
    """
    A semantic relation between two clinical entities.
    Extracted by the RE component (GLiREL).

    Example:
        head: "doxorubicin" (MEDICATION)
        relation: CAUSES
        tail: "cardiotoxicity" (CARDIOTOXICITY)
        confidence: 0.87
    """
    head:          ClinicalEntity
    relation:      RelationType
    tail:          ClinicalEntity
    confidence:    float          = Field(0.0, ge=0.0, le=1.0)
    source:        Optional[str]  = None  # "glirel", "rule", etc.
    sentence:      Optional[str]  = None  # original sentence context


class PHIEntity(BaseModel):
    """A detected PHI (Protected Health Information) entity."""
    original:     str
    replacement:  str
    phi_type:     str   # "NAME", "DATE", "AGE", "ID", "CONTACT"
    score:        float = 1.0


class CardiacFunction(BaseModel):
    lvef:              Optional[float] = None
    lvef_text:         Optional[str]   = None
    ecg_findings:      Optional[str]   = None
    echo_findings:     Optional[str]   = None
    cardiac_biomarkers: list[str]      = Field(default_factory=list)


class OncologyContext(BaseModel):
    cancer_type:          Optional[str]  = None
    cancer_stage:         Optional[str]  = None
    chemotherapy_agents:  list[str]      = Field(default_factory=list)
    radiotherapy:         Optional[bool] = None
    treatment_line:       Optional[str]  = None


class StructuredClinicalReport(BaseModel):
    """
    Final structured output of the pipeline.
    Ready for tabular export (CSV/Excel) or database persistence.
    """
    patient_id:              str
    report_date:             Optional[str]  = None
    report_type:             Optional[str]  = None
    oncology_context:        OncologyContext     = Field(default_factory=OncologyContext)
    cardiac_function:        CardiacFunction     = Field(default_factory=CardiacFunction)
    entities:                list[ClinicalEntity]    = Field(default_factory=list)
    relations:               list[ClinicalRelation]  = Field(default_factory=list)
    cardiotoxicity_detected: bool           = False
    cardiotoxicity_details:  Optional[str]  = None
    raw_text_length:         int            = 0
    anonymized:              bool           = False
    extraction_model:        Optional[str]  = None

    def to_tabular_row(self) -> dict:
        """
        Converts report to a flat dict for CSV/Excel export.
        One row per patient report.
        """
        return {
            "patient_id":            self.patient_id,
            "report_date":           self.report_date,
            "report_type":           self.report_type,
            "cancer_type":           self.oncology_context.cancer_type,
            "cancer_stage":          self.oncology_context.cancer_stage,
            "chemotherapy_agents":   ", ".join(self.oncology_context.chemotherapy_agents),
            "radiotherapy":          self.oncology_context.radiotherapy,
            "treatment_line":        self.oncology_context.treatment_line,
            "lvef":                  self.cardiac_function.lvef,
            "ecg_findings":          self.cardiac_function.ecg_findings,
            "cardiac_biomarkers":    ", ".join(self.cardiac_function.cardiac_biomarkers),
            "cardiotoxicity":        self.cardiotoxicity_detected,
            "cardiotoxicity_details":self.cardiotoxicity_details,
            "n_entities":            len(self.entities),
            "n_relations":           len(self.relations),
            "medications":           ", ".join(e.text for e in self.entities if e.entity_type == EntityType.MEDICATION),
            "diagnoses":             ", ".join(e.text for e in self.entities if e.entity_type == EntityType.DIAGNOSIS),
            "anonymized":            self.anonymized,
            "extraction_model":      self.extraction_model,
        }
