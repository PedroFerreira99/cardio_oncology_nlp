"""
domain/ports/__init__.py
-------------------------
Abstract interfaces (Ports) for all infrastructure adapters.

Clean Architecture: The domain defines WHAT it needs.
The adapters define HOW it is done.
To swap a model, implement the interface — the pipeline never changes.
"""

from abc import ABC, abstractmethod
from src.domain.entities.clinical import (
    ClinicalEntity, ClinicalRelation, PHIEntity
)


class AnonymizerPort(ABC):
    """
    Contract for PHI detection and anonymisation.

    Implementations:
        RoBERTaAnonymizer  - obi/deid_roberta_i2b2 (primary)
        RegexAnonymizer    - rule-based baseline
    """

    @abstractmethod
    def anonymize(self, text: str) -> tuple[str, list[PHIEntity]]:
        """Detect and replace PHI in text."""
        ...


class NERPort(ABC):
    """
    Contract for Named Entity Recognition.

    Implementations:
        GLiNERAdapter        - GLiNER-BioMed (primary, 2025)
        BiomedicalNERAdapter - d4data/biomedical-ner-all (comparison)
        RegexNERAdapter      - rule-based baseline
        MedCATAdapter        - MedCAT + UMLS linking (optional)
    """

    @abstractmethod
    def extract(self, text: str) -> list[ClinicalEntity]:
        """Extract clinical named entities from text."""
        ...


class REPort(ABC):
    """
    Contract for Relation Extraction.

    Implementations:
        GLiRELAdapter - GLiREL zero-shot (primary, 2025)
    """

    @abstractmethod
    def extract_relations(
        self,
        text:     str,
        entities: list[ClinicalEntity]
    ) -> list[ClinicalRelation]:
        """Extract semantic relations between entities."""
        ...


class LLMPort(ABC):
    """
    Contract for LLM inference.

    Implementations:
        OllamaAdapter - local Ollama (primary)
    """

    @abstractmethod
    def complete(self, system: str, prompt: str) -> str:
        """Generate a completion given system and user prompts."""
        ...
