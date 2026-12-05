"""
adapters/ner/biomedical_ner.py
--------------------------------
NER using d4data/biomedical-ner-all Transformer.
Kept for comparison with GLiNER in thesis evaluation.

Implements: NERPort
"""

import re
from loguru import logger

from src.domain.ports import NERPort
from src.domain.entities.clinical import ClinicalEntity, EntityType


LABEL_MAP = {
    "Disease_disorder":       EntityType.DIAGNOSIS,

    "Medication":             EntityType.MEDICATION,

    "Therapeutic_procedure":  EntityType.PROCEDURE,

    "Diagnostic_procedure":   EntityType.EXAM,
    "Lab_value":              EntityType.EXAM,

    "Sign_symptom":           EntityType.FINDING,
    "Biological_attribute":   EntityType.FINDING,
    "Biological_structure":   EntityType.FINDING,
    "Detailed_description":   EntityType.FINDING,
    "Clinical_event":         EntityType.FINDING,
    "Severity":               EntityType.FINDING,
    "Outcome":                EntityType.FINDING,
}


FRAGMENT_WORDS = {
    "do", "en", "al", "is", "of", "in", "on", "at", "to",
    "an", "or", "be", "by", "as", "he", "it", "we", "up",
}


_PIPELINE = None


def _is_valid(word: str) -> bool:
    clean = (
        word
        .replace("▁", "")
        .replace("Ġ", "")
        .replace("##", "")
        .strip()
    )

    if len(clean) < 3:
        return False

    if not clean[0].isalpha():
        return False

    if clean.lower() in FRAGMENT_WORDS:
        return False

    return True


def _load():
    global _PIPELINE

    if _PIPELINE is None:
        from transformers import pipeline

        logger.info("Loading d4data/biomedical-ner-all...")

        _PIPELINE = pipeline(
            "token-classification",
            model="d4data/biomedical-ner-all",
            aggregation_strategy="average",
        )

    return _PIPELINE


def _iter_sentences(text: str):
    """
    Yield sentence-like text segments together with their exact character
    offset in the original document.

    Unlike re.split(), this preserves the original document positions and
    therefore avoids accumulating offset errors caused by removed whitespace.
    """

    pattern = re.compile(
        r"[^.!?\n]+(?:[.!?]+(?=\s|$)|\n+|$)",
        flags=re.MULTILINE,
    )

    for match in pattern.finditer(text):
        sentence = match.group(0)

        if sentence.strip():
            yield sentence, match.start()


class BiomedicalNERAdapter(NERPort):
    """
    d4data/biomedical-ner-all adapter.

    Trained on multiple biomedical corpora and retained in the project
    as a comparison model for the GLiNER-based approaches.
    """

    def __init__(self, threshold: float = 0.70):
        self.threshold = threshold

    def extract(self, text: str) -> list[ClinicalEntity]:
        pipe = _load()

        entities = []
        seen = set()

        for sentence, sentence_start in _iter_sentences(text):

            try:
                results = pipe(sentence)

            except Exception as exc:
                logger.warning(
                    f"BiomedicalNER failed on sentence at "
                    f"{sentence_start}: {exc}"
                )
                continue

            for result in results:

                score = float(result["score"])

                if score < self.threshold:
                    continue

                label = result.get("entity_group", "")
                entity_type = LABEL_MAP.get(
                    label,
                    EntityType.OTHER,
                )

                if entity_type == EntityType.OTHER:
                    continue

                relative_start = int(result["start"])
                relative_end = int(result["end"])

                absolute_start = sentence_start + relative_start
                absolute_end = sentence_start + relative_end

                if absolute_start < 0:
                    continue

                if absolute_end > len(text):
                    continue

                if absolute_end <= absolute_start:
                    continue

                # Recover the text directly from the original document.
                # This guarantees consistency between the reported span
                # and the actual source text.
                entity_text = text[
                    absolute_start:absolute_end
                ]

                if not _is_valid(entity_text):
                    continue

                # Deduplicate only the same occurrence.
                # Repeated mentions of the same expression at different
                # positions must remain separate NER entities.
                key = (
                    absolute_start,
                    absolute_end,
                    entity_type,
                )

                if key in seen:
                    continue

                seen.add(key)

                entities.append(
                    ClinicalEntity(
                        text=entity_text,
                        entity_type=entity_type,
                        normalized_term=entity_text,
                        confidence=round(score, 3),
                        start=absolute_start,
                        end=absolute_end,
                        source="biomedical-ner",
                    )
                )

        logger.info(
            f"BiomedicalNER: {len(entities)} entities"
        )

        return entities