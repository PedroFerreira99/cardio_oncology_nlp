"""
adapters/ner/gliner_ner.py
---------------------------
NER using GLiNER-BioMed.

Implements: NERPort
"""

from loguru import logger

from src.domain.ports import NERPort
from src.domain.entities.clinical import ClinicalEntity, EntityType


CARDIO_ONCOLOGY_LABELS = [
    # Diagnoses
    "disease",
    "disorder",
    "cancer",
    "tumor",
    "carcinoma",
    "cardiotoxicity",
    "heart failure",
    "cardiomyopathy",
    "arrhythmia",
    "ventricular dysfunction",

    # Medications
    "medication",
    "drug",
    "chemotherapy agent",
    "antibiotic",
    "anthracycline",
    "beta blocker",
    "ACE inhibitor",

    # Procedures and examinations
    "procedure",
    "diagnostic procedure",
    "echocardiogram",
    "laboratory test",
    "biomarker",
    "ECG",

    # Findings
    "clinical finding",
    "sign",
    "symptom",
    "ejection fraction",
    "LVEF",
    "vital sign",

    # Cancer context
    "cancer type",
    "breast cancer",
    "lymphoma",
    "leukemia",
    "HER2",
    "cancer stage",
]


LABEL_TO_TYPE: dict[str, EntityType] = {
    # Diagnoses
    "disease":                 EntityType.DIAGNOSIS,
    "disorder":                EntityType.DIAGNOSIS,
    "heart failure":           EntityType.DIAGNOSIS,
    "cardiomyopathy":          EntityType.DIAGNOSIS,
    "arrhythmia":              EntityType.DIAGNOSIS,
    "ventricular dysfunction": EntityType.DIAGNOSIS,

    # Cancer context
    "cancer":                  EntityType.CANCER_TYPE,
    "tumor":                   EntityType.CANCER_TYPE,
    "carcinoma":               EntityType.CANCER_TYPE,
    "cancer type":             EntityType.CANCER_TYPE,
    "breast cancer":           EntityType.CANCER_TYPE,
    "lymphoma":                EntityType.CANCER_TYPE,
    "leukemia":                EntityType.CANCER_TYPE,
    "HER2":                    EntityType.CANCER_TYPE,
    "cancer stage":            EntityType.FINDING,

    # Cardiotoxicity
    "cardiotoxicity":          EntityType.CARDIOTOXICITY,

    # Medication
    "medication":              EntityType.MEDICATION,
    "drug":                    EntityType.MEDICATION,
    "chemotherapy agent":      EntityType.MEDICATION,
    "antibiotic":              EntityType.MEDICATION,
    "anthracycline":           EntityType.MEDICATION,
    "beta blocker":            EntityType.MEDICATION,
    "ACE inhibitor":           EntityType.MEDICATION,

    # Procedures
    "procedure":               EntityType.PROCEDURE,

    # Examinations
    "diagnostic procedure":    EntityType.EXAM,
    "echocardiogram":          EntityType.EXAM,
    "laboratory test":         EntityType.EXAM,
    "biomarker":               EntityType.EXAM,
    "ECG":                     EntityType.EXAM,
    "ejection fraction":       EntityType.EXAM,
    "LVEF":                    EntityType.EXAM,

    # Findings
    "clinical finding":        EntityType.FINDING,
    "sign":                    EntityType.FINDING,
    "symptom":                 EntityType.FINDING,
    "vital sign":              EntityType.FINDING,
}


_GLINER_MODEL = None


def _load_model():
    global _GLINER_MODEL

    if _GLINER_MODEL is None:
        from gliner import GLiNER

        for model_name in [
            "Ihor/gliner-biomed-base-v1.0",
            "Ihor/gliner-biomed-small-v1.0",
            "urchade/gliner_medium-v2.1",
        ]:
            try:
                logger.info(
                    f"Loading GLiNER model: {model_name}"
                )

                _GLINER_MODEL = GLiNER.from_pretrained(
                    model_name
                )

                logger.info(
                    f"GLiNER loaded: {model_name}"
                )

                break

            except Exception as exc:
                logger.warning(
                    f"GLiNER model {model_name} failed: {exc}"
                )

    return _GLINER_MODEL


class GLiNERAdapter(NERPort):
    """
    GLiNER-BioMed adapter for zero-shot clinical NER.
    """

    def __init__(
        self,
        labels: list[str] | None = None,
        threshold: float = 0.4,
    ):
        self.labels = labels or CARDIO_ONCOLOGY_LABELS
        self.threshold = threshold

    def extract(
        self,
        text: str,
    ) -> list[ClinicalEntity]:

        try:
            model = _load_model()

            if model is None:
                raise RuntimeError(
                    "GLiNER model could not be loaded"
                )

            predictions = model.predict_entities(
                text,
                self.labels,
                threshold=self.threshold,
            )

            entities = []
            seen = set()

            for pred in predictions:

                ent_label = pred["label"]

                entity_type = LABEL_TO_TYPE.get(
                    ent_label,
                    EntityType.OTHER,
                )

                if entity_type == EntityType.OTHER:
                    continue

                start = pred.get("start")
                end = pred.get("end")

                if start is None or end is None:
                    continue

                start = int(start)
                end = int(end)

                if start < 0:
                    continue

                if end > len(text):
                    continue

                if end <= start:
                    continue

                # Recover entity text directly from the source document.
                ent_text = text[start:end]

                if not ent_text.strip():
                    continue

                conf = round(
                    float(pred["score"]),
                    3,
                )

                # Deduplicate only the same occurrence.
                # Identical text at different positions represents
                # distinct entity mentions.
                key = (
                    start,
                    end,
                    entity_type,
                )

                if key in seen:
                    continue

                seen.add(key)

                entities.append(
                    ClinicalEntity(
                        text=ent_text,
                        entity_type=entity_type,
                        normalized_term=ent_text,
                        confidence=conf,
                        start=start,
                        end=end,
                        source="gliner",
                    )
                )

            logger.info(
                f"GLiNER: {len(entities)} entities extracted"
            )

            return entities

        except Exception as exc:
            logger.error(
                f"GLiNER extraction failed: {exc}"
            )

            return []