"""
adapters/ner/finetuned_gliner.py
---------------------------------
NER adapter that loads the GLiNER model fine-tuned on MACCROBAT.

Implements: NERPort
"""

import os
from pathlib import Path

from loguru import logger

from src.domain.ports import NERPort
from src.domain.entities.clinical import ClinicalEntity, EntityType
from src.adapters.ner.gliner_ner import (
    LABEL_TO_TYPE,
    CARDIO_ONCOLOGY_LABELS,
)


FINETUNED_LABELS = [
    "disease or disorder",
    "clinical sign or symptom",
    "medication or drug",
    "therapeutic procedure",
    "diagnostic procedure",
    "laboratory value or biomarker",
    "biological attribute or finding",
    "clinical event or finding",
    "severity or grade",
    "clinical description",
]


FINETUNED_LABEL_TO_TYPE = {
    "disease or disorder":
        EntityType.DIAGNOSIS,

    "clinical sign or symptom":
        EntityType.FINDING,

    "medication or drug":
        EntityType.MEDICATION,

    "therapeutic procedure":
        EntityType.PROCEDURE,

    "diagnostic procedure":
        EntityType.EXAM,

    "laboratory value or biomarker":
        EntityType.EXAM,

    "biological attribute or finding":
        EntityType.FINDING,

    "clinical event or finding":
        EntityType.FINDING,

    "severity or grade":
        EntityType.FINDING,

    "clinical description":
        EntityType.FINDING,
}


_FINETUNED_MODEL = None
_FINETUNED_MODEL_PATH = None

_DEFAULT_MODEL_PATH = (
    "models/gliner-cardio-oncology/final"
)


def _load_finetuned_model(
    model_path: str,
):
    global _FINETUNED_MODEL
    global _FINETUNED_MODEL_PATH

    path = Path(model_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Modelo fine-tuned não encontrado em: {path}\n"
            "Corre primeiro: "
            "python -m training.finetune_gliner "
            "--data data/maccrobat"
        )

    resolved_path = str(path.resolve())

    # Reload only if a different fine-tuned model is requested.
    if (
        _FINETUNED_MODEL is None
        or _FINETUNED_MODEL_PATH != resolved_path
    ):
        from gliner import GLiNER

        logger.info(
            f"A carregar GLiNER fine-tuned: {path}"
        )

        _FINETUNED_MODEL = (
            GLiNER.from_pretrained(
                str(path)
            )
        )

        _FINETUNED_MODEL_PATH = resolved_path

        logger.info(
            "GLiNER fine-tuned carregado com sucesso"
        )

    return _FINETUNED_MODEL


class FinetunedGLiNERAdapter(NERPort):
    """
    GLiNER-BioMed fine-tuned on MACCROBAT.
    """

    def __init__(
        self,
        model_path: str | None = None,
        threshold: float = 0.4,
    ):
        self.model_path = (
            model_path
            or os.getenv(
                "GLINER_FINETUNED_PATH",
                _DEFAULT_MODEL_PATH,
            )
        )

        self.threshold = threshold

    def extract(
        self,
        text: str,
    ) -> list[ClinicalEntity]:

        try:
            model = _load_finetuned_model(
                self.model_path
            )

            # Preserve the configuration already used
            # during development: fine-tuned labels plus
            # the cardio-oncology zero-shot labels.
            labels = (
                FINETUNED_LABELS
                + [
                    label
                    for label
                    in CARDIO_ONCOLOGY_LABELS
                    if label
                    not in FINETUNED_LABELS
                ]
            )

            predictions = (
                model.predict_entities(
                    text,
                    labels,
                    threshold=self.threshold,
                )
            )

            entities = []
            seen = set()

            for pred in predictions:

                ent_label = pred["label"]

                entity_type = (
                    FINETUNED_LABEL_TO_TYPE.get(
                        ent_label
                    )
                    or LABEL_TO_TYPE.get(
                        ent_label,
                        EntityType.OTHER,
                    )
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

                # Recover exactly the characters represented
                # by the prediction offsets.
                ent_text = text[start:end]

                if not ent_text.strip():
                    continue

                confidence = round(
                    float(pred["score"]),
                    3,
                )

                # A repeated expression at another position
                # is a different NER mention and must remain.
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
                        confidence=confidence,
                        start=start,
                        end=end,
                        source="gliner-finetuned",
                    )
                )

            logger.info(
                f"GLiNER fine-tuned: "
                f"{len(entities)} entities"
            )

            return entities

        except FileNotFoundError as exc:
            logger.error(str(exc))

            from src.adapters.ner.gliner_ner import (
                GLiNERAdapter,
            )

            logger.warning(
                "Fallback para GLiNER zero-shot"
            )

            return GLiNERAdapter(
                threshold=self.threshold
            ).extract(text)

        except Exception as exc:
            logger.error(
                f"GLiNER fine-tuned error: {exc}"
            )
            return []