"""
adapters/ner/ensemble_ner.py
-----------------------------
Ensemble NER combining multiple entity-recognition models.

Implements: NERPort
"""

from pathlib import Path

from loguru import logger

from src.domain.ports import NERPort
from src.domain.entities.clinical import ClinicalEntity


class EnsembleNERAdapter(NERPort):
    """
    Ensemble of NER models.

    The ensemble combines predictions from multiple adapters and resolves
    overlapping predictions according to the configured strategy.

    Repeated mentions at different character positions are preserved because
    NER evaluation operates at mention/span level.
    """

    def __init__(
        self,
        adapters: list[NERPort],
        confidence_threshold: float = 0.40,
        overlap_strategy: str = "highest_confidence",
    ):
        """
        Args:
            adapters:
                NER adapters to combine.

            confidence_threshold:
                Minimum confidence required for a prediction.

            overlap_strategy:
                Strategy for overlapping entities of the same type:

                "highest_confidence"
                    Keep the prediction with the highest confidence.

                "union"
                    Keep all predictions.
        """

        if overlap_strategy not in {
            "highest_confidence",
            "union",
        }:
            raise ValueError(
                "overlap_strategy must be "
                "'highest_confidence' or 'union'"
            )

        self.adapters = adapters
        self.threshold = confidence_threshold
        self.strategy = overlap_strategy

    def extract(
        self,
        text: str,
    ) -> list[ClinicalEntity]:
        """
        Run all configured adapters and combine their predictions.
        """

        all_entities: list[ClinicalEntity] = []

        for adapter in self.adapters:
            try:
                entities = adapter.extract(text)

                logger.debug(
                    f"{adapter.__class__.__name__}: "
                    f"{len(entities)} entities"
                )

                all_entities.extend(entities)

            except Exception as exc:
                logger.warning(
                    f"Adapter "
                    f"{adapter.__class__.__name__} "
                    f"failed: {exc}"
                )

        # Apply the ensemble-level confidence threshold.
        all_entities = [
            entity
            for entity in all_entities
            if entity.confidence >= self.threshold
        ]

        merged = self._resolve_overlaps(
            all_entities
        )

        logger.info(
            f"Ensemble NER: "
            f"{len(all_entities)} raw → "
            f"{len(merged)} after merge"
        )

        return merged

    def _resolve_overlaps(
        self,
        entities: list[ClinicalEntity],
    ) -> list[ClinicalEntity]:
        """
        Resolve duplicate and overlapping entity predictions.

        Predictions with character offsets are handled at span level.
        Repeated mentions of the same text at different positions are
        preserved.

        For same-type overlapping predictions, the configured overlap
        strategy is applied.
        """

        if not entities:
            return []

        with_offsets = [
            entity
            for entity in entities
            if (
                entity.start is not None
                and entity.end is not None
            )
        ]

        without_offsets = [
            entity
            for entity in entities
            if (
                entity.start is None
                or entity.end is None
            )
        ]

        # Highest confidence first when predictions start
        # at the same position.
        with_offsets.sort(
            key=lambda entity: (
                entity.start,
                -entity.confidence,
            )
        )

        resolved: list[ClinicalEntity] = []

        for entity in with_offsets:

            # Under union, retain every valid span.
            if self.strategy == "union":
                resolved.append(entity)
                continue

            overlaps = [
                existing
                for existing in resolved
                if (
                    existing.start is not None
                    and existing.end is not None
                    and entity.start < existing.end
                    and entity.end > existing.start
                    and existing.entity_type
                    == entity.entity_type
                )
            ]

            if not overlaps:
                resolved.append(entity)
                continue

            # highest_confidence:
            # compare the new prediction with overlapping
            # predictions of the same internal type.
            best_existing_confidence = max(
                existing.confidence
                for existing in overlaps
            )

            if (
                entity.confidence
                > best_existing_confidence
            ):
                for overlapping in overlaps:
                    resolved.remove(overlapping)

                resolved.append(entity)

        # Predictions without offsets cannot participate in proper
        # span-level matching. Retain them only when an equivalent
        # text/type prediction has not already been produced.
        existing_without_span_keys = {
            (
                entity.text.lower().strip(),
                entity.entity_type,
            )
            for entity in resolved
        }

        for entity in without_offsets:
            key = (
                entity.text.lower().strip(),
                entity.entity_type,
            )

            if key in existing_without_span_keys:
                continue

            resolved.append(entity)
            existing_without_span_keys.add(key)

        # Final duplicate protection for predictions WITH offsets.
        #
        # Crucially, this does not collapse the same expression
        # appearing at different positions in the document.
        seen = set()
        unique = []

        for entity in resolved:

            if (
                entity.start is not None
                and entity.end is not None
            ):
                key = (
                    entity.start,
                    entity.end,
                    entity.entity_type,
                )

            else:
                key = (
                    None,
                    None,
                    entity.text.lower().strip(),
                    entity.entity_type,
                )

            if key in seen:
                continue

            seen.add(key)
            unique.append(entity)

        return unique


def build_best_ensemble() -> EnsembleNERAdapter:
    """
    Build the configured NER ensemble.

    Preference:
      1. Fine-tuned GLiNER + d4data
      2. Zero-shot GLiNER + d4data when the fine-tuned model
         is unavailable.
    """

    from src.adapters.ner.gliner_ner import (
        GLiNERAdapter,
    )

    from src.adapters.ner.biomedical_ner import (
        BiomedicalNERAdapter,
    )

    from src.adapters.ner.finetuned_gliner import (
        FinetunedGLiNERAdapter,
    )

    adapters = []

    # Final model produced by the independent
    # train/validation/test experiment.
    final_finetuned_path = Path(
        "models/gliner-cardio-oncology-final/final"
    )

    # Older development model kept as fallback.
    development_finetuned_path = Path(
        "models/gliner-cardio-oncology/final"
    )

    if final_finetuned_path.exists():

        adapters.append(
            FinetunedGLiNERAdapter(
                model_path=str(
                    final_finetuned_path
                )
            )
        )

        logger.info(
            "Ensemble: final fine-tuned GLiNER included"
        )

    elif development_finetuned_path.exists():

        adapters.append(
            FinetunedGLiNERAdapter(
                model_path=str(
                    development_finetuned_path
                )
            )
        )

        logger.info(
            "Ensemble: development fine-tuned "
            "GLiNER included"
        )

    else:

        adapters.append(
            GLiNERAdapter(
                threshold=0.40
            )
        )

        logger.info(
            "Ensemble: zero-shot GLiNER included"
        )

    adapters.append(
        BiomedicalNERAdapter(
            threshold=0.70
        )
    )

    logger.info(
        "Ensemble: d4data/biomedical-ner-all included"
    )

    return EnsembleNERAdapter(
        adapters=adapters,
        confidence_threshold=0.40,
        overlap_strategy="highest_confidence",
    )