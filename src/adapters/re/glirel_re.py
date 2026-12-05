"""
src/adapters/re/glirel_re.py
-----------------------------
Relation Extraction using GLiREL in zero-shot mode.

Design choices:
- GLiREL is the only relation extraction mechanism used in the normal pipeline.
- No domain-specific lexical rules or medication/diagnosis lists are used.
- Candidate relations are restricted to entities occurring in the same sentence.
- The target relation taxonomy is supplied at inference time.
- Only the highest-ranked relation for each entity pair is requested (top_k=1).
- GLiREL output endpoints are resolved primarily from token positions, not text,
  which preserves repeated mentions with identical surface forms.
- Bidirectional duplicates (A→rel→B and B→rel→A) are deduplicated by keeping
  only the direction with the highest confidence.

Model:
    jackboyla/glirel-large-v0
"""

from __future__ import annotations

from typing import Iterable

from loguru import logger

from src.domain.ports import REPort
from src.domain.entities.clinical import (
    ClinicalEntity,
    ClinicalRelation,
    RelationType,
)


# ---------------------------------------------------------------------------
# Relation taxonomy used by the cardio-oncology pipeline
# ---------------------------------------------------------------------------

CARDIO_ONCOLOGY_RELATIONS = [
    "causes",
    "treats",
    "indicates",
    "contraindicated for",
    "associated with",
    "reveals",
    "reduces",
    "increases risk of",
]


LABEL_TO_RELATION: dict[str, RelationType] = {
    "causes": RelationType.CAUSES,
    "treats": RelationType.TREATS,
    "indicates": RelationType.INDICATES,
    "contraindicated for": RelationType.CONTRAINDICATED,
    "associated with": RelationType.ASSOCIATED_WITH,
    "reveals": RelationType.REVEALS,
    "reduces": RelationType.REDUCES,
    "increases risk of": RelationType.INCREASES,
}


# ---------------------------------------------------------------------------
# Lazy-loaded shared resources
# ---------------------------------------------------------------------------

_GLIREL_MODEL = None
_SPACY_NLP = None


def _load_model():
    """
    Load GLiREL lazily.

    A small compatibility patch is applied because some GLiREL releases call
    Hugging Face Hub internals with keyword arguments that are no longer
    forwarded by newer versions of huggingface_hub.
    """
    global _GLIREL_MODEL

    if _GLIREL_MODEL is not None:
        return _GLIREL_MODEL

    try:
        from glirel import GLiREL

        # Avoid patching the class repeatedly if the module is reloaded.
        if not getattr(GLiREL, "_cardio_oncology_hf_patch", False):
            original = GLiREL._from_pretrained.__func__

            @classmethod
            def _patched(
                cls,
                *args,
                proxies=None,
                resume_download=False,
                **kwargs,
            ):
                return original(
                    cls,
                    *args,
                    proxies=proxies,
                    resume_download=resume_download,
                    **kwargs,
                )

            GLiREL._from_pretrained = _patched
            GLiREL._cardio_oncology_hf_patch = True

        logger.info("Loading GLiREL: jackboyla/glirel-large-v0")
        _GLIREL_MODEL = GLiREL.from_pretrained(
            "jackboyla/glirel-large-v0"
        )
        logger.info("GLiREL loaded successfully")

    except Exception as exc:
        logger.error(f"GLiREL load failed: {exc}")
        _GLIREL_MODEL = None

    return _GLIREL_MODEL


def _load_spacy():
    """
    Load a lightweight English spaCy pipeline.

    Only tokenisation and sentence segmentation are required. A statistical
    language model such as en_core_web_sm is therefore unnecessary.
    """
    global _SPACY_NLP

    if _SPACY_NLP is None:
        import spacy

        _SPACY_NLP = spacy.blank("en")

        if "sentencizer" not in _SPACY_NLP.pipe_names:
            _SPACY_NLP.add_pipe("sentencizer")

    return _SPACY_NLP


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _joined_text(value) -> str:
    """Convert GLiREL text fields to a normal string."""
    if isinstance(value, (list, tuple)):
        return " ".join(str(part) for part in value)

    return str(value or "")


def _entity_key(entity: ClinicalEntity) -> tuple:
    """Stable entity key based on offsets and type."""
    return (
        entity.start,
        entity.end,
        getattr(entity.entity_type, "value", str(entity.entity_type)),
    )


def _relation_key(relation: ClinicalRelation) -> tuple:
    """Stable directed relation key."""
    return (
        _entity_key(relation.head),
        getattr(
            relation.relation,
            "value",
            str(relation.relation),
        ),
        _entity_key(relation.tail),
    )


def _unique_text_match(
    entities: Iterable[ClinicalEntity],
    text: str,
) -> ClinicalEntity | None:
    """
    Resolve an endpoint by text only when exactly one entity has that text.

    This is only a compatibility fallback for GLiREL versions that do not
    return endpoint positions. It deliberately refuses ambiguous repeated
    mentions.
    """
    candidates = [
        entity
        for entity in entities
        if entity.text == text
    ]

    if len(candidates) == 1:
        return candidates[0]

    return None


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class GLiRELAdapter(REPort):
    """
    Zero-shot GLiREL adapter for clinical relation extraction.

    Relations are extracted sentence by sentence. This reduces the candidate
    space and prevents arbitrary cross-document entity pairs from being
    considered without introducing domain-specific lexical rules.
    """

    def __init__(self, threshold: float = 0.4):
        self.threshold = threshold

    def extract_relations(
        self,
        text: str,
        entities: list[ClinicalEntity],
    ) -> list[ClinicalRelation]:
        """
        Extract relations using GLiREL only.

        If GLiREL is unavailable or inference fails, no relation is fabricated
        by a rule-based fallback; an empty list is returned instead.
        """
        if not text or not entities or len(entities) < 2:
            return []

        model = _load_model()

        if model is None:
            logger.warning(
                "GLiREL unavailable — no relations extracted"
            )
            return []

        try:
            return self._extract_glirel(
                text=text,
                entities=entities,
                model=model,
            )

        except Exception as exc:
            logger.error(
                f"GLiREL extraction error: {exc}"
            )
            return []

    def extract_relations_glirel_only(
        self,
        text: str,
        entities: list[ClinicalEntity],
    ) -> list[ClinicalRelation]:
        """
        Explicit GLiREL-only entry point for evaluation scripts.

        Unlike extract_relations(), this method raises an error when the model
        cannot be loaded so an evaluation cannot silently continue without
        GLiREL.
        """
        if not text or not entities or len(entities) < 2:
            return []

        model = _load_model()

        if model is None:
            raise RuntimeError(
                "GLiREL could not be loaded. "
                "GLiREL-only evaluation cannot continue."
            )

        return self._extract_glirel(
            text=text,
            entities=entities,
            model=model,
        )

    def _extract_glirel(
        self,
        text: str,
        entities: list[ClinicalEntity],
        model,
    ) -> list[ClinicalRelation]:
        """
        Run GLiREL independently for each sentence containing at least two
        token-aligned entities.
        """
        nlp = _load_spacy()
        doc = nlp(text)

        all_relations: list[ClinicalRelation] = []
        seen_relations: set[tuple] = set()

        for sentence in doc.sents:
            sentence_entities = self._entities_in_sentence(
                sentence,
                entities,
            )

            if len(sentence_entities) < 2:
                continue

            sentence_relations = self._extract_sentence_relations(
                sentence=sentence,
                entities=sentence_entities,
                model=model,
            )

            for relation in sentence_relations:
                key = _relation_key(relation)

                if key in seen_relations:
                    continue

                all_relations.append(relation)
                seen_relations.add(key)

        all_relations = self._deduplicate_bidirectional(all_relations)

        logger.info(
            f"GLiREL: {len(all_relations)} relations extracted"
        )

        return all_relations

    @staticmethod
    def _deduplicate_bidirectional(
        relations: list[ClinicalRelation],
    ) -> list[ClinicalRelation]:
        """
        When GLiREL predicts the same relation in both directions
        (A→rel→B and B→rel→A), keep only the direction with higher
        confidence. This eliminates spurious reversed duplicates.
        """
        best: dict[tuple, ClinicalRelation] = {}

        for rel in relations:
            key_fwd = (
                _entity_key(rel.head),
                _entity_key(rel.tail),
                rel.relation.value,
            )
            key_rev = (
                _entity_key(rel.tail),
                _entity_key(rel.head),
                rel.relation.value,
            )

            canonical = min(key_fwd, key_rev)

            existing = best.get(canonical)
            if existing is None or rel.confidence > existing.confidence:
                best[canonical] = rel

        return list(best.values())

    @staticmethod
    def _entities_in_sentence(
        sentence,
        entities: list[ClinicalEntity],
    ) -> list[ClinicalEntity]:
        """
        Return entities fully contained in a sentence.

        Partial sentence/entity intersections are ignored because their offsets
        cannot be represented safely in the local sentence token sequence.
        """
        return [
            entity
            for entity in entities
            if entity.start is not None
            and entity.end is not None
            and entity.start >= sentence.start_char
            and entity.end <= sentence.end_char
        ]

    def _extract_sentence_relations(
        self,
        sentence,
        entities: list[ClinicalEntity],
        model,
    ) -> list[ClinicalRelation]:
        """
        Convert sentence-local character spans to GLiREL token spans, perform
        zero-shot inference, and convert predictions back to ClinicalRelation.
        """
        sentence_tokens = list(sentence)
        tokens = [token.text for token in sentence_tokens]

        ner_spans = []

        # GLiREL prediction positions are resolved against sentence-local token
        # coordinates. The observed public output uses an exclusive end index,
        # while input NER spans use the inclusive final token index.
        output_span_to_entity: dict[
            tuple[int, int],
            ClinicalEntity,
        ] = {}

        for entity in entities:
            token_span = self._char_span_to_sentence_tokens(
                sentence_tokens=sentence_tokens,
                entity=entity,
            )

            if token_span is None:
                logger.debug(
                    "Skipping non-token-aligned RE entity: "
                    f"{entity.text!r} "
                    f"[{entity.start}, {entity.end}]"
                )
                continue

            start_token, end_token_inclusive = token_span

            ner_spans.append([
                start_token,
                end_token_inclusive,
                entity.entity_type.value,
                entity.text,
            ])

            output_span_to_entity[
                (start_token, end_token_inclusive + 1)
            ] = entity

        if len(ner_spans) < 2:
            return []

        raw_relations = model.predict_relations(
            tokens,
            CARDIO_ONCOLOGY_RELATIONS,
            threshold=self.threshold,
            ner=ner_spans,
            top_k=1,
        )

        relations: list[ClinicalRelation] = []
        seen: set[tuple] = set()

        for raw in raw_relations:
            label = str(
                raw.get("label", "")
            ).strip().lower()

            relation_type = LABEL_TO_RELATION.get(label)

            if relation_type is None:
                logger.debug(
                    f"Skipping unknown GLiREL label: {label!r}"
                )
                continue

            head_entity = self._resolve_endpoint(
                raw=raw,
                prefix="head",
                position_map=output_span_to_entity,
                entities=entities,
            )

            tail_entity = self._resolve_endpoint(
                raw=raw,
                prefix="tail",
                position_map=output_span_to_entity,
                entities=entities,
            )

            if head_entity is None or tail_entity is None:
                logger.debug(
                    "Could not resolve GLiREL relation endpoints: "
                    f"{raw}"
                )
                continue

            # Ignore self-relations.
            if _entity_key(head_entity) == _entity_key(tail_entity):
                continue

            score = float(
                raw.get("score", 0.0) or 0.0
            )

            relation = ClinicalRelation(
                head=head_entity,
                relation=relation_type,
                tail=tail_entity,
                confidence=round(score, 3),
                source="glirel",
            )

            key = _relation_key(relation)

            if key in seen:
                continue

            relations.append(relation)
            seen.add(key)

        return relations

    @staticmethod
    def _char_span_to_sentence_tokens(
        sentence_tokens,
        entity: ClinicalEntity,
    ) -> tuple[int, int] | None:
        """
        Convert global character offsets to sentence-local token indices.

        The returned end index is inclusive, matching the NER span format
        passed to GLiREL.
        """
        start_token = None
        end_token = None

        for local_index, token in enumerate(sentence_tokens):
            token_start = token.idx
            token_end = token.idx + len(token.text)

            if token_start == entity.start:
                start_token = local_index

            if token_end == entity.end:
                end_token = local_index

        if start_token is None or end_token is None:
            return None

        if end_token < start_token:
            return None

        return start_token, end_token

    @staticmethod
    def _resolve_endpoint(
        raw: dict,
        prefix: str,
        position_map: dict[
            tuple[int, int],
            ClinicalEntity,
        ],
        entities: list[ClinicalEntity],
    ) -> ClinicalEntity | None:
        """
        Resolve a GLiREL head or tail endpoint.

        Position-based resolution is preferred. Text-based matching is used
        only when the surface form is unique inside the sentence.
        """
        position = raw.get(f"{prefix}_pos")

        if (
            isinstance(position, (list, tuple))
            and len(position) == 2
        ):
            try:
                key = (
                    int(position[0]),
                    int(position[1]),
                )

                entity = position_map.get(key)

                if entity is not None:
                    return entity

            except (TypeError, ValueError):
                pass

        surface_text = _joined_text(
            raw.get(f"{prefix}_text")
        ).strip()

        if not surface_text:
            return None

        return _unique_text_match(
            entities=entities,
            text=surface_text,
        )


def get_glirel_adapter(
    threshold: float = 0.4,
) -> GLiRELAdapter:
    """Convenience factory used by dependency wiring."""
    return GLiRELAdapter(
        threshold=threshold
    )