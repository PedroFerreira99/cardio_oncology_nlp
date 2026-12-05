"""
pipeline/nodes/normalization_node.py
-------------------------------------
Node de normalização — enriquece as entidades extraídas com códigos
de ontologias médicas (UMLS CUI, SNOMED CT, ICD-10, ATC).

Este node corre APÓS o NER e ANTES da extracção estruturada.
Adiciona interoperabilidade e rigor científico ao output.
"""

from loguru import logger
from src.domain.entities.pipeline import PipelineState
from src.adapters.normalizers.clinical_normalizer import get_normalizer


def normalization_node(state: PipelineState) -> PipelineState:
    """
    Normaliza as entidades NER para ontologias médicas standard.
    """
    logger.info("Node 3b: Normalização (UMLS/SNOMED/ICD-10)")
    entities = state.ner_entities or []

    if not entities:
        return state

    normalizer = get_normalizer()
    state.ner_entities = normalizer.normalize_all(entities)

    mapped = sum(1 for e in state.ner_entities if e.umls_cui)
    logger.info(f"Normalização: {mapped}/{len(entities)} entidades com código de ontologia")
    return state
