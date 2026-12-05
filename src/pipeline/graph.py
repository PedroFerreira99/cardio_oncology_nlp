"""
pipeline/graph.py
-----------------
LangGraph pipeline com dependency injection.

Nodes:
  1. preprocess   — pré-processamento linguístico
  2. anonymize    — de-identificação PHI
  3. ner          — Named Entity Recognition (GLiNER-BioMed)
  3b. normalize   — normalização UMLS/SNOMED/ICD-10  ← NOVO
  4. re           — Relation Extraction (GLiREL)
  5. structure    — extracção estruturada (regras, <0.1s)
  6. synthetic    — geração sintética (LLM, opcional)
"""

from functools import partial
from loguru import logger
from langgraph.graph import StateGraph, END

from src.domain.entities.pipeline import PipelineState
from src.domain.ports import AnonymizerPort, NERPort, REPort, LLMPort
from src.pipeline.nodes.nodes import (
    preprocess_node, anonymize_node, ner_node,
    re_node, synthetic_generation_node
)
from src.pipeline.nodes.fast_extractor import fast_structured_extraction
from src.pipeline.nodes.normalization_node import normalization_node
from src.pipeline.nodes.translation_node import translation_node


def _wrap(fn, name: str = "") -> callable:
    def wrapper(state_dict: dict) -> dict:
        state   = PipelineState(**state_dict)
        updated = fn(state)
        return updated.model_dump()
    wrapper.__name__ = name or getattr(fn, "__name__", "node")
    return wrapper


def build_pipeline(
    anonymizer: AnonymizerPort,
    ner:        NERPort,
    re:         REPort,
    llm:        LLMPort,
) -> StateGraph:
    graph = StateGraph(dict)

    graph.add_node("translate",  _wrap(translation_node, "translate"))
    graph.add_node("preprocess", _wrap(preprocess_node, "preprocess"))
    graph.add_node("anonymize",  _wrap(partial(anonymize_node, anonymizer=anonymizer), "anonymize"))
    graph.add_node("ner",        _wrap(partial(ner_node, ner=ner), "ner"))
    graph.add_node("normalize",  _wrap(normalization_node, "normalize"))
    graph.add_node("re",         _wrap(partial(re_node, re_extractor=re), "re"))
    graph.add_node("structure",  _wrap(fast_structured_extraction, "structure"))
    graph.add_node("synthetic",  _wrap(partial(synthetic_generation_node, llm=llm), "synthetic"))

    graph.add_edge("translate",  "preprocess")
    graph.add_edge("preprocess", "anonymize")
    graph.add_edge("anonymize",  "ner")
    graph.add_edge("ner",        "normalize")
    graph.add_edge("normalize",  "re")
    graph.add_edge("re",         "structure")

    graph.add_conditional_edges(
        "structure",
        lambda s: "synthetic" if s.get("generate_synthetic") else "end",
        {"synthetic": "synthetic", "end": END}
    )
    graph.add_edge("synthetic", END)

    graph.set_entry_point("translate")
    return graph.compile()


def run_pipeline(
    text:               str,
    patient_id:         str,
    anonymizer:         AnonymizerPort,
    ner:                NERPort,
    re:                 REPort,
    llm:                LLMPort,
    generate_synthetic: bool = False,
    source_language:    str  = None,
) -> dict:
    pipeline = build_pipeline(anonymizer, ner, re, llm)
    initial  = PipelineState(
        raw_text=text, patient_id=patient_id,
        generate_synthetic=generate_synthetic,
        source_language=source_language,
    ).model_dump()

    logger.info(f"Pipeline started: patient={patient_id}")
    result = pipeline.invoke(initial)

    if result.get("errors"):
        logger.warning(f"Pipeline completed with errors: {result['errors']}")
    else:
        logger.success("Pipeline completed successfully")
    return result
