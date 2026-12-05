"""
pipeline/nodes/nodes.py
-----------------------
LangGraph nodes for preprocessing, anonymisation, NER, relation extraction,
and optional synthetic case generation. Structured extraction is implemented
in fast_extractor.py.
"""

import re
from loguru import logger
from src.domain.entities.pipeline import PipelineState
from src.domain.ports import AnonymizerPort, NERPort, REPort, LLMPort

def preprocess_node(state: PipelineState) -> PipelineState:
    logger.info("Node 1: Preprocessing")
    text = " ".join(state.raw_text.strip().split())
    sentences = []
    try:
        import spacy
        for model in ["en_core_web_sm", "en_core_web_md", "pt_core_news_sm"]:
            try:
                nlp = spacy.load(model)
                sentences = [s.text.strip() for s in nlp(text).sents if s.text.strip()]
                logger.debug(f"spaCy: {model}")
                break
            except OSError:
                continue
    except Exception:
        pass
    if not sentences:
        sentences = re.split(r'(?<=[.!?])\s+', text)
    state.preprocessed_text = text
    state.sentences = sentences
    logger.info(f"Preprocessing: {len(sentences)} sentences")
    return state


def anonymize_node(state: PipelineState, anonymizer: AnonymizerPort) -> PipelineState:
    logger.info("Node 2: Anonymisation")
    text = state.preprocessed_text or state.raw_text
    try:
        anonymized, phi_found = anonymizer.anonymize(text)
        state.anonymized_text = anonymized
        state.phi_detected = phi_found
    except Exception as e:
        logger.error(f"Anonymisation failed: {e}")
        state.errors.append(f"anonymize_node: {e}")
        state.anonymized_text = text
    return state


def ner_node(state: PipelineState, ner: NERPort) -> PipelineState:
    logger.info("Node 3: NER")
    text = state.anonymized_text or state.preprocessed_text
    try:
        state.ner_entities = ner.extract(text)
        logger.info(f"NER: {len(state.ner_entities)} entities")
    except Exception as e:
        logger.error(f"NER failed: {e}")
        state.errors.append(f"ner_node: {e}")
        state.ner_entities = []
    return state


def re_node(state: PipelineState, re_extractor: REPort) -> PipelineState:
    logger.info("Node 4: Relation Extraction")
    text = state.anonymized_text or state.preprocessed_text
    try:
        state.relations = re_extractor.extract_relations(text, state.ner_entities)
        logger.info(f"RE: {len(state.relations)} relations")
        for r in state.relations[:5]:
            logger.debug(f"  {r.head.text} --[{r.relation.value}]--> {r.tail.text} ({r.confidence:.2f})")
    except Exception as e:
        logger.error(f"RE failed: {e}")
        state.errors.append(f"re_node: {e}")
        state.relations = []
    return state


_SYNTHETIC_SYSTEM = """You are a senior cardio-oncology physician. Generate REALISTIC synthetic clinical cases (300-500 words).
Rules: vary demographics, maintain clinical coherence, use correct medical English, no real names."""


def synthetic_generation_node(state: PipelineState, llm: LLMPort) -> PipelineState:
    if not state.generate_synthetic:
        return state
    logger.info("Node 6: Synthetic generation")
    report = state.structured_report
    parts = ["REFERENCE PROFILE:"]
    if report:
        onco = report.oncology_context
        if onco.cancer_type: parts.append(f"- Cancer: {onco.cancer_type}")
        if onco.chemotherapy_agents: parts.append(f"- Chemo: {', '.join(onco.chemotherapy_agents)}")
        if report.cardiac_function.lvef: parts.append(f"- LVEF: {report.cardiac_function.lvef}%")
        if report.cardiotoxicity_detected: parts.append("- Cardiotoxicity: PRESENT")
    try:
        state.synthetic_case = llm.complete(_SYNTHETIC_SYSTEM, "\n".join(parts) + "\n\nGenerate synthetic report.")
        logger.info(f"Synthetic: {len(state.synthetic_case)} chars")
    except Exception as e:
        logger.error(f"Synthetic generation failed: {e}")
        state.errors.append(f"synthetic_generation_node: {e}")
    return state
