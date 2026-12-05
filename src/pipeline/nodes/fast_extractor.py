"""
pipeline/nodes/fast_extractor.py
----------------------------------
Extracção estruturada baseada em regras — substitui a chamada ao LLM no Node 5.

Usa:
  - Entidades já extraídas pelo NER (GLiNER)
  - Regex para FEVE, biomarcadores, datas
  - Regras clínicas para cardiotoxicidade

Vantagem: <1 segundo vs ~40-80 segundos do LLM.
O LLM fica reservado apenas para geração sintética (Node 6).
"""

import re
from loguru import logger
from src.domain.entities.clinical import (
    StructuredClinicalReport, OncologyContext, CardiacFunction,
    ClinicalEntity, EntityType, Temporality
)
from src.domain.entities.pipeline import PipelineState

# ── Regras de cardiotoxicidade ────────────────────────────────────────────────

CARDIOTOX_TERMS = {
    "cardiotoxicity", "cardiotoxic", "cardiomyopathy",
    "ventricular dysfunction", "heart failure", "cardiac failure",
    "anthracycline-induced", "chemotherapy-induced cardiac",
}

CHEMO_AGENTS = {
    "doxorubicin", "epirubicin", "idarubicin", "mitoxantrone",
    "cyclophosphamide", "trastuzumab", "pertuzumab", "bevacizumab",
    "fluorouracil", "5-fu", "capecitabine", "paclitaxel", "docetaxel",
    "vincristine", "prednisone", "rituximab", "anthracycline",
}

CANCER_TERMS = {
    "breast cancer", "lymphoma", "leukemia", "leukaemia", "sarcoma",
    "carcinoma", "melanoma", "adenocarcinoma", "myeloma", "her2",
    "diffuse large b-cell", "dlbcl", "hodgkin", "non-hodgkin",
}

# ── Regex ─────────────────────────────────────────────────────────────────────

LVEF_PATTERNS = [
    r"LVEF\s*(?:of\s*)?(\d{2,3})\s*%",
    r"EF\s*(?:of\s*)?(\d{2,3})\s*%",
    r"ejection\s+fraction\s+(?:of\s*)?(\d{2,3})\s*%",
    r"FEVE\s*(?:de\s*)?(\d{2,3})\s*%",
    r"fração\s+de\s+ejeção\s+(?:de\s*)?(\d{2,3})\s*%",
    r"(\d{2,3})\s*%\s*(?:\(Simpson|biplane|biplano)",
]

STAGE_PATTERN = r"\bstage\s+(I{1,3}V?[A-C]?|IV[A-C]?)\b|\bestádio\s+(I{1,3}V?[A-C]?|IV[A-C]?)\b"

BIOMARKER_PATTERNS = [
    (r"Troponin\s*I\s*(?:\(hs\))?\s*:\s*([\d\.]+)\s*(ng/L|ng/mL|µg/L)", "Troponin I"),
    (r"NT-proBNP\s*:\s*([\d\.]+)\s*(pg/mL|ng/L)",                        "NT-proBNP"),
    (r"BNP\s*:\s*([\d\.]+)\s*(pg/mL|ng/L)",                              "BNP"),
    (r"CK-MB\s*:\s*([\d\.]+)\s*(ng/mL|U/L|µg/L)",                       "CK-MB"),
    (r"Troponin\s*T\s*(?:\(hs\))?\s*:\s*([\d\.]+)\s*(ng/L|ng/mL)",      "Troponin T"),
]

DATE_PATTERN = r"\b(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{4}|\d{4}[\/\-]\d{2}[\/\-]\d{2})\b"

REPORT_TYPE_KEYWORDS = {
    "echocardiogram|echocardiography|ecocardiograma": "echocardiogram",
    "discharge|alta hospitalar|nota de alta":         "discharge_summary",
    "laboratory|análises|blood test|hemograma":       "laboratory",
    "consultation|consulta|follow-up|seguimento":     "clinical_note",
    "electrocardiogram|ecg|eletrocardiograma":        "ecg",
}


def _extract_lvef(text: str) -> tuple[float | None, str | None]:
    for pattern in LVEF_PATTERNS:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            val = float(m.group(1))
            if 10 <= val <= 100:
                return val, f"{int(val)}%"
    return None, None


def _extract_biomarkers(text: str) -> list[str]:
    results = []
    for pattern, name in BIOMARKER_PATTERNS:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            results.append(f"{name}: {m.group(1)} {m.group(2)}")
    return results


def _extract_date(text: str) -> str | None:
    m = re.search(DATE_PATTERN, text)
    return m.group(1) if m else None


def _extract_report_type(text: str) -> str:
    text_lower = text.lower()
    for keywords, rtype in REPORT_TYPE_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords.split("|")):
            return rtype
    return "clinical_note"


def _extract_stage(text: str) -> str | None:
    m = re.search(STAGE_PATTERN, text, re.IGNORECASE)
    if m:
        return (m.group(1) or m.group(2)).upper()
    return None


def _extract_ecg(text: str) -> str | None:
    patterns = [
        r"ECG\s*:\s*([^\.]{10,100})",
        r"electrocardiogram\s*(?:shows?|reveals?)\s*([^\.]{10,100})",
        r"Sinus\s+rhythm[^\.]*",
    ]
    for p in patterns:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            return m.group(0).strip()[:200]
    return None


def _detect_cardiotoxicity(
    text: str,
    lvef: float | None,
    entities: list[ClinicalEntity],
) -> tuple[bool, str | None]:
    """
    Detecta cardiotoxicidade com base em:
    1. FEVE < 53%
    2. Queda de FEVE > 10pp (se mencionada no texto)
    3. Termos explícitos de cardiotoxicidade no texto
    4. Entidades de cardiotoxicidade extraídas pelo NER
    """
    reasons = []

    # 1. FEVE actual < 53%
    if lvef is not None and lvef < 53:
        reasons.append(f"LVEF {lvef}% < 53%")

    # 2. Queda > 10pp mencionada
    drop_pattern = r"(?:drop|reduction|decrease|reduced|fell|fallen)\s+(?:of\s+)?(?:more\s+than\s+)?(\d+)\s*(?:percentage\s+points?|pp|%\s+points?)"
    m = re.search(drop_pattern, text, re.IGNORECASE)
    if m and int(m.group(1)) >= 10:
        reasons.append(f"LVEF drop >{m.group(1)} percentage points")

    # Also check "from X% to Y%"
    from_to = re.search(r"from\s+(\d+)\s*%\s*to\s+(\d+)\s*%", text, re.IGNORECASE)
    if from_to:
        prev, curr = float(from_to.group(1)), float(from_to.group(2))
        if prev - curr >= 10:
            reasons.append(f"LVEF dropped {prev-curr:.0f}pp (from {prev}% to {curr}%)")

    # 3. Explicit cardiotox terms
    text_lower = text.lower()
    for term in CARDIOTOX_TERMS:
        if term in text_lower:
            reasons.append(f"Text mentions: {term}")
            break

    # 4. NER entities
    for ent in entities:
        if ent.entity_type == EntityType.CARDIOTOXICITY:
            reasons.append(f"NER detected: {ent.text}")
            break

    detected = len(reasons) > 0
    details  = "; ".join(reasons) if reasons else None
    return detected, details


def fast_structured_extraction(state: PipelineState) -> PipelineState:
    """
    Node 5 — Extracção estruturada sem LLM.
    Usa regex + entidades NER. Tempo: <1 segundo.
    """
    logger.info("Node 5: Extracção estruturada (regras)")
    text     = state.anonymized_text or state.preprocessed_text or ""
    entities = state.ner_entities or []

    # ── FEVE ──────────────────────────────────────────────────────────────────
    lvef, lvef_text = _extract_lvef(text)

    # ── Biomarcadores ─────────────────────────────────────────────────────────
    biomarkers = _extract_biomarkers(text)

    # ── ECG ───────────────────────────────────────────────────────────────────
    ecg_findings = _extract_ecg(text)

    # ── Medicamentos de quimioterapia (NER + regex) ───────────────────────────
    chemo_agents = []
    seen_chemo   = set()
    for ent in entities:
        if ent.entity_type == EntityType.MEDICATION:
            name = ent.text.lower().strip()
            if any(agent in name for agent in CHEMO_AGENTS) and name not in seen_chemo:
                chemo_agents.append(ent.text)
                seen_chemo.add(name)

    # ── Tipo de cancro (NER + regex) ──────────────────────────────────────────
    cancer_type = None
    for ent in entities:
        if ent.entity_type == EntityType.CANCER_TYPE:
            cancer_type = ent.text
            break
    if not cancer_type:
        text_lower = text.lower()
        for term in CANCER_TERMS:
            if term in text_lower:
                idx = text_lower.find(term)
                cancer_type = text[idx:idx+len(term)]
                break

    # ── Estadio ───────────────────────────────────────────────────────────────
    cancer_stage = _extract_stage(text)

    # ── Data e tipo de relatório ──────────────────────────────────────────────
    report_date = _extract_date(text)
    report_type = _extract_report_type(text)

    # ── Cardiotoxicidade ──────────────────────────────────────────────────────
    cardiotox, cardiotox_details = _detect_cardiotoxicity(text, lvef, entities)

    # ── Monta o relatório estruturado ─────────────────────────────────────────
    report = StructuredClinicalReport(
        patient_id=state.patient_id,
        report_date=report_date,
        report_type=report_type,
        oncology_context=OncologyContext(
            cancer_type=cancer_type,
            cancer_stage=cancer_stage,
            chemotherapy_agents=chemo_agents,
            radiotherapy=None,
            treatment_line=None,
        ),
        cardiac_function=CardiacFunction(
            lvef=lvef,
            lvef_text=lvef_text,
            ecg_findings=ecg_findings,
            echo_findings=None,
            cardiac_biomarkers=biomarkers,
        ),
        entities=entities,
        relations=state.relations,
        cardiotoxicity_detected=cardiotox,
        cardiotoxicity_details=cardiotox_details,
        raw_text_length=len(text),
        anonymized=bool(state.anonymized_text),
        extraction_model="rules+ner",
    )

    state.structured_report = report
    logger.info(
        f"Extracção rápida: FEVE={lvef}%, cardiotox={cardiotox}, "
        f"cancro={cancer_type}, quimio={chemo_agents}, "
        f"biomarcadores={len(biomarkers)}"
    )
    return state
