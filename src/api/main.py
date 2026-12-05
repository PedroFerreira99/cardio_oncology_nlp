"""
api/main.py
-----------
FastAPI REST API for the cardio-oncology NLP pipeline.

Features:
  - Model pre-loading at startup (no cold-start delay)
  - Clinical entity normalization (UMLS/SNOMED/ICD-10)
  - FHIR R4 export (interoperability)
  - Audit logging (AI Act Art. 12 compliance)
"""

import time
import uuid
import pandas as pd
from io import StringIO
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
from loguru import logger

from src.adapters.anonymizers.roberta_anonymizer import RoBERTaAnonymizer
from src.adapters.ner.gliner_ner import GLiNERAdapter
from src.adapters.ner.biomedical_ner import BiomedicalNERAdapter
from src.adapters.ner.regex_ner import RegexNERAdapter
from src.adapters.re.glirel_re import GLiRELAdapter
from src.adapters.llm.ollama_adapter import OllamaAdapter
from src.adapters.fhir.fhir_exporter import get_fhir_exporter
from src.adapters.audit.audit_logger import get_audit_logger
from src.pipeline.graph import run_pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 50)
    logger.info("CardioNLP API — A carregar modelos...")
    logger.info("=" * 50)

    loaders = [
        ("RoBERTa i2b2 (de-id)", "src.adapters.anonymizers.roberta_anonymizer", "_load_model"),
        ("GLiNER-BioMed (NER)",  "src.adapters.ner.gliner_ner",                 "_load_model"),
        ("GLiNER fine-tuned",    "src.adapters.ner.finetuned_gliner",           "_load_finetuned_model"),
        ("GLiREL (RE)",          "src.adapters.re.glirel_re",                   "_load_model"),
        ("d4data (ensemble)",    "src.adapters.ner.biomedical_ner",             "_load"),
        ("Opus-MT PT→EN",        "src.adapters.translation.translator",         "_load_translator"),
    ]
    for i, (name, module, func) in enumerate(loaders, 1):
        try:
            logger.info(f"[{i}/{len(loaders)}] A carregar {name}...")
            mod = __import__(module, fromlist=[func])
            getattr(mod, func)()
            logger.info(f"[{i}/{len(loaders)}] {name} carregado ✓")
        except Exception as e:
            logger.warning(f"[{i}/{len(loaders)}] {name} falhou (continuando): {e}")

    logger.info("=" * 50)
    logger.info("Todos os modelos carregados — API pronta!")
    logger.info("=" * 50)
    yield
    logger.info("CardioNLP API a terminar...")


app = FastAPI(
    title="Cardio-Oncology NLP API",
    description="Extraction, anonymisation, NER, RE, normalization, FHIR export and audit",
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8080", "http://localhost:5173",
        "http://localhost:3000", "http://127.0.0.1:8080",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_anonymizer = RoBERTaAnonymizer()
_ner_gliner  = GLiNERAdapter()
_ner_biomed  = BiomedicalNERAdapter()
_ner_regex   = RegexNERAdapter()
_re          = GLiRELAdapter()
_llm         = OllamaAdapter()
_fhir        = get_fhir_exporter()
_audit       = get_audit_logger()

NER_ADAPTERS = {"gliner": _ner_gliner, "transformer": _ner_biomed, "regex": _ner_regex}


def _get_ner(approach: str):
    """Resolve NER adapter by name. Ensemble is built on demand."""
    if approach == "ensemble":
        from src.adapters.ner.ensemble_ner import build_best_ensemble
        return build_best_ensemble()
    return NER_ADAPTERS.get(approach, _ner_gliner)


class ProcessRequest(BaseModel):
    text:               str
    patient_id:         str  = Field(default_factory=lambda: f"PAT-{uuid.uuid4().hex[:8].upper()}")
    ner_approach:       str  = "ensemble"
    generate_synthetic: bool = False
    source_language:    str | None = None


class ProcessResponse(BaseModel):
    patient_id:          str
    structured_report:   dict
    phi_detected_count:  int
    entities_count:      int
    relations_count:     int
    anonymized_text:     str | None = None
    synthetic_case:      str | None = None
    audit_id:            str | None = None
    was_translated:      bool = False
    errors:              list[str]


class SyntheticRequest(BaseModel):
    report_type: str = "consulta"
    complexity:  str = "moderado"


class FHIRRequest(BaseModel):
    text:         str
    patient_id:   str = Field(default_factory=lambda: f"PAT-{uuid.uuid4().hex[:8].upper()}")
    ner_approach: str = "ensemble"


def _run_and_audit(text: str, patient_id: str, ner, generate_synthetic: bool, models: dict, source_language: str = None):
    t0 = time.time()
    state = run_pipeline(
        text=text, patient_id=patient_id,
        anonymizer=_anonymizer, ner=ner, re=_re, llm=_llm,
        generate_synthetic=generate_synthetic,
        source_language=source_language,
    )
    elapsed = time.time() - t0
    report = state.get("structured_report", {})
    entities = state.get("ner_entities", [])
    avg_conf = (
        sum((e.get("confidence", 0) if isinstance(e, dict) else e.confidence) for e in entities) / len(entities)
        if entities else 0.0
    )
    audit_id = _audit.log_analysis(
        patient_id=patient_id, models_used=models,
        phi_removed=len(state.get("phi_detected", [])),
        entities_extracted=len(entities),
        relations_extracted=len(state.get("relations", [])),
        cardiotoxicity=report.get("cardiotoxicity_detected", False) if report else False,
        avg_confidence=avg_conf, processing_time_s=elapsed,
    )
    return state, audit_id


@app.get("/health")
def health():
    return {"status": "ok", "version": "3.0.0"}


@app.post("/generate/synthetic")
def generate_synthetic(request: SyntheticRequest):
    """
    Gera um relatório clínico sintético para fins pedagógicos/investigação.

    O relatório é gerado em duas partes separadas pelo marcador ===CONCLUSION===:
      - Parte 1 (caso): dados do doente, história, sintomas, exames
      - Parte 2 (conclusão): conclusão clínica e plano/recomendações

    Isto permite à interface esconder a conclusão como "solução de referência",
    para que a pessoa raciocine primeiro sobre o caso (uso pedagógico).
    A conclusão é conteúdo gerado por IA, não constitui verdade clínica absoluta.
    """
    complexity_map = {
        "simples":  "simple case, one medication, stable LVEF above 55%, no cardiotoxicity",
        "moderado": "moderate case, anthracycline chemotherapy, mild LVEF reduction to 50-55%",
        "complexo": "complex case, LVEF drop below 50%, confirmed cardiotoxicity, multiple medications",
    }
    type_map = {
        "consulta": "cardio-oncology consultation report", "ecocardiograma": "echocardiogram report",
        "analises": "laboratory results report with cardiac biomarkers", "alta": "hospital discharge summary",
    }
    prompt = (
        f"Generate a realistic {type_map.get(request.report_type, 'clinical report')} "
        f"for a cancer patient receiving chemotherapy.\n\n"
        f"CLINICAL PARAMETERS:\n"
        f"- Complexity: {complexity_map.get(request.complexity, 'moderate')}\n"
        f"- The patient must have at least one cardiovascular risk factor.\n"
        f"- Include specific numeric values for LVEF, heart rate, blood pressure, "
        f"and at least one cardiac biomarker.\n\n"
        f"REQUIRED STRUCTURE:\n"
        f"Separate the output into exactly TWO parts using the marker '===CONCLUSION===' "
        f"on its own line.\n\n"
        f"PART 1 — CLINICAL DATA (before the marker):\n"
        f"  - Patient demographics (age, sex)\n"
        f"  - Cancer type, stage, and current treatment regimen\n"
        f"  - Cardiovascular risk factors and relevant medical history\n"
        f"  - Current medications (with dosages)\n"
        f"  - Physical examination findings (blood pressure, heart rate)\n"
        f"  - LVEF value and echocardiographic findings\n"
        f"  - ECG findings\n"
        f"  - Cardiac biomarker results with numeric values and units\n"
        f"  - Present ONLY clinical data. Do NOT include any interpretation or recommendation.\n\n"
        f"PART 2 — CLINICAL CONCLUSION (after the marker):\n"
        f"  - Interpretation of the findings in the context of the chemotherapy regimen\n"
        f"  - Cardiotoxicity assessment (present or absent, with justification)\n"
        f"  - Management plan and follow-up recommendations\n\n"
        f"Always include the '===CONCLUSION===' marker exactly once."
    )
    try:
        result = _llm.complete(
            system=(
                "You are a senior cardio-oncology physician creating realistic clinical teaching cases.\n\n"
                "STRICT RULES:\n"
                "1. Use ONLY real generic medication names appropriate for the cancer type.\n"
                "2. LVEF values must be clinically coherent with the complexity level.\n"
                "3. Cardiac biomarkers must have realistic numeric values with units.\n"
                "4. ECG findings must be specific (e.g., 'sinus tachycardia at 110 bpm').\n"
                "5. Do NOT invent patient names. Use only 'the patient' or demographics.\n"
                "6. Do NOT include dates, hospital names, medical record numbers, or any identifying information.\n"
                "7. Chemotherapy agents must match the cancer type.\n"
                "8. Write in formal medical English with standard clinical abbreviations.\n"
                "9. Length: 300-500 words total across both parts."
            ),
            prompt=prompt,
            temperature=0.7,
            num_predict=9000,
        )
        # Separar caso da conclusão
        marker = "===CONCLUSION==="
        if marker in result:
            case_part, conclusion_part = result.split(marker, 1)
        else:
            # Fallback: se o modelo não usou o marcador, tenta separar por "Conclusion"
            import re
            m = re.split(r'\n\s*(?:Conclusion|CONCLUSION|Conclusão)\s*:?', result, maxsplit=1)
            if len(m) == 2:
                case_part, conclusion_part = m[0], m[1]
            else:
                case_part, conclusion_part = result, ""
        return {
            "synthetic_case": result,               # relatório completo (compatibilidade)
            "case_only": case_part.strip(),         # só o caso (sem conclusão)
            "conclusion": conclusion_part.strip(),  # conclusão de referência
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/process", response_model=ProcessResponse)
def process_report(request: ProcessRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Empty text")
    ner = _get_ner(request.ner_approach)
    try:
        state, audit_id = _run_and_audit(
            request.text, request.patient_id, ner, request.generate_synthetic,
            {"ner": request.ner_approach, "deid": "roberta_i2b2", "re": "glirel"},
            source_language=request.source_language,
        )
        report = state.get("structured_report", {})
        return ProcessResponse(
            patient_id=request.patient_id,
            structured_report=report if report else {},
            phi_detected_count=len(state.get("phi_detected", [])),
            entities_count=len(state.get("ner_entities", [])),
            relations_count=len(state.get("relations", [])),
            anonymized_text=state.get("anonymized_text"),
            synthetic_case=state.get("synthetic_case"),
            audit_id=audit_id,
            was_translated=state.get("was_translated", False),
            errors=state.get("errors", []),
        )
    except Exception as e:
        logger.error(f"Pipeline error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/process/best", response_model=ProcessResponse)
def process_best(request: ProcessRequest):
    from src.adapters.ner.ensemble_ner import build_best_ensemble
    ner = build_best_ensemble()
    try:
        state, audit_id = _run_and_audit(
            request.text, request.patient_id, ner, request.generate_synthetic,
            {"ner": "ensemble", "deid": "roberta_i2b2", "re": "glirel", "normalize": "umls_snomed"},
            source_language=request.source_language,
        )
        report = state.get("structured_report", {})
        return ProcessResponse(
            patient_id=request.patient_id,
            structured_report=report if report else {},
            phi_detected_count=len(state.get("phi_detected", [])),
            entities_count=len(state.get("ner_entities", [])),
            relations_count=len(state.get("relations", [])),
            anonymized_text=state.get("anonymized_text"),
            synthetic_case=state.get("synthetic_case"),
            audit_id=audit_id,
            was_translated=state.get("was_translated", False),
            errors=state.get("errors", []),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/process/file")
async def process_file(file: UploadFile = File(...), ner_approach: str = "ensemble", generate_synthetic: bool = False):
    if not file.filename.endswith(".txt"):
        raise HTTPException(status_code=400, detail="Only .txt files supported")
    content    = await file.read()
    patient_id = f"PAT-{uuid.uuid4().hex[:8].upper()}"
    ner        = _get_ner(ner_approach)
    state, audit_id = _run_and_audit(
        content.decode("utf-8"), patient_id, ner, generate_synthetic,
        {"ner": ner_approach, "deid": "roberta_i2b2"},
    )
    return {
        "patient_id": patient_id,
        "structured_report": state.get("structured_report"),
        "anonymized_text": state.get("anonymized_text"),
        "audit_id": audit_id,
        "errors": state.get("errors", []),
    }


@app.post("/export/fhir")
def export_fhir(request: FHIRRequest):
    """
    Exporta um relatório como FHIR R4 Bundle.
    NÃO gera registo de auditoria — a exportação é sobre um relatório
    que já foi analisado e registado. Evita registos duplicados.
    """
    from src.adapters.ner.ensemble_ner import build_best_ensemble
    from src.domain.entities.clinical import StructuredClinicalReport
    ner = build_best_ensemble()
    try:
        # Corre o pipeline SEM auditoria (export não é uma nova análise)
        state = run_pipeline(
            text=request.text, patient_id=request.patient_id,
            anonymizer=_anonymizer, ner=ner, re=_re, llm=_llm,
            generate_synthetic=False,
        )
        report_dict = state.get("structured_report")
        if not report_dict:
            raise HTTPException(status_code=500, detail="Extraction failed")
        report = StructuredClinicalReport(**report_dict)
        bundle = _fhir.export(report)
        return JSONResponse(content=bundle)
    except Exception as e:
        logger.error(f"FHIR export error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/process/export-csv")
def process_and_export(request: ProcessRequest):
    ner = _get_ner(request.ner_approach)
    state, _ = _run_and_audit(
        request.text, request.patient_id, ner, False,
        {"ner": request.ner_approach, "export": "csv"},
    )
    report = state.get("structured_report")
    if not report:
        raise HTTPException(status_code=500, detail="Extraction failed")
    from src.domain.entities.clinical import StructuredClinicalReport
    report_obj = StructuredClinicalReport(**report)
    df     = pd.DataFrame([report_obj.to_tabular_row()])
    output = StringIO()
    df.to_csv(output, index=False)
    output.seek(0)
    return StreamingResponse(
        output, media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={request.patient_id}.csv"}
    )


@app.get("/audit/logs")
def get_audit_logs(limit: int = 100):
    return {"logs": _audit.read_logs(limit=limit)}


@app.get("/audit/statistics")
def get_audit_statistics():
    return _audit.get_statistics()