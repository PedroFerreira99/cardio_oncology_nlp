"""
adapters/fhir/fhir_exporter.py
-------------------------------
Exporta um StructuredClinicalReport para um FHIR R4 Bundle.

FHIR (Fast Healthcare Interoperability Resources) é o standard mundial
para intercâmbio de dados de saúde (HL7). Um output FHIR pode ser importado
por qualquer sistema hospitalar compatível (Epic, Cerner, etc.).

Recursos gerados:
  - Patient          (dados anonimizados do doente)
  - DiagnosticReport (o relatório em si)
  - Observation      (FEVE, biomarcadores cardíacos)
  - Condition        (diagnósticos, cardiotoxicidade)
  - MedicationStatement (fármacos)

Referência: https://hl7.org/fhir/R4/
"""

import uuid
from datetime import datetime, timezone
from src.domain.entities.clinical import StructuredClinicalReport, EntityType


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ref(resource_type: str, res_id: str) -> dict:
    return {"reference": f"{resource_type}/{res_id}"}


def _snomed_coding(entity) -> dict | None:
    """Cria um coding SNOMED CT se a entidade tiver snomed_id."""
    if entity.snomed_id:
        return {
            "system":  "http://snomed.info/sct",
            "code":    entity.snomed_id,
            "display": entity.normalized_term or entity.text,
        }
    return None


class FHIRExporter:
    """Converte StructuredClinicalReport para FHIR R4 Bundle."""

    def export(self, report: StructuredClinicalReport) -> dict:
        patient_id = f"patient-{uuid.uuid4().hex[:8]}"
        report_id  = f"report-{uuid.uuid4().hex[:8]}"
        entries    = []

        # ── Patient (anonimizado) ────────────────────────────────────────────
        patient = {
            "resourceType": "Patient",
            "id": patient_id,
            "meta": {"security": [{
                "system":  "http://terminology.hl7.org/CodeSystem/v3-ActReason",
                "code":    "ANONYED",
                "display": "anonymized",
            }]},
            "identifier": [{"value": report.patient_id}],
        }
        entries.append({"resource": patient})

        # ── Observations: FEVE ───────────────────────────────────────────────
        observation_refs = []
        if report.cardiac_function.lvef is not None:
            obs_id = f"obs-lvef-{uuid.uuid4().hex[:8]}"
            entries.append({"resource": {
                "resourceType": "Observation",
                "id": obs_id,
                "status": "final",
                "category": [{"coding": [{
                    "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                    "code": "procedure", "display": "Procedure",
                }]}],
                "code": {"coding": [{
                    "system": "http://loinc.org",
                    "code": "10230-1",
                    "display": "Left ventricular Ejection fraction",
                }]},
                "subject": _ref("Patient", patient_id),
                "effectiveDateTime": report.report_date or _now_iso(),
                "valueQuantity": {
                    "value": report.cardiac_function.lvef,
                    "unit": "%", "system": "http://unitsofmeasure.org", "code": "%",
                },
                "interpretation": [{"coding": [{
                    "system": "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation",
                    "code": "L" if report.cardiac_function.lvef < 53 else "N",
                    "display": "Low" if report.cardiac_function.lvef < 53 else "Normal",
                }]}],
            }})
            observation_refs.append(_ref("Observation", obs_id))

        # ── Observations: biomarcadores ──────────────────────────────────────
        for biomarker in report.cardiac_function.cardiac_biomarkers:
            obs_id = f"obs-bio-{uuid.uuid4().hex[:8]}"
            entries.append({"resource": {
                "resourceType": "Observation",
                "id": obs_id,
                "status": "final",
                "code": {"text": biomarker},
                "subject": _ref("Patient", patient_id),
                "effectiveDateTime": report.report_date or _now_iso(),
            }})
            observation_refs.append(_ref("Observation", obs_id))

        # ── Conditions: diagnósticos + cardiotoxicidade ──────────────────────
        condition_refs = []
        for entity in report.entities:
            if entity.entity_type in (EntityType.DIAGNOSIS, EntityType.CARDIOTOXICITY, EntityType.CANCER_TYPE):
                cond_id = f"cond-{uuid.uuid4().hex[:8]}"
                coding  = _snomed_coding(entity)
                condition = {
                    "resourceType": "Condition",
                    "id": cond_id,
                    "clinicalStatus": {"coding": [{
                        "system": "http://terminology.hl7.org/CodeSystem/condition-clinical",
                        "code": "active",
                    }]},
                    "code": {
                        "coding": [coding] if coding else [],
                        "text": entity.text,
                    },
                    "subject": _ref("Patient", patient_id),
                }
                if entity.umls_cui:
                    condition["code"]["coding"].append({
                        "system": "http://terminology.hl7.org/CodeSystem/umls",
                        "code": entity.umls_cui,
                        "display": entity.normalized_term or entity.text,
                    })
                entries.append({"resource": condition})
                condition_refs.append(_ref("Condition", cond_id))

        # ── MedicationStatements ─────────────────────────────────────────────
        medication_refs = []
        seen_meds = set()
        for entity in report.entities:
            if entity.entity_type == EntityType.MEDICATION:
                med_key = entity.text.lower()
                if med_key in seen_meds:
                    continue
                seen_meds.add(med_key)
                med_id = f"med-{uuid.uuid4().hex[:8]}"
                coding = _snomed_coding(entity)
                med_stmt = {
                    "resourceType": "MedicationStatement",
                    "id": med_id,
                    "status": "active",
                    "medicationCodeableConcept": {
                        "coding": [coding] if coding else [],
                        "text": entity.text,
                    },
                    "subject": _ref("Patient", patient_id),
                }
                entries.append({"resource": med_stmt})
                medication_refs.append(_ref("MedicationStatement", med_id))

        # ── DiagnosticReport (agrega tudo) ───────────────────────────────────
        diagnostic_report = {
            "resourceType": "DiagnosticReport",
            "id": report_id,
            "status": "final",
            "category": [{"coding": [{
                "system": "http://terminology.hl7.org/CodeSystem/v2-0074",
                "code": "CG", "display": "Cardiology",
            }]}],
            "code": {"text": report.report_type or "Cardio-Oncology Report"},
            "subject": _ref("Patient", patient_id),
            "effectiveDateTime": report.report_date or _now_iso(),
            "issued": _now_iso(),
            "result": observation_refs + condition_refs,
            "conclusion": report.cardiotoxicity_details or "No cardiotoxicity detected",
        }
        entries.insert(1, {"resource": diagnostic_report})

        # ── Bundle ────────────────────────────────────────────────────────────
        bundle = {
            "resourceType": "Bundle",
            "id": f"bundle-{uuid.uuid4().hex[:8]}",
            "type": "collection",
            "timestamp": _now_iso(),
            "meta": {
                "profile": ["http://hl7.org/fhir/StructureDefinition/Bundle"],
                "tag": [{"system": "cardionlp", "code": "generated",
                         "display": "Generated by CardioNLP"}],
            },
            "entry": entries,
        }
        return bundle


_exporter = None

def get_fhir_exporter() -> FHIRExporter:
    global _exporter
    if _exporter is None:
        _exporter = FHIRExporter()
    return _exporter
