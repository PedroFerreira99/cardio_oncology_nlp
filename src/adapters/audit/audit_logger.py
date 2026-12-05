"""
adapters/audit/audit_logger.py
-------------------------------
Trilho de auditoria para conformidade com o AI Act (Art. 12 — Record-keeping).

O AI Act exige que sistemas de IA de alto risco mantenham registos automáticos
("logs") dos eventos ao longo do ciclo de vida do sistema, para garantir
rastreabilidade e permitir auditorias.

Cada análise de relatório gera um registo com:
  - Timestamp
  - Modelos utilizados (NER, RE, anonimização)
  - Nº de entidades PHI removidas
  - Nº de entidades/relações extraídas
  - Se foi detectada cardiotoxicidade
  - Nível de confiança médio
  - Tempo de processamento

Os registos são guardados localmente em JSONL (um JSON por linha),
o que permite auditoria sem depender de base de dados externa.
"""

import json
import uuid
from pathlib import Path
from datetime import datetime, timezone
from loguru import logger


AUDIT_LOG_PATH = Path("audit_logs")
AUDIT_LOG_PATH.mkdir(exist_ok=True)


class AuditLogger:
    """
    Regista eventos de processamento para conformidade AI Act.
    Guarda em ficheiro JSONL local (audit_logs/audit_YYYY-MM.jsonl).
    """

    def _current_file(self) -> Path:
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        return AUDIT_LOG_PATH / f"audit_{month}.jsonl"

    def log_analysis(
        self,
        patient_id:          str,
        models_used:         dict,
        phi_removed:         int,
        entities_extracted:  int,
        relations_extracted: int,
        cardiotoxicity:      bool,
        avg_confidence:      float,
        processing_time_s:   float,
        anonymized:          bool = True,
    ) -> str:
        """
        Regista uma análise de relatório clínico.
        Retorna o ID único do registo de auditoria.
        """
        audit_id = f"audit-{uuid.uuid4().hex[:12]}"
        record = {
            "audit_id":            audit_id,
            "timestamp":           datetime.now(timezone.utc).isoformat(),
            "event_type":          "clinical_report_analysis",
            "patient_id":          patient_id,
            "models_used":         models_used,
            "phi_removed":         phi_removed,
            "anonymized":          anonymized,
            "entities_extracted":  entities_extracted,
            "relations_extracted": relations_extracted,
            "cardiotoxicity_detected": cardiotoxicity,
            "avg_confidence":      round(avg_confidence, 3),
            "processing_time_s":   round(processing_time_s, 2),
            "human_oversight":     "required",  # AI Act Art. 14 — sistema é assistivo
        }

        try:
            with open(self._current_file(), "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warning(f"Falha ao escrever audit log: {e}")

        logger.info(f"Audit log: {audit_id} registado")
        return audit_id

    def read_logs(self, limit: int = 100) -> list[dict]:
        """Lê os registos de auditoria mais recentes."""
        records = []
        for log_file in sorted(AUDIT_LOG_PATH.glob("audit_*.jsonl"), reverse=True):
            try:
                lines = log_file.read_text(encoding="utf-8").strip().split("\n")
                for line in reversed(lines):
                    if line.strip():
                        records.append(json.loads(line))
                        if len(records) >= limit:
                            return records
            except Exception as e:
                logger.warning(f"Falha ao ler {log_file}: {e}")
        return records

    def get_statistics(self) -> dict:
        """Estatísticas agregadas dos registos de auditoria."""
        records = self.read_logs(limit=10000)
        if not records:
            return {
                "total_analyses": 0,
                "total_phi_removed": 0,
                "cardiotoxicity_cases": 0,
                "avg_processing_time": 0.0,
            }
        return {
            "total_analyses":       len(records),
            "total_phi_removed":    sum(r.get("phi_removed", 0) for r in records),
            "cardiotoxicity_cases": sum(1 for r in records if r.get("cardiotoxicity_detected")),
            "avg_processing_time":  round(
                sum(r.get("processing_time_s", 0) for r in records) / len(records), 2
            ),
            "avg_confidence": round(
                sum(r.get("avg_confidence", 0) for r in records) / len(records), 3
            ),
        }


_audit_logger = None

def get_audit_logger() -> AuditLogger:
    global _audit_logger
    if _audit_logger is None:
        _audit_logger = AuditLogger()
    return _audit_logger
