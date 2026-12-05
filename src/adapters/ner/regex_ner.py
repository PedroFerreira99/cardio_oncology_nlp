"""
adapters/ner/regex_ner.py
--------------------------
Regex-based NER baseline for cardio-oncology.
High precision, zero dependencies, used for comparison.

Implements: NERPort
"""

import re
from src.domain.ports import NERPort
from src.domain.entities.clinical import ClinicalEntity, EntityType

PATTERNS = {
    EntityType.EXAM: (
        r"(?:LVEF|EF|ejection\s+fraction)[^\d]*(\d{2,3})\s*%?",
        r"\b(echocardiogram|echo|ECG|electrocardiogram|Holter|MUGA|cardiac\s+MRI)\b",
        r"\b(Troponin\s+[IT]?|BNP|NT-proBNP|CK-MB|LDH|natriuretic\s+peptide)\b",
    ),
    EntityType.MEDICATION: (
        r"\b(anthracycline|doxorubicin|epirubicin|idarubicin|cyclophosphamide|"
        r"trastuzumab|pertuzumab|bevacizumab|fluorouracil|5-FU|capecitabine|"
        r"paclitaxel|docetaxel|mitoxantrone)\b",
        r"\b(carvedilol|lisinopril|enalapril|metoprolol|furosemide|"
        r"spironolactone|warfarin|aspirin|clopidogrel)\b",
    ),
    EntityType.CARDIOTOXICITY: (
        r"\b(cardiotoxicity|cardiomyopathy|heart\s+failure|QT\s+prolongation|"
        r"arrhythmia|pericarditis|ventricular\s+dysfunction)\b",
    ),
    EntityType.EXAM: (
        r"\b(echocardiogram|echo|ECG|electrocardiogram|Holter|MUGA\s+scan)\b",
    ),
    EntityType.CANCER_TYPE: (
        r"\b(breast\s+cancer|lymphoma|leukemia|sarcoma|melanoma|"
        r"adenocarcinoma|carcinoma|HER2[+\-]?|triple\s+negative|neoplasm)\b",
    ),
}


class RegexNERAdapter(NERPort):
    """Rule-based NER baseline. Used for comparison in evaluation."""

    def extract(self, text: str) -> list[ClinicalEntity]:
        entities = []
        seen = set()

        for entity_type, patterns in PATTERNS.items():
            for pattern in patterns:
                for m in re.finditer(pattern, text, re.IGNORECASE):
                    word = m.group().strip()
                    key = word.lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    entities.append(ClinicalEntity(
                        text=word,
                        entity_type=entity_type,
                        normalized_term=word,
                        confidence=0.90,
                        start=m.start(),
                        end=m.end(),
                        source="regex",
                    ))
        return entities
