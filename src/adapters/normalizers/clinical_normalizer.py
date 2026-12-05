"""
adapters/normalizers/clinical_normalizer.py
--------------------------------------------
Normaliza entidades clínicas para ontologias médicas standard:
  - UMLS CUI (Concept Unique Identifier)
  - SNOMED CT
  - ICD-10 (diagnósticos)
  - ATC (medicamentos)

Usa um dicionário local curado de termos de cardio-oncologia.
Não requer chaves de API nem ligação externa — 100% local, alinhado
com a arquitectura privacy-by-design do sistema.

Para produção em larga escala, este dicionário pode ser substituído por:
  - scispacy (en_core_sci_lg + UMLS linker)
  - API do UMLS Metathesaurus (requer licença UMLS gratuita)
  - BioPortal API

Mas para o domínio focado de cardio-oncologia, o dicionário curado
oferece precisão superior e latência ~0ms.
"""

from loguru import logger
from src.domain.entities.clinical import ClinicalEntity, EntityType


# ── Dicionário curado de cardio-oncologia ─────────────────────────────────────
# Formato: termo_lower → (termo_normalizado, UMLS_CUI, SNOMED_CT, ICD10/ATC)

CARDIO_ONCOLOGY_ONTOLOGY = {
    # ── Medicamentos (antraciclinas) ──────────────────────────────────────────
    "doxorubicin":       ("Doxorubicin",       "C0013089", "387172005", "L01DB01"),
    "epirubicin":        ("Epirubicin",        "C0014582", "387303005", "L01DB03"),
    "idarubicin":        ("Idarubicin",        "C0064027", "387281007", "L01DB06"),
    "daunorubicin":      ("Daunorubicin",      "C0011015", "387289008", "L01DB02"),
    "mitoxantrone":      ("Mitoxantrone",      "C0026259", "372817009", "L01DB07"),

    # ── Medicamentos (outros quimioterápicos) ────────────────────────────────
    "cyclophosphamide":  ("Cyclophosphamide",  "C0010583", "387420009", "L01AA01"),
    "trastuzumab":       ("Trastuzumab",       "C0728747", "387003005", "L01FD01"),
    "pertuzumab":        ("Pertuzumab",        "C1876500", "703715006", "L01FD02"),
    "bevacizumab":       ("Bevacizumab",       "C0796392", "395926009", "L01FG01"),
    "paclitaxel":        ("Paclitaxel",        "C0144576", "387374002", "L01CD01"),
    "docetaxel":         ("Docetaxel",         "C0246415", "387364007", "L01CD02"),
    "vincristine":       ("Vincristine",       "C0042679", "387130008", "L01CA02"),
    "fluorouracil":      ("Fluorouracil",      "C0016360", "387172005", "L01BC02"),
    "5-fu":              ("Fluorouracil",      "C0016360", "387172005", "L01BC02"),
    "capecitabine":      ("Capecitabine",      "C0671970", "386920008", "L01BC06"),
    "rituximab":         ("Rituximab",         "C0393022", "386919002", "L01FA01"),
    "prednisone":        ("Prednisone",        "C0032952", "116602009", "H02AB07"),

    # ── Medicamentos cardioprotectores ────────────────────────────────────────
    "carvedilol":        ("Carvedilol",        "C0054836", "386870007", "C07AG02"),
    "bisoprolol":        ("Bisoprolol",        "C0052796", "386868005", "C07AB07"),
    "metoprolol":        ("Metoprolol",        "C0025859", "372826007", "C07AB02"),
    "enalapril":         ("Enalapril",         "C0014025", "387149000", "C09AA02"),
    "lisinopril":        ("Lisinopril",        "C0065374", "386872004", "C09AA03"),
    "ramipril":          ("Ramipril",          "C0072973", "386872004", "C09AA05"),
    "sacubitril":        ("Sacubitril/Valsartan","C3888040","1162598008","C09DX04"),
    "spironolactone":    ("Spironolactone",    "C0037982", "387078006", "C03DA01"),
    "atorvastatin":      ("Atorvastatin",      "C0286651", "373444002", "C10AA05"),
    "rosuvastatin":      ("Rosuvastatin",      "C1443059", "408040007", "C10AA07"),

    # ── Diagnósticos / Cardiotoxicidade ───────────────────────────────────────
    "cardiotoxicity":                    ("Cardiotoxicity",                "C0876994", "111975006",  "I51.8"),
    "anthracycline-induced cardiotoxicity":("Anthracycline cardiotoxicity","C0876994", "111975006",  "I51.8"),
    "cardiomyopathy":                    ("Cardiomyopathy",                "C0878544", "85898001",   "I42.9"),
    "heart failure":                     ("Heart failure",                 "C0018801", "84114007",   "I50.9"),
    "cardiac failure":                   ("Heart failure",                 "C0018801", "84114007",   "I50.9"),
    "left ventricular dysfunction":      ("LV dysfunction",                "C0242698", "703272007",  "I50.9"),
    "ventricular dysfunction":           ("Ventricular dysfunction",       "C0242698", "703272007",  "I50.9"),
    "diastolic dysfunction":             ("Diastolic dysfunction",         "C1145672", "3545003",    "I50.3"),
    "systolic dysfunction":              ("Systolic dysfunction",          "C1277187", "703272007",  "I50.2"),
    "pericardial effusion":              ("Pericardial effusion",          "C0031039", "373945007",  "I31.3"),
    "hypertension":                      ("Hypertension",                  "C0020538", "38341003",   "I10"),
    "dyslipidaemia":                     ("Dyslipidemia",                  "C0242339", "370992007",  "E78.5"),
    "dyslipidemia":                      ("Dyslipidemia",                  "C0242339", "370992007",  "E78.5"),
    "arrhythmia":                        ("Arrhythmia",                    "C0003811", "698247007",  "I49.9"),
    "atrial fibrillation":               ("Atrial fibrillation",           "C0004238", "49436004",   "I48.9"),

    # ── Tipos de cancro ───────────────────────────────────────────────────────
    "breast cancer":                     ("Breast cancer",                 "C0006142", "254837009",  "C50.9"),
    "lymphoma":                          ("Lymphoma",                      "C0024299", "118600007",  "C85.9"),
    "diffuse large b-cell lymphoma":     ("DLBCL",                         "C0079744", "109979007",  "C83.3"),
    "dlbcl":                             ("DLBCL",                         "C0079744", "109979007",  "C83.3"),
    "hodgkin":                           ("Hodgkin lymphoma",              "C0019829", "118599009",  "C81.9"),
    "leukemia":                          ("Leukemia",                      "C0023418", "93143009",   "C95.9"),
    "leukaemia":                         ("Leukemia",                      "C0023418", "93143009",   "C95.9"),
    "sarcoma":                           ("Sarcoma",                       "C0036220", "395728006",  "C49.9"),
    "her2-positive":                     ("HER2-positive",                 "C1960398", "427685005",  None),

    # ── Exames / Procedimentos ────────────────────────────────────────────────
    "echocardiogram":                    ("Echocardiography",              "C0013516", "40701008",   None),
    "transthoracic echocardiogram":      ("Transthoracic echocardiography","C0430462", "433236007",  None),
    "ecg":                               ("Electrocardiography",           "C0013798", "29303009",   None),
    "electrocardiogram":                 ("Electrocardiography",           "C0013798", "29303009",   None),
    "lvef":                              ("LV ejection fraction",          "C0428772", "250908004",  None),
    "ejection fraction":                 ("LV ejection fraction",          "C0428772", "250908004",  None),
    "global longitudinal strain":        ("Global longitudinal strain",    "C4086340","789825006",  None),
    "troponin":                          ("Troponin",                      "C0077404", "105717006",  None),
    "troponin i":                        ("Troponin I",                    "C0770299", "105717006",  None),
    "troponin t":                        ("Troponin T",                    "C0299942", "105717006",  None),
    "nt-probnp":                         ("NT-proBNP",                     "C1449903", "444869000",  None),
    "bnp":                               ("BNP",                           "C0754710", "444869000",  None),
    "pet-ct":                            ("PET-CT",                        "C1699633", "450436003",  None),
}


class ClinicalNormalizer:
    """
    Normaliza entidades clínicas para ontologias médicas.
    Enriquece cada ClinicalEntity com umls_cui, snomed_id e normalized_term.
    """

    def __init__(self):
        self.ontology = CARDIO_ONCOLOGY_ONTOLOGY
        # Índice invertido para matching parcial
        self._terms = sorted(self.ontology.keys(), key=len, reverse=True)

    def _lookup(self, text: str) -> tuple | None:
        """Procura o termo na ontologia (exacto e depois parcial)."""
        key = text.lower().strip()

        # Match exacto
        if key in self.ontology:
            return self.ontology[key]

        # Match parcial: o termo da ontologia está contido no texto
        for term in self._terms:
            if term in key:
                return self.ontology[term]

        return None

    def normalize_entity(self, entity: ClinicalEntity) -> ClinicalEntity:
        """Enriquece uma entidade com códigos de ontologia."""
        result = self._lookup(entity.text)
        if result:
            normalized_term, cui, snomed, code = result
            entity.normalized_term = normalized_term
            entity.umls_cui        = cui
            entity.snomed_id       = snomed
            # Guarda ICD-10/ATC no normalized_term se relevante
            if code:
                entity.normalized_term = f"{normalized_term} [{code}]"
        return entity

    def normalize_all(self, entities: list[ClinicalEntity]) -> list[ClinicalEntity]:
        """Normaliza uma lista de entidades."""
        normalized_count = 0
        for entity in entities:
            before = entity.umls_cui
            self.normalize_entity(entity)
            if entity.umls_cui and not before:
                normalized_count += 1
        logger.info(f"Normalização: {normalized_count}/{len(entities)} entidades mapeadas para ontologias")
        return entities


# Singleton
_normalizer = None

def get_normalizer() -> ClinicalNormalizer:
    global _normalizer
    if _normalizer is None:
        _normalizer = ClinicalNormalizer()
    return _normalizer
