"""
adapters/anonymizers/roberta_anonymizer.py
------------------------------------------
PHI anonymisation using obi/deid_roberta_i2b2 + regex complement.

Implements: AnonymizerPort
"""

import re
from loguru import logger
from src.domain.ports import AnonymizerPort
from src.domain.entities.clinical import PHIEntity

PHI_LABELS = {"PATIENT", "STAFF", "HOSP", "LOC", "DATE", "AGE", "ID", "PHONE",  "EMAIL"}
PHI_PLACEHOLDER = {
    "PATIENT":  "[PATIENT]",
    "STAFF":    "[STAFF]",
    "HOSP":     "[HOSPITAL]",
    "LOC":      "[LOCATION]",
    "DATE":     "[DATE]",
    "ID":       "[ID]",
    "PHONE":    "[PHONE]",
    "EMAIL": "[EMAIL]",
}

# ── Age generalisation ──────────────────────────────────────────

def _age_to_range(age: int) -> str:
    if age >= 90: return "[90+]"
    lower = (age // 10) * 10
    return f"[{lower}-{lower+9}]"

AGE_PATTERNS = [
    (r"\b(\d{1,3})[\s\-]?(year|yr)s?[\s\-]?old\b", True),
    (r"\baged?[ \t]+(\d{1,3})\b", False),
    (
        r"(?im)(?<=^Age: )(\d{1,3})(?=[ \t]*(?:years?|yrs?)?\b)",
        False
    ),
]

# ── Regex patterns ─────────────────────────────────────────────────────────────

REGEX_PHI = [
    (
        "PHONE",
        r"(?<!\d)(?:\+1[\s\-\.]?)?\(?\d{3}\)?[\s\-\.]\d{3}[\s\-\.]\d{4}(?!\d)",
        "[PHONE]"
    ),
    (
        "EMAIL",
        r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b",
        "[EMAIL]"
    ),
    (
        "DATE",
        r"\b\d{1,2}[\/\-]\d{1,2}[\/\-]\d{4}\b|\b\d{4}[\/\-]\d{2}[\/\-]\d{2}\b",
        "[DATE]"
    ),
    (
        "DATE",
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
        r"Dec(?:ember)?)\s+\d{4}\b",
        "[DATE]"
    ),
    (
        "ID",
        r"\bMRN[\-\s]?\d{4,12}\b|\bPatient\s+ID[\s:]*[A-Z0-9\-]{4,12}\b",
        "[ID]"
    ),
    (
        "STAFF",
        r"\b(?:Dr\.?|Prof\.?|Nurse)[ \t]+"
        r"(?-i:[A-Z][A-Za-z'’\-]+(?:[ \t]+[A-Z][A-Za-z'’\-]+){0,3})",
        "[STAFF]"
    ),
    (
        "PATIENT",
        r"(?im)(?<=^Patient: )[A-Z][A-Za-z'’\-]+"
        r"(?:[ \t]+[A-Z][A-Za-z'’\-]+){1,3}(?=[ \t]*$)",
        "[PATIENT]"
    ),
]

_DEID_PIPELINE = None


def _load_model():
    global _DEID_PIPELINE
    if _DEID_PIPELINE is None:
        from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification
        model_name = "obi/deid_roberta_i2b2"
        logger.info(f"Loading de-identification model: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForTokenClassification.from_pretrained(model_name)
        _DEID_PIPELINE = pipeline(
            "token-classification", model=model,
            tokenizer=tokenizer, aggregation_strategy="simple"
        )
    return _DEID_PIPELINE


def _merge_adjacent_model_entities(entities: list[dict], text: str) -> list[dict]:
    """
    Merge consecutive, non-overlapping RoBERTa predictions of the same PHI type
    when they are separated only by spaces, tabs or a hyphen.
    """
    if not entities:
        return []

    mergeable_labels = {"PATIENT", "HOSP", "LOC"}

    entities = sorted(
        entities,
        key=lambda e: (e["start"], e["end"])
    )

    merged = [entities[0].copy()]

    for current in entities[1:]:
        previous = merged[-1]

        # Only merge consecutive entities.
        # Overlapping predictions are deliberately left unchanged.
        if current["start"] < previous["end"]:
            merged.append(current.copy())
            continue

        gap = text[previous["end"]:current["start"]]

        can_merge = (
            previous["type"] == current["type"]
            and previous["type"] in mergeable_labels
            and re.fullmatch(r"[ \t\-]*", gap) is not None
        )

        if can_merge:
            previous["end"] = current["end"]
            previous["original"] = text[
                previous["start"]:previous["end"]
            ]

            previous["score"] = round(
                min(
                    previous.get("score", 1.0),
                    current.get("score", 1.0)
                ),
                3
            )

            previous["replacement"] = PHI_PLACEHOLDER[
                previous["type"]
            ]

        else:
            merged.append(current.copy())

    return merged

def _roberta_detect(text: str) -> list[dict]:
    pipe = _load_model()
    # Find each sentence with its real start offset in the original text.
    # Uses a proper sentence walker instead of re.split, which loses info
    # about how much whitespace was between sentences.
    entities = []

    def _iter_sentences(t: str):
        pos = 0
        for m in re.finditer(r'[.!?\n]', t):
            end = m.end()
            yield t[pos:end], pos
            # Skip whitespace to start of next sentence
            while end < len(t) and t[end].isspace():
                end += 1
            pos = end
        if pos < len(t):
            yield t[pos:], pos

    for sentence, sent_start in _iter_sentences(text):
        if not sentence.strip():
            continue
        try:
            results = pipe(sentence)
        except Exception:
            continue
        for r in results:
            label = r.get("entity_group", "").upper()
            if label not in PHI_LABELS or r["score"] < 0.70:
                continue
            word = r["word"].replace("▁", "").replace("Ġ", "").strip()
            if not word or len(word) < 2:
                continue
            original = text[sent_start + r["start"]: sent_start + r["end"]]
            if label == "AGE":
                m = re.search(r'\b(\d{1,3})\b', original)
                replacement = _age_to_range(int(m.group(1))) if m and 0 <= int(m.group(1)) <= 120 else "[AGE]"
            else:
                replacement = PHI_PLACEHOLDER.get(label, f"[{label}]")
            entities.append({
                "original": original, "replacement": replacement,
                "type": label, "score": round(r["score"], 3),
                "start": sent_start + r["start"], "end": sent_start + r["end"]
            })

    return _merge_adjacent_model_entities(entities, text)


def _regex_detect(text: str) -> list[dict]:
    entities = []
    for label, pattern, placeholder in REGEX_PHI:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            entities.append({
                "original": m.group(), "replacement": placeholder,
                "type": label, "score": 1.0,
                "start": m.start(), "end": m.end()
            })
    for pattern, has_suffix in AGE_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            age_val = int(m.group(1))
            if 0 <= age_val <= 120:
                age_range = _age_to_range(age_val)
                replacement = f"{age_range}-{m.group(2)}-old" if has_suffix else age_range
                entities.append({
                    "original": m.group(), "replacement": replacement,
                    "type": "AGE", "score": 1.0,
                    "start": m.start(), "end": m.end()
                })
    return entities


def _merge_and_apply(text: str, model_ents: list, regex_ents: list) -> tuple[str, list[PHIEntity]]:
    all_ents = list(model_ents)
    for re_ent in regex_ents:
        re_len = re_ent["end"] - re_ent["start"]
        overlapping = [e for e in all_ents if re_ent["start"] < e["end"] and re_ent["end"] > e["start"]]
        if not overlapping:
            all_ents.append(re_ent)
        else:
            max_len = max(e["end"] - e["start"] for e in overlapping)
            if re_len > max_len:
                for oe in overlapping:
                    all_ents.remove(oe)
                all_ents.append(re_ent)

    all_ents.sort(key=lambda x: x["start"], reverse=True)
    anonymized = text
    phi_found = []
    for ent in all_ents:
        original = ent["original"].strip()
        if not original:
            continue
        anonymized = anonymized[:ent["start"]] + ent["replacement"] + anonymized[ent["end"]:]
        phi_found.append(PHIEntity(
            original=original, replacement=ent["replacement"],
            phi_type=ent["type"], score=ent.get("score", 1.0)
        ))
    return anonymized, phi_found


class RoBERTaAnonymizer(AnonymizerPort):
    """
    Primary anonymizer: RoBERTa i2b2 + regex complement.
    Enterprise-grade: complementary strengths of both approaches.
    """

    def __init__(self, use_model: bool = True):
        self.use_model = use_model

    def anonymize(self, text: str) -> tuple[str, list[PHIEntity]]:
        model_ents = []
        if self.use_model:
            try:
                model_ents = _roberta_detect(text)
                logger.info(f"RoBERTa i2b2: {len(model_ents)} PHI entities")
            except Exception as e:
                logger.warning(f"RoBERTa failed ({e}), regex only")

        regex_ents = _regex_detect(text)
        anonymized, phi_found = _merge_and_apply(text, model_ents, regex_ents)
        logger.info(f"Anonymisation: {len(phi_found)} PHI removed (model={len(model_ents)}, regex={len(regex_ents)})")
        return anonymized, phi_found