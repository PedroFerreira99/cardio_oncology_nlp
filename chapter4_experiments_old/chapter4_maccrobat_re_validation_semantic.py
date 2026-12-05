from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from loguru import logger


# ---------------------------------------------------------------------------
# Semantic prompts for the native MACCROBAT relation taxonomy
# ---------------------------------------------------------------------------

# These descriptions are used only by this benchmark evaluator.
# The production taxonomy in src/adapters/re/glirel_re.py is not modified.
MACCROBAT_RELATION_PROMPTS = {
    "MODIFY": "modifies or describes",
    "BEFORE": "occurs before",
    "AFTER": "occurs after",
    "CAUSE": "causes",
    "IDENTICAL": "refers to the same entity or event as",
    "SUB_PROCEDURE": "is a subprocedure of",
}

PROMPT_TO_NATIVE = {
    prompt.lower(): native
    for native, prompt in MACCROBAT_RELATION_PROMPTS.items()
}


# ---------------------------------------------------------------------------
# BRAT structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TextBound:
    ann_id: str
    label: str
    start: int
    end: int
    text: str
    discontinuous: bool = False


@dataclass(frozen=True)
class Event:
    ann_id: str
    event_type: str
    trigger_id: str


@dataclass(frozen=True)
class Relation:
    ann_id: str
    relation_type: str
    arg1: str
    arg2: str


@dataclass(frozen=True)
class Endpoint:
    source_id: str
    trigger_id: str
    label: str
    start: int
    end: int
    text: str
    discontinuous: bool = False


# ---------------------------------------------------------------------------
# BRAT parsing
# ---------------------------------------------------------------------------

def parse_textbound(line: str) -> TextBound | None:
    parts = line.split("\t")
    if len(parts) < 3:
        return None

    ann_id = parts[0]
    meta = parts[1]
    text = parts[2]

    meta_parts = meta.split(maxsplit=1)
    if len(meta_parts) != 2:
        return None

    label, span_spec = meta_parts
    segments = span_spec.split(";")

    parsed = []
    for segment in segments:
        values = segment.split()
        if len(values) != 2:
            return None
        try:
            start = int(values[0])
            end = int(values[1])
        except ValueError:
            return None
        parsed.append((start, end))

    if not parsed:
        return None

    return TextBound(
        ann_id=ann_id,
        label=label,
        start=min(x[0] for x in parsed),
        end=max(x[1] for x in parsed),
        text=text,
        discontinuous=len(parsed) > 1,
    )


def parse_event(line: str) -> Event | None:
    parts = line.split("\t")
    if len(parts) < 2:
        return None

    tokens = parts[1].split()
    if not tokens or ":" not in tokens[0]:
        return None

    event_type, trigger_id = tokens[0].split(":", 1)

    return Event(
        ann_id=parts[0],
        event_type=event_type,
        trigger_id=trigger_id,
    )


def parse_relation(line: str) -> Relation | None:
    parts = line.split("\t")
    if len(parts) < 2:
        return None

    tokens = parts[1].split()
    if len(tokens) < 3:
        return None

    relation_type = tokens[0]
    args = {}

    for token in tokens[1:]:
        if ":" in token:
            key, value = token.split(":", 1)
            args[key] = value

    if "Arg1" not in args or "Arg2" not in args:
        return None

    return Relation(
        ann_id=parts[0],
        relation_type=relation_type,
        arg1=args["Arg1"],
        arg2=args["Arg2"],
    )


def parse_ann(path: Path):
    textbounds: dict[str, TextBound] = {}
    events: dict[str, Event] = {}
    relations: list[Relation] = []

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue

        if line.startswith("T"):
            item = parse_textbound(line)
            if item is not None:
                textbounds[item.ann_id] = item

        elif line.startswith("E"):
            item = parse_event(line)
            if item is not None:
                events[item.ann_id] = item

        elif line.startswith("R"):
            item = parse_relation(line)
            if item is not None:
                relations.append(item)

    return textbounds, events, relations


def resolve_endpoint(
    annotation_id: str,
    textbounds: dict[str, TextBound],
    events: dict[str, Event],
) -> Endpoint | None:
    """
    Resolve T... directly and E... through the event trigger T...
    """
    if annotation_id.startswith("T"):
        tb = textbounds.get(annotation_id)
        if tb is None:
            return None
        return Endpoint(
            source_id=annotation_id,
            trigger_id=tb.ann_id,
            label=tb.label,
            start=tb.start,
            end=tb.end,
            text=tb.text,
            discontinuous=tb.discontinuous,
        )

    if annotation_id.startswith("E"):
        event = events.get(annotation_id)
        if event is None:
            return None

        tb = textbounds.get(event.trigger_id)
        if tb is None:
            return None

        return Endpoint(
            source_id=annotation_id,
            trigger_id=tb.ann_id,
            label=event.event_type,
            start=tb.start,
            end=tb.end,
            text=tb.text,
            discontinuous=tb.discontinuous,
        )

    return None


# ---------------------------------------------------------------------------
# GLiREL helpers
# ---------------------------------------------------------------------------

def sentence_index_for_span(sentences, start: int, end: int) -> int | None:
    for idx, sent in enumerate(sentences):
        if start >= sent.start_char and end <= sent.end_char:
            return idx
    return None


def char_span_to_sentence_tokens(
    sentence_tokens,
    start: int,
    end: int,
) -> tuple[int, int] | None:
    start_token = None
    end_token = None

    for local_idx, token in enumerate(sentence_tokens):
        token_start = token.idx
        token_end = token.idx + len(token.text)

        if token_start == start:
            start_token = local_idx

        if token_end == end:
            end_token = local_idx

    if start_token is None or end_token is None:
        return None

    if end_token < start_token:
        return None

    return start_token, end_token


def joined_text(value) -> str:
    if isinstance(value, (list, tuple)):
        return " ".join(str(x) for x in value)
    return str(value or "")


def resolve_prediction_endpoint(
    raw: dict,
    prefix: str,
    position_map: dict[tuple[int, int], Endpoint],
    sentence_endpoints: list[Endpoint],
) -> Endpoint | None:
    pos = raw.get(f"{prefix}_pos")

    if isinstance(pos, (list, tuple)) and len(pos) == 2:
        try:
            endpoint = position_map.get(
                (int(pos[0]), int(pos[1]))
            )
            if endpoint is not None:
                return endpoint
        except (TypeError, ValueError):
            pass

    surface = joined_text(
        raw.get(f"{prefix}_text")
    ).strip()

    if not surface:
        return None

    matches = [
        endpoint
        for endpoint in sentence_endpoints
        if endpoint.text == surface
    ]

    return matches[0] if len(matches) == 1 else None


def predicted_native_label(raw_label: str) -> str | None:
    """
    Map the natural-language GLiREL prompt back to the native MACCROBAT label.
    """
    normalized = raw_label.strip().lower()
    return PROMPT_TO_NATIVE.get(normalized)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def relation_tuple(
    relation_type: str,
    head: Endpoint,
    tail: Endpoint,
) -> tuple:
    return (
        relation_type,
        head.start,
        head.end,
        tail.start,
        tail.end,
    )


def canonical_identical(item: tuple) -> tuple:
    relation_type, hs, he, ts, te = item

    if relation_type == "IDENTICAL":
        left = (hs, he)
        right = (ts, te)
        if right < left:
            return (
                relation_type,
                ts,
                te,
                hs,
                he,
            )

    return item


def safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def prf(tp: int, fp: int, fn: int):
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(
        2 * precision * recall,
        precision + recall,
    )
    return precision, recall, f1


def score_sets(gold: set[tuple], pred: set[tuple]):
    tp_set = gold & pred
    fp_set = pred - gold
    fn_set = gold - pred

    precision, recall, f1 = prf(
        len(tp_set),
        len(fp_set),
        len(fn_set),
    )

    return {
        "tp": len(tp_set),
        "fp": len(fp_set),
        "fn": len(fn_set),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp_set": tp_set,
        "fp_set": fp_set,
        "fn_set": fn_set,
    }


# ---------------------------------------------------------------------------
# Main validation evaluation
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "GLiREL validation evaluation using semantic descriptions "
            "of the native MACCROBAT relation labels."
        )
    )

    parser.add_argument(
        "--data",
        default="data/maccrobat",
    )
    parser.add_argument(
        "--split",
        default=(
            "chapter4_experiments/"
            "ner_final_data/"
            "split_docs_final.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=(
            "chapter4_results/"
            "re_maccrobat_validation_semantic"
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4,
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=1,
    )

    args = parser.parse_args()

    root = Path(".").resolve()
    sys.path.insert(0, str(root))

    from src.adapters.re.glirel_re import (
        _load_model,
        _load_spacy,
    )

    data_dir = (root / args.data).resolve()
    split_path = (root / args.split).resolve()
    out_dir = (root / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    split = json.loads(
        split_path.read_text(encoding="utf-8")
    )

    if "validation_doc_ids" not in split:
        raise KeyError(
            "split_docs_final.json does not contain validation_doc_ids."
        )

    document_ids = split["validation_doc_ids"]

    all_txt = (
        sorted(data_dir.glob("*.txt"))
        or sorted(data_dir.rglob("*.txt"))
    )

    text_by_id = {
        path.stem: path
        for path in all_txt
        if path.with_suffix(".ann").exists()
    }

    missing = [
        doc_id
        for doc_id in document_ids
        if doc_id not in text_by_id
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing validation documents: {missing[:10]}"
        )

    nlp = _load_spacy()

    documents = {}
    relation_type_counts = Counter()
    coverage_counts = Counter()

    all_resolved_gold = set()
    all_same_sentence_gold = set()
    gold_metadata = {}

    for doc_id in document_ids:
        txt_path = text_by_id[doc_id]
        ann_path = txt_path.with_suffix(".ann")

        text = txt_path.read_text(encoding="utf-8")
        doc = nlp(text)
        sentences = list(doc.sents)

        textbounds, events, relations = parse_ann(
            ann_path
        )

        relation_records = []

        coverage_counts["total_gold_relations"] += len(
            relations
        )

        for rel in relations:
            relation_type_counts[
                rel.relation_type
            ] += 1

            head = resolve_endpoint(
                rel.arg1,
                textbounds,
                events,
            )
            tail = resolve_endpoint(
                rel.arg2,
                textbounds,
                events,
            )

            if head is None or tail is None:
                coverage_counts[
                    "unresolved_endpoint"
                ] += 1
                relation_records.append(
                    (rel.relation_type, "unresolved_endpoint")
                )
                continue

            if head.discontinuous or tail.discontinuous:
                coverage_counts[
                    "discontinuous_endpoint"
                ] += 1
                relation_records.append(
                    (rel.relation_type, "discontinuous_endpoint")
                )
                continue

            hs = sentence_index_for_span(
                sentences,
                head.start,
                head.end,
            )
            ts = sentence_index_for_span(
                sentences,
                tail.start,
                tail.end,
            )

            if hs is None or ts is None:
                coverage_counts[
                    "sentence_unresolved"
                ] += 1
                relation_records.append(
                    (rel.relation_type, "sentence_unresolved")
                )
                continue

            global_key = (
                doc_id,
                *relation_tuple(
                    rel.relation_type,
                    head,
                    tail,
                ),
            )
            all_resolved_gold.add(global_key)

            if hs != ts:
                coverage_counts["cross_sentence"] += 1
                relation_records.append(
                    (rel.relation_type, "cross_sentence")
                )
                continue

            coverage_counts["same_sentence"] += 1
            all_same_sentence_gold.add(global_key)
            relation_records.append(
                (rel.relation_type, "same_sentence")
            )

            gold_metadata[global_key] = {
                "doc_id": doc_id,
                "relation_type": rel.relation_type,
                "head_text": head.text,
                "tail_text": tail.text,
                "sentence_text": sentences[hs].text,
            }

        documents[doc_id] = {
            "text": text,
            "sentences": sentences,
            "textbounds": textbounds,
            "events": events,
            "relation_records": relation_records,
        }

    native_labels = [
        label
        for label in MACCROBAT_RELATION_PROMPTS
        if label in relation_type_counts
    ]

    prompt_labels = [
        MACCROBAT_RELATION_PROMPTS[label]
        for label in native_labels
    ]

    total_gold = coverage_counts[
        "total_gold_relations"
    ]
    resolved_total = len(all_resolved_gold)

    coverage_lines = [
        "MACCROBAT RE VALIDATION — SEMANTIC PROMPTS",
        "",
        f"Validation documents: {len(document_ids)}",
        f"Gold relations: {total_gold}",
        f"Resolved contiguous relations: {resolved_total}",
        (
            "Same-sentence relations: "
            f"{len(all_same_sentence_gold)}"
        ),
        (
            "Cross-sentence relations: "
            f"{coverage_counts['cross_sentence']}"
        ),
        (
            "Same-sentence share of all gold: "
            f"{safe_div(len(all_same_sentence_gold), total_gold):.3%}"
        ),
        (
            "Unresolved endpoints: "
            f"{coverage_counts['unresolved_endpoint']}"
        ),
        (
            "Discontinuous endpoints excluded: "
            f"{coverage_counts['discontinuous_endpoint']}"
        ),
        (
            "Sentence assignment failures: "
            f"{coverage_counts['sentence_unresolved']}"
        ),
        "",
        "Semantic label prompts:",
    ]

    for label in native_labels:
        coverage_lines.append(
            f"  {label} -> "
            f"{MACCROBAT_RELATION_PROMPTS[label]!r} "
            f"(gold={relation_type_counts[label]})"
        )

    coverage_text = "\n".join(
        coverage_lines
    ) + "\n"

    print(coverage_text)

    (out_dir / "re_validation_coverage.txt").write_text(
        coverage_text,
        encoding="utf-8",
    )

    model = _load_model()
    if model is None:
        raise RuntimeError(
            "GLiREL could not be loaded."
        )

    all_predictions = set()
    prediction_metadata = {}
    raw_label_counts = Counter()

    for doc_number, doc_id in enumerate(
        document_ids,
        1,
    ):
        print(
            f"[{doc_number}/{len(document_ids)}] "
            f"MACCROBAT validation | {doc_id}"
        )

        info = documents[doc_id]
        sentences = info["sentences"]
        textbounds = info["textbounds"]
        events = info["events"]

        # Prefer event semantics at a trigger span, but retain all ordinary
        # text-bound modifier/value entities needed for MODIFY relations.
        by_span: dict[
            tuple[int, int],
            Endpoint,
        ] = {}

        for tb in textbounds.values():
            if tb.discontinuous:
                continue

            by_span[(tb.start, tb.end)] = Endpoint(
                source_id=tb.ann_id,
                trigger_id=tb.ann_id,
                label=tb.label,
                start=tb.start,
                end=tb.end,
                text=tb.text,
            )

        # Event endpoints replace the same trigger span with the event type.
        for event in events.values():
            endpoint = resolve_endpoint(
                event.ann_id,
                textbounds,
                events,
            )
            if endpoint is None or endpoint.discontinuous:
                continue
            by_span[
                (endpoint.start, endpoint.end)
            ] = endpoint

        endpoints = list(by_span.values())

        for sentence_index, sentence in enumerate(
            sentences
        ):
            sentence_endpoints = [
                endpoint
                for endpoint in endpoints
                if endpoint.start >= sentence.start_char
                and endpoint.end <= sentence.end_char
            ]

            if len(sentence_endpoints) < 2:
                continue

            sentence_tokens = list(sentence)
            tokens = [
                token.text
                for token in sentence_tokens
            ]

            ner_spans = []
            position_map = {}
            valid_endpoints = []

            for endpoint in sentence_endpoints:
                token_span = char_span_to_sentence_tokens(
                    sentence_tokens,
                    endpoint.start,
                    endpoint.end,
                )

                if token_span is None:
                    continue

                start_token, end_token = token_span

                ner_spans.append(
                    [
                        start_token,
                        end_token,
                        endpoint.label,
                        endpoint.text,
                    ]
                )

                position_map[
                    (start_token, end_token + 1)
                ] = endpoint

                valid_endpoints.append(endpoint)

            if len(ner_spans) < 2:
                continue

            raw_relations = model.predict_relations(
                tokens,
                prompt_labels,
                threshold=args.threshold,
                ner=ner_spans,
                top_k=args.top_k,
            )

            for raw in raw_relations:
                raw_label = str(
                    raw.get("label", "")
                ).strip()
                raw_label_counts[raw_label] += 1

                relation_type = predicted_native_label(
                    raw_label
                )

                if relation_type is None:
                    continue

                head = resolve_prediction_endpoint(
                    raw,
                    "head",
                    position_map,
                    valid_endpoints,
                )
                tail = resolve_prediction_endpoint(
                    raw,
                    "tail",
                    position_map,
                    valid_endpoints,
                )

                if head is None or tail is None:
                    continue

                if (
                    head.start == tail.start
                    and head.end == tail.end
                ):
                    continue

                key = (
                    doc_id,
                    *relation_tuple(
                        relation_type,
                        head,
                        tail,
                    ),
                )

                if key in all_predictions:
                    continue

                all_predictions.add(key)

                prediction_metadata[key] = {
                    "doc_id": doc_id,
                    "relation_type": relation_type,
                    "prompt_label": raw_label,
                    "head_text": head.text,
                    "head_label": head.label,
                    "tail_text": tail.text,
                    "tail_label": tail.label,
                    "score": float(
                        raw.get("score", 0.0) or 0.0
                    ),
                    "sentence_text": sentence.text,
                }

    result = score_sets(
        all_same_sentence_gold,
        all_predictions,
    )

    per_relation = []

    for relation_type in native_labels:
        gold_subset = {
            item
            for item in all_same_sentence_gold
            if item[1] == relation_type
        }

        pred_subset = {
            item
            for item in all_predictions
            if item[1] == relation_type
        }

        rel_result = score_sets(
            gold_subset,
            pred_subset,
        )

        per_relation.append(
            {
                "relation_type": relation_type,
                "reference": len(gold_subset),
                "predicted": len(pred_subset),
                "tp": rel_result["tp"],
                "fp": rel_result["fp"],
                "fn": rel_result["fn"],
                "precision": rel_result["precision"],
                "recall": rel_result["recall"],
                "f1": rel_result["f1"],
            }
        )

    macro_precision = safe_div(
        sum(row["precision"] for row in per_relation),
        len(per_relation),
    )
    macro_recall = safe_div(
        sum(row["recall"] for row in per_relation),
        len(per_relation),
    )
    macro_f1 = safe_div(
        sum(row["f1"] for row in per_relation),
        len(per_relation),
    )

    symmetric_gold = {
        (
            item[0],
            *canonical_identical(item[1:]),
        )
        for item in all_same_sentence_gold
    }

    symmetric_pred = {
        (
            item[0],
            *canonical_identical(item[1:]),
        )
        for item in all_predictions
    }

    symmetric_result = score_sets(
        symmetric_gold,
        symmetric_pred,
    )

    # -----------------------------------------------------------------------
    # Save CSV outputs
    # -----------------------------------------------------------------------

    with (
        out_dir / "re_validation_per_relation.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(per_relation[0].keys()),
        )
        writer.writeheader()
        writer.writerows(per_relation)

    coverage_by_type = defaultdict(Counter)

    for info in documents.values():
        for rel_type, status in info[
            "relation_records"
        ]:
            coverage_by_type[
                rel_type
            ]["total"] += 1
            coverage_by_type[
                rel_type
            ][status] += 1

    with (
        out_dir / "re_validation_coverage_by_relation.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        fields = [
            "relation_type",
            "total",
            "same_sentence",
            "cross_sentence",
            "unresolved_endpoint",
            "discontinuous_endpoint",
            "sentence_unresolved",
        ]
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )
        writer.writeheader()

        for relation_type in native_labels:
            c = coverage_by_type[relation_type]
            writer.writerow(
                {
                    "relation_type": relation_type,
                    "total": c["total"],
                    "same_sentence": c["same_sentence"],
                    "cross_sentence": c["cross_sentence"],
                    "unresolved_endpoint": c["unresolved_endpoint"],
                    "discontinuous_endpoint": c["discontinuous_endpoint"],
                    "sentence_unresolved": c["sentence_unresolved"],
                }
            )

    pred_rows = sorted(
        prediction_metadata.values(),
        key=lambda row: (
            row["doc_id"],
            row["relation_type"],
            -row["score"],
        ),
    )

    with (
        out_dir / "re_validation_predictions.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        fields = [
            "doc_id",
            "relation_type",
            "prompt_label",
            "head_text",
            "head_label",
            "tail_text",
            "tail_label",
            "score",
            "sentence_text",
        ]
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )
        writer.writeheader()
        writer.writerows(pred_rows)

    errors = []

    for key in sorted(result["fp_set"]):
        meta = prediction_metadata.get(key, {})
        errors.append(
            {
                "error_type": "FP",
                "doc_id": key[0],
                "relation_type": key[1],
                "head_text": meta.get("head_text", ""),
                "tail_text": meta.get("tail_text", ""),
                "score": meta.get("score", ""),
                "sentence_text": meta.get(
                    "sentence_text",
                    "",
                ),
            }
        )

    for key in sorted(result["fn_set"]):
        meta = gold_metadata.get(key, {})
        errors.append(
            {
                "error_type": "FN",
                "doc_id": key[0],
                "relation_type": key[1],
                "head_text": meta.get("head_text", ""),
                "tail_text": meta.get("tail_text", ""),
                "score": "",
                "sentence_text": meta.get(
                    "sentence_text",
                    "",
                ),
            }
        )

    with (
        out_dir / "re_validation_errors.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        fields = [
            "error_type",
            "doc_id",
            "relation_type",
            "head_text",
            "tail_text",
            "score",
            "sentence_text",
        ]
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )
        writer.writeheader()
        writer.writerows(errors)

    with (
        out_dir / "re_validation_raw_label_counts.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.writer(f)
        writer.writerow(
            ["raw_glirel_label", "count"]
        )
        for label, count in raw_label_counts.most_common():
            writer.writerow([label, count])

    # -----------------------------------------------------------------------
    # Human-readable summary
    # -----------------------------------------------------------------------

    summary = [
        "=== MACCROBAT RE VALIDATION — SEMANTIC PROMPTS ===",
        "",
        f"Validation documents: {len(document_ids)}",
        f"Threshold: {args.threshold}",
        f"top_k: {args.top_k}",
        (
            "Same-sentence gold relations: "
            f"{len(all_same_sentence_gold)}"
        ),
        f"Predicted relations: {len(all_predictions)}",
        "",
        "PRIMARY — SAME-SENTENCE, DIRECTIONAL",
        (
            f"P={result['precision']:.3f} "
            f"R={result['recall']:.3f} "
            f"F1={result['f1']:.3f} "
            f"(TP={result['tp']} "
            f"FP={result['fp']} "
            f"FN={result['fn']})"
        ),
        (
            f"Macro P={macro_precision:.3f} "
            f"R={macro_recall:.3f} "
            f"F1={macro_f1:.3f}"
        ),
        "",
        "SECONDARY — IDENTICAL AS SYMMETRIC",
        (
            f"P={symmetric_result['precision']:.3f} "
            f"R={symmetric_result['recall']:.3f} "
            f"F1={symmetric_result['f1']:.3f}"
        ),
        "",
        "PER RELATION",
    ]

    for row in per_relation:
        summary.append(
            f"{row['relation_type']:<15} "
            f"N={row['reference']:<5} "
            f"Pred={row['predicted']:<5} "
            f"P={row['precision']:.3f} "
            f"R={row['recall']:.3f} "
            f"F1={row['f1']:.3f} "
            f"(TP={row['tp']} "
            f"FP={row['fp']} "
            f"FN={row['fn']})"
        )

    summary.extend(
        [
            "",
            "RAW GLiREL LABEL COUNTS",
        ]
    )

    for label, count in raw_label_counts.most_common():
        summary.append(
            f"{label}: {count}"
        )

    summary_text = "\n".join(summary) + "\n"

    (out_dir / "re_validation_summary.txt").write_text(
        summary_text,
        encoding="utf-8",
    )

    print()
    print(summary_text)
    print(
        f"Results written to: {out_dir}"
    )


if __name__ == "__main__":
    main()
