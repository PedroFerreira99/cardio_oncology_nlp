from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from loguru import logger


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
# Parsing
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

    parsed_segments = []
    for segment in segments:
        values = segment.split()
        if len(values) != 2:
            return None
        try:
            start = int(values[0])
            end = int(values[1])
        except ValueError:
            return None
        parsed_segments.append((start, end))

    if not parsed_segments:
        return None

    # GLiREL requires a contiguous span. For discontinuous annotations we keep
    # the outer extent for inventory purposes, but relations using them are
    # excluded from the primary evaluable set and reported separately.
    start = min(x[0] for x in parsed_segments)
    end = max(x[1] for x in parsed_segments)

    return TextBound(
        ann_id=ann_id,
        label=label,
        start=start,
        end=end,
        text=text,
        discontinuous=len(parsed_segments) > 1,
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
        if ":" not in token:
            continue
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
    Resolve a BRAT relation endpoint.

    MACCROBAT relations may target either a text-bound annotation (T...) or an
    event (E...). Event endpoints are resolved to their trigger text-bound
    annotation.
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

        # Use the event type as the endpoint label. In MACCROBAT this is the
        # semantic type of the event whose trigger span is supplied to GLiREL.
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
# spaCy / GLiREL helpers
# ---------------------------------------------------------------------------

def relation_prompt_label(native_label: str) -> str:
    """
    Convert a corpus relation label into a human-readable GLiREL prompt label.

    Examples:
      SUB_PROCEDURE -> "sub procedure"
      CAUSE         -> "cause"
    """
    return native_label.lower().replace("_", " ").strip()


def native_relation_label(predicted_label: str) -> str:
    return predicted_label.strip().upper().replace("-", "_").replace(" ", "_")


def sentence_index_for_span(
    sentences,
    start: int,
    end: int,
) -> int | None:
    for idx, sent in enumerate(sentences):
        if start >= sent.start_char and end <= sent.end_char:
            return idx
    return None


def char_span_to_sentence_tokens(
    sentence_tokens,
    start: int,
    end: int,
) -> tuple[int, int] | None:
    """
    Convert global character offsets to sentence-local GLiREL NER token spans.

    GLiREL NER input uses an inclusive end token index.
    """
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
    """
    Resolve GLiREL endpoints by token position first.

    Text fallback is used only when the surface form is unique in the current
    sentence, preventing repeated mentions from being matched arbitrarily.
    """
    pos = raw.get(f"{prefix}_pos")

    if isinstance(pos, (list, tuple)) and len(pos) == 2:
        try:
            key = (int(pos[0]), int(pos[1]))
            endpoint = position_map.get(key)
            if endpoint is not None:
                return endpoint
        except (TypeError, ValueError):
            pass

    surface = joined_text(raw.get(f"{prefix}_text")).strip()

    if not surface:
        return None

    matches = [
        e for e in sentence_endpoints
        if e.text == surface
    ]

    if len(matches) == 1:
        return matches[0]

    return None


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


def canonical_tuple(item: tuple, identical_symmetric: bool) -> tuple:
    """
    Optional symmetry-aware representation for IDENTICAL only.

    The primary reported metric remains directional. This secondary form is
    written so the effect of treating IDENTICAL as symmetric can be inspected
    without rerunning inference.
    """
    relation_type, hs, he, ts, te = item

    if identical_symmetric and relation_type == "IDENTICAL":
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
    f1 = safe_div(2 * precision * recall, precision + recall)
    return precision, recall, f1


def score_sets(gold: set[tuple], pred: set[tuple]):
    tp_set = gold & pred
    fp_set = pred - gold
    fn_set = gold - pred

    p, r, f1 = prf(
        len(tp_set),
        len(fp_set),
        len(fn_set),
    )

    return {
        "tp": len(tp_set),
        "fp": len(fp_set),
        "fn": len(fn_set),
        "precision": p,
        "recall": r,
        "f1": f1,
        "tp_set": tp_set,
        "fp_set": fp_set,
        "fn_set": fn_set,
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Final GLiREL evaluation on the native MACCROBAT relation "
            "annotations using the frozen NER test document split."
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
            "re_maccrobat_final_oracle"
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

    # Reuse the exact model loader and lightweight spaCy configuration from
    # the production adapter. The production relation taxonomy is NOT changed.
    from src.adapters.re.glirel_re import (
        _load_model,
        _load_spacy,
    )

    data_dir = (
        (root / args.data).resolve()
        if not Path(args.data).is_absolute()
        else Path(args.data)
    )

    split_path = (
        (root / args.split).resolve()
        if not Path(args.split).is_absolute()
        else Path(args.split)
    )

    out_dir = (
        (root / args.output_dir).resolve()
        if not Path(args.output_dir).is_absolute()
        else Path(args.output_dir)
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    split = json.loads(
        split_path.read_text(encoding="utf-8")
    )
    test_ids = split["test_doc_ids"]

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
        for doc_id in test_ids
        if doc_id not in text_by_id
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} test documents: "
            f"{missing[:10]}"
        )

    # -----------------------------------------------------------------------
    # First pass: resolve the corpus gold standard and determine its taxonomy.
    # -----------------------------------------------------------------------

    nlp = _load_spacy()

    documents = {}
    relation_type_counts = Counter()
    coverage_counts = Counter()

    all_resolved_gold: set[tuple] = set()
    all_same_sentence_gold: set[tuple] = set()

    gold_metadata = {}

    for doc_id in test_ids:
        txt_path = text_by_id[doc_id]
        ann_path = txt_path.with_suffix(".ann")

        text = txt_path.read_text(encoding="utf-8")
        doc = nlp(text)
        sentences = list(doc.sents)

        textbounds, events, relations = parse_ann(ann_path)

        relation_records = []

        coverage_counts["total_gold_relations"] += len(relations)

        for rel in relations:
            relation_type_counts[rel.relation_type] += 1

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
                coverage_counts["unresolved_endpoint"] += 1
                relation_records.append(
                    {
                        "relation": rel,
                        "head": head,
                        "tail": tail,
                        "status": "unresolved_endpoint",
                        "sentence_index": None,
                    }
                )
                continue

            if head.discontinuous or tail.discontinuous:
                coverage_counts["discontinuous_endpoint"] += 1
                relation_records.append(
                    {
                        "relation": rel,
                        "head": head,
                        "tail": tail,
                        "status": "discontinuous_endpoint",
                        "sentence_index": None,
                    }
                )
                continue

            h_sentence = sentence_index_for_span(
                sentences,
                head.start,
                head.end,
            )
            t_sentence = sentence_index_for_span(
                sentences,
                tail.start,
                tail.end,
            )

            if h_sentence is None or t_sentence is None:
                coverage_counts["sentence_unresolved"] += 1
                relation_records.append(
                    {
                        "relation": rel,
                        "head": head,
                        "tail": tail,
                        "status": "sentence_unresolved",
                        "sentence_index": None,
                    }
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

            if h_sentence != t_sentence:
                coverage_counts["cross_sentence"] += 1
                relation_records.append(
                    {
                        "relation": rel,
                        "head": head,
                        "tail": tail,
                        "status": "cross_sentence",
                        "sentence_index": None,
                    }
                )
                continue

            coverage_counts["same_sentence"] += 1
            all_same_sentence_gold.add(global_key)

            relation_records.append(
                {
                    "relation": rel,
                    "head": head,
                    "tail": tail,
                    "status": "same_sentence",
                    "sentence_index": h_sentence,
                }
            )

            gold_metadata[global_key] = {
                "doc_id": doc_id,
                "relation_id": rel.ann_id,
                "relation_type": rel.relation_type,
                "head_text": head.text,
                "head_start": head.start,
                "head_end": head.end,
                "tail_text": tail.text,
                "tail_start": tail.start,
                "tail_end": tail.end,
                "sentence_index": h_sentence,
                "sentence_text": sentences[h_sentence].text,
            }

        documents[doc_id] = {
            "text": text,
            "doc": doc,
            "sentences": sentences,
            "textbounds": textbounds,
            "events": events,
            "relations": relations,
            "relation_records": relation_records,
        }

    native_labels = sorted(relation_type_counts)
    prompt_labels = [
        relation_prompt_label(label)
        for label in native_labels
    ]

    # -----------------------------------------------------------------------
    # Coverage report before model inference.
    # -----------------------------------------------------------------------

    total_gold = coverage_counts["total_gold_relations"]
    same_sentence = coverage_counts["same_sentence"]
    cross_sentence = coverage_counts["cross_sentence"]

    resolved_total = len(all_resolved_gold)

    coverage_lines = [
        "MACCROBAT RELATION EXTRACTION — EVALUATION COVERAGE",
        "",
        f"Test documents: {len(test_ids)}",
        f"Gold relations: {total_gold}",
        f"Resolved contiguous relations: {resolved_total}",
        f"Same-sentence relations: {same_sentence}",
        f"Cross-sentence relations: {cross_sentence}",
        (
            "Same-sentence share of all gold: "
            f"{safe_div(same_sentence, total_gold):.3%}"
        ),
        (
            "Same-sentence share of resolved gold: "
            f"{safe_div(same_sentence, resolved_total):.3%}"
        ),
        f"Unresolved endpoints: {coverage_counts['unresolved_endpoint']}",
        (
            "Discontinuous endpoints excluded: "
            f"{coverage_counts['discontinuous_endpoint']}"
        ),
        (
            "Sentence assignment failures: "
            f"{coverage_counts['sentence_unresolved']}"
        ),
        "",
        "Native relation taxonomy:",
    ]

    for label in native_labels:
        coverage_lines.append(
            f"  {label}: {relation_type_counts[label]}"
        )

    coverage_text = "\n".join(coverage_lines) + "\n"

    (out_dir / "re_coverage_summary.txt").write_text(
        coverage_text,
        encoding="utf-8",
    )

    print(coverage_text)

    # -----------------------------------------------------------------------
    # GLiREL inference.
    # -----------------------------------------------------------------------

    model = _load_model()

    if model is None:
        raise RuntimeError(
            "GLiREL could not be loaded. Evaluation aborted."
        )

    all_predictions: set[tuple] = set()
    prediction_metadata = {}

    for doc_number, doc_id in enumerate(test_ids, 1):
        print(
            f"[{doc_number}/{len(test_ids)}] "
            f"MACCROBAT RE | {doc_id}"
        )

        info = documents[doc_id]
        sentences = info["sentences"]
        textbounds = info["textbounds"]
        events = info["events"]

        # Build one unique endpoint inventory per character span + label.
        # All text-bound annotations are made available to the model. Event
        # triggers are also represented using their event type.
        endpoint_candidates: dict[tuple, Endpoint] = {}

        for tb in textbounds.values():
            if tb.discontinuous:
                continue

            endpoint = Endpoint(
                source_id=tb.ann_id,
                trigger_id=tb.ann_id,
                label=tb.label,
                start=tb.start,
                end=tb.end,
                text=tb.text,
                discontinuous=False,
            )
            endpoint_candidates[
                (
                    endpoint.start,
                    endpoint.end,
                    endpoint.label,
                )
            ] = endpoint

        for event in events.values():
            endpoint = resolve_endpoint(
                event.ann_id,
                textbounds,
                events,
            )
            if endpoint is None or endpoint.discontinuous:
                continue

            endpoint_candidates[
                (
                    endpoint.start,
                    endpoint.end,
                    endpoint.label,
                )
            ] = endpoint

        endpoints = list(endpoint_candidates.values())

        for sentence_index, sentence in enumerate(sentences):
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
            position_map: dict[
                tuple[int, int],
                Endpoint,
            ] = {}

            valid_endpoints = []

            for endpoint in sentence_endpoints:
                token_span = char_span_to_sentence_tokens(
                    sentence_tokens,
                    endpoint.start,
                    endpoint.end,
                )

                if token_span is None:
                    continue

                start_token, end_token_inclusive = token_span

                ner_spans.append(
                    [
                        start_token,
                        end_token_inclusive,
                        endpoint.label,
                        endpoint.text,
                    ]
                )

                # GLiREL output uses the observed exclusive end position.
                position_map[
                    (
                        start_token,
                        end_token_inclusive + 1,
                    )
                ] = endpoint

                valid_endpoints.append(endpoint)

            if len(ner_spans) < 2:
                continue

            try:
                raw_relations = model.predict_relations(
                    tokens,
                    prompt_labels,
                    threshold=args.threshold,
                    ner=ner_spans,
                    top_k=args.top_k,
                )
            except Exception as exc:
                logger.exception(
                    "GLiREL failed for "
                    f"{doc_id}, sentence {sentence_index}: {exc}"
                )
                raise

            for raw in raw_relations:
                predicted_prompt_label = str(
                    raw.get("label", "")
                ).strip()

                relation_type = native_relation_label(
                    predicted_prompt_label
                )

                if relation_type not in relation_type_counts:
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
                    "head_text": head.text,
                    "head_label": head.label,
                    "head_start": head.start,
                    "head_end": head.end,
                    "tail_text": tail.text,
                    "tail_label": tail.label,
                    "tail_start": tail.start,
                    "tail_end": tail.end,
                    "score": float(
                        raw.get("score", 0.0) or 0.0
                    ),
                    "sentence_index": sentence_index,
                    "sentence_text": sentence.text,
                }

    # -----------------------------------------------------------------------
    # Primary directional same-sentence evaluation.
    # -----------------------------------------------------------------------

    same_sentence_result = score_sets(
        all_same_sentence_gold,
        all_predictions,
    )

    # Effective corpus-level result: cross-sentence resolved gold relations
    # are counted as false negatives because the production design does not
    # attempt cross-sentence relation extraction.
    resolved_result = score_sets(
        all_resolved_gold,
        all_predictions,
    )

    # Secondary check treating IDENTICAL as symmetric.
    symmetric_gold = {
        (
            item[0],
            *canonical_tuple(
                item[1:],
                identical_symmetric=True,
            ),
        )
        for item in all_same_sentence_gold
    }

    symmetric_pred = {
        (
            item[0],
            *canonical_tuple(
                item[1:],
                identical_symmetric=True,
            ),
        )
        for item in all_predictions
    }

    symmetric_result = score_sets(
        symmetric_gold,
        symmetric_pred,
    )

    # -----------------------------------------------------------------------
    # Per-relation scores on same-sentence evaluable gold.
    # -----------------------------------------------------------------------

    per_relation_rows = []

    for relation_type in native_labels:
        gold_subset = {
            x for x in all_same_sentence_gold
            if x[1] == relation_type
        }

        pred_subset = {
            x for x in all_predictions
            if x[1] == relation_type
        }

        result = score_sets(
            gold_subset,
            pred_subset,
        )

        per_relation_rows.append(
            {
                "relation_type": relation_type,
                "reference": len(gold_subset),
                "predicted": len(pred_subset),
                "tp": result["tp"],
                "fp": result["fp"],
                "fn": result["fn"],
                "precision": result["precision"],
                "recall": result["recall"],
                "f1": result["f1"],
            }
        )

    macro_precision = safe_div(
        sum(row["precision"] for row in per_relation_rows),
        len(per_relation_rows),
    )
    macro_recall = safe_div(
        sum(row["recall"] for row in per_relation_rows),
        len(per_relation_rows),
    )
    macro_f1 = safe_div(
        sum(row["f1"] for row in per_relation_rows),
        len(per_relation_rows),
    )

    # -----------------------------------------------------------------------
    # Save outputs.
    # -----------------------------------------------------------------------

    overall_rows = [
        {
            "scope": "same_sentence_directional",
            "reference": len(all_same_sentence_gold),
            "predicted": len(all_predictions),
            "tp": same_sentence_result["tp"],
            "fp": same_sentence_result["fp"],
            "fn": same_sentence_result["fn"],
            "precision": same_sentence_result["precision"],
            "recall": same_sentence_result["recall"],
            "f1": same_sentence_result["f1"],
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
        },
        {
            "scope": "same_sentence_identical_symmetric",
            "reference": len(symmetric_gold),
            "predicted": len(symmetric_pred),
            "tp": symmetric_result["tp"],
            "fp": symmetric_result["fp"],
            "fn": symmetric_result["fn"],
            "precision": symmetric_result["precision"],
            "recall": symmetric_result["recall"],
            "f1": symmetric_result["f1"],
            "macro_precision": "",
            "macro_recall": "",
            "macro_f1": "",
        },
        {
            "scope": "all_resolved_gold_effective",
            "reference": len(all_resolved_gold),
            "predicted": len(all_predictions),
            "tp": resolved_result["tp"],
            "fp": resolved_result["fp"],
            "fn": resolved_result["fn"],
            "precision": resolved_result["precision"],
            "recall": resolved_result["recall"],
            "f1": resolved_result["f1"],
            "macro_precision": "",
            "macro_recall": "",
            "macro_f1": "",
        },
    ]

    with (out_dir / "re_overall.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(overall_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(overall_rows)

    with (out_dir / "re_per_relation.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(per_relation_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(per_relation_rows)

    prediction_rows = sorted(
        prediction_metadata.values(),
        key=lambda x: (
            x["doc_id"],
            x["sentence_index"],
            x["head_start"],
            x["tail_start"],
            x["relation_type"],
        ),
    )

    with (out_dir / "re_predictions.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        fields = [
            "doc_id",
            "sentence_index",
            "relation_type",
            "head_text",
            "head_label",
            "head_start",
            "head_end",
            "tail_text",
            "tail_label",
            "tail_start",
            "tail_end",
            "score",
            "sentence_text",
        ]
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )
        writer.writeheader()
        writer.writerows(prediction_rows)

    # Error analysis rows.
    error_rows = []

    for key in sorted(same_sentence_result["fp_set"]):
        meta = prediction_metadata.get(key, {})
        error_rows.append(
            {
                "error_type": "FP",
                "doc_id": key[0],
                "relation_type": key[1],
                "head_start": key[2],
                "head_end": key[3],
                "tail_start": key[4],
                "tail_end": key[5],
                "head_text": meta.get("head_text", ""),
                "tail_text": meta.get("tail_text", ""),
                "score": meta.get("score", ""),
                "sentence_text": meta.get("sentence_text", ""),
            }
        )

    for key in sorted(same_sentence_result["fn_set"]):
        meta = gold_metadata.get(key, {})
        error_rows.append(
            {
                "error_type": "FN",
                "doc_id": key[0],
                "relation_type": key[1],
                "head_start": key[2],
                "head_end": key[3],
                "tail_start": key[4],
                "tail_end": key[5],
                "head_text": meta.get("head_text", ""),
                "tail_text": meta.get("tail_text", ""),
                "score": "",
                "sentence_text": meta.get("sentence_text", ""),
            }
        )

    with (out_dir / "re_errors.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        fields = [
            "error_type",
            "doc_id",
            "relation_type",
            "head_start",
            "head_end",
            "tail_start",
            "tail_end",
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
        writer.writerows(error_rows)

    # Coverage by relation type: total, same sentence, cross sentence.
    coverage_by_type = defaultdict(
        lambda: Counter()
    )

    for doc_id, info in documents.items():
        for record in info["relation_records"]:
            rel_type = record["relation"].relation_type
            coverage_by_type[rel_type]["total"] += 1
            coverage_by_type[rel_type][record["status"]] += 1

    with (out_dir / "re_coverage_by_relation.csv").open(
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

    # Human-readable final summary.
    summary_lines = [
        "=== FINAL MACCROBAT RELATION EXTRACTION ===",
        "",
        f"Test documents: {len(test_ids)}",
        f"Threshold: {args.threshold}",
        f"top_k: {args.top_k}",
        f"Native labels: {', '.join(native_labels)}",
        "",
        "COVERAGE",
        f"Gold relations: {total_gold}",
        f"Resolved contiguous gold: {resolved_total}",
        f"Same-sentence gold: {len(all_same_sentence_gold)}",
        f"Cross-sentence gold: {cross_sentence}",
        (
            "Same-sentence coverage: "
            f"{safe_div(len(all_same_sentence_gold), total_gold):.3%}"
        ),
        "",
        "PRIMARY — SAME-SENTENCE, DIRECTIONAL",
        (
            f"P={same_sentence_result['precision']:.3f} "
            f"R={same_sentence_result['recall']:.3f} "
            f"F1={same_sentence_result['f1']:.3f} "
            f"(TP={same_sentence_result['tp']} "
            f"FP={same_sentence_result['fp']} "
            f"FN={same_sentence_result['fn']})"
        ),
        (
            f"Macro P={macro_precision:.3f} "
            f"R={macro_recall:.3f} "
            f"F1={macro_f1:.3f}"
        ),
        "",
        "SECONDARY — IDENTICAL TREATED AS SYMMETRIC",
        (
            f"P={symmetric_result['precision']:.3f} "
            f"R={symmetric_result['recall']:.3f} "
            f"F1={symmetric_result['f1']:.3f}"
        ),
        "",
        "EFFECTIVE — ALL RESOLVED GOLD",
        (
            f"P={resolved_result['precision']:.3f} "
            f"R={resolved_result['recall']:.3f} "
            f"F1={resolved_result['f1']:.3f} "
            f"(TP={resolved_result['tp']} "
            f"FP={resolved_result['fp']} "
            f"FN={resolved_result['fn']})"
        ),
        "",
        "PER RELATION",
    ]

    for row in per_relation_rows:
        summary_lines.append(
            f"{row['relation_type']:<15} "
            f"N={row['reference']:<5} "
            f"P={row['precision']:.3f} "
            f"R={row['recall']:.3f} "
            f"F1={row['f1']:.3f} "
            f"(TP={row['tp']} FP={row['fp']} FN={row['fn']})"
        )

    summary = "\n".join(summary_lines) + "\n"

    (out_dir / "re_final_summary.txt").write_text(
        summary,
        encoding="utf-8",
    )

    print()
    print(summary)
    print(f"Results written to: {out_dir}")


if __name__ == "__main__":
    main()
