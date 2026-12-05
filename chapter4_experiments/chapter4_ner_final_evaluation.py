from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path


# Mapping documented in the dissertation's type-schema table.
GOLD_LABEL_MAP = {
    "Disease_disorder": "diagnóstico",
    "Medication": "medicamento",
    "Administration": "medicamento",
    "Therapeutic_procedure": "procedimento",
    "Diagnostic_procedure": "exame",
    "Lab_value": "exame",
    "Sign_symptom": "achado_clinico",
    "Biological_attribute": "achado_clinico",
    "Clinical_event": "achado_clinico",
    "Severity": "achado_clinico",
    "Outcome": "achado_clinico",
    "Detailed_description": "achado_clinico",
    "Biological_structure": "achado_clinico",
}


DISPLAY = {
    "diagnóstico": "Diagnosis",
    "medicamento": "Medication",
    "procedimento": "Procedure",
    "exame": "Examination",
    "achado_clinico": "Clinical finding",
    "tipo_cancro": "Cancer type",
    "cardiotoxicidade": "Cardiotoxicity",
}


# Entity types with a direct quantitative reference mapping in MACCROBAT.
REFERENCE_TYPES = [
    "diagnóstico",
    "medicamento",
    "procedimento",
    "exame",
    "achado_clinico",
]


# These types can be produced by the system, but MACCROBAT does not provide
# directly corresponding reference categories for quantitative scoring.
UNSUPPORTED_REFERENCE_TYPES = [
    "tipo_cancro",
    "cardiotoxicidade",
]


ALL_SYSTEM_TYPES = REFERENCE_TYPES + UNSUPPORTED_REFERENCE_TYPES


def safe_name(name: str) -> str:
    return (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
    )


def metrics(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def overlap(a: dict, b: dict) -> int:
    if (
        a["start"] is None
        or a["end"] is None
        or b["start"] is None
        or b["end"] is None
    ):
        return 0

    return max(
        0,
        min(a["end"], b["end"])
        - max(a["start"], b["start"]),
    )


def match_entities(
    gold: list[dict],
    pred: list[dict],
    criterion: str,
):
    """
    One-to-one matching.

    Exact requires identical boundaries and type.
    Overlap requires the same type and at least one overlapping character.

    Candidate pairs are greedily assigned by strongest overlap/exactness,
    preserving the evaluation logic already used in the project.
    """

    candidates = []

    for gi, g in enumerate(gold):
        for pi, p in enumerate(pred):

            if g["label"] != p["label"]:
                continue

            if criterion == "exact":

                if (
                    g["start"] == p["start"]
                    and g["end"] == p["end"]
                ):
                    candidates.append(
                        (
                            10**9,
                            p.get("confidence", 0.0),
                            gi,
                            pi,
                        )
                    )

            else:

                ov = overlap(g, p)

                if ov > 0:
                    candidates.append(
                        (
                            ov,
                            p.get("confidence", 0.0),
                            gi,
                            pi,
                        )
                    )

    candidates.sort(reverse=True)

    used_g = set()
    used_p = set()
    pairs = []

    for _, _, gi, pi in candidates:

        if gi in used_g or pi in used_p:
            continue

        used_g.add(gi)
        used_p.add(pi)
        pairs.append((gi, pi))

    return pairs, used_g, used_p


def read_gold_for_document(
    ann_path: Path,
    text: str,
    report_id: str,
) -> list[dict]:

    gold = []

    for line in ann_path.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines():

        if not line.startswith("T"):
            continue

        parts = line.split("\t")

        if len(parts) < 3:
            continue

        spec = parts[1].split()

        if len(spec) < 3:
            continue

        source_label = spec[0]
        target = GOLD_LABEL_MAP.get(source_label)

        if target is None:
            continue

        # Mirrors the project's existing BRAT reading logic:
        # first start offset + final end offset.
        try:
            start = int(spec[1])
            end = int(spec[-1])

        except ValueError:
            continue

        if (
            start < 0
            or end > len(text)
            or end <= start
        ):
            continue

        gold.append(
            {
                "report_id": report_id,
                "start": start,
                "end": end,
                "label": target,
                "text": text[start:end],
                "source_label": source_label,
            }
        )

    return gold


def prediction_to_dict(
    ent,
    report_id: str,
) -> dict | None:

    label = (
        ent.entity_type.value
        if hasattr(ent.entity_type, "value")
        else str(ent.entity_type)
    )

    if (
        label == "outro"
        or label not in ALL_SYSTEM_TYPES
    ):
        return None

    return {
        "report_id": report_id,
        "start": ent.start,
        "end": ent.end,
        "label": label,
        "text": ent.text,
        "confidence": float(ent.confidence),
        "source": ent.source or "",
    }


def combine_ensemble(
    entities: list,
    threshold: float = 0.40,
):
    """
    Mirrors EnsembleNERAdapter._resolve_overlaps for the
    highest-confidence strategy, using predictions already computed by
    the adapted GLiNER and biomedical transformer.

    Repeated mentions at different character positions are preserved.
    """

    all_entities = [
        e
        for e in entities
        if e.confidence >= threshold
    ]

    if not all_entities:
        return []

    with_offsets = [
        e
        for e in all_entities
        if e.start is not None
        and e.end is not None
    ]

    without_offsets = [
        e
        for e in all_entities
        if e.start is None
        or e.end is None
    ]

    with_offsets.sort(
        key=lambda e: (
            e.start,
            -e.confidence,
        )
    )

    resolved = []

    for ent in with_offsets:

        overlaps = [
            e
            for e in resolved
            if (
                e.start is not None
                and e.end is not None
                and ent.start < e.end
                and ent.end > e.start
                and e.entity_type == ent.entity_type
            )
        ]

        if not overlaps:
            resolved.append(ent)
            continue

        max_conf = max(
            e.confidence
            for e in overlaps
        )

        if ent.confidence > max_conf:

            for ov in overlaps:
                resolved.remove(ov)

            resolved.append(ent)

    # Predictions without offsets cannot participate correctly in span-level
    # evaluation. Preserve the fallback behaviour without collapsing types.
    existing_text_type = {
        (
            e.text.lower().strip(),
            e.entity_type,
        )
        for e in resolved
    }

    for ent in without_offsets:

        key = (
            ent.text.lower().strip(),
            ent.entity_type,
        )

        if key in existing_text_type:
            continue

        resolved.append(ent)
        existing_text_type.add(key)

    # Final duplicate protection at mention/span level.
    # Identical text at different positions must remain as separate entities.
    seen = set()
    unique = []

    for ent in resolved:

        if (
            ent.start is not None
            and ent.end is not None
        ):
            key = (
                ent.start,
                ent.end,
                ent.entity_type,
            )

        else:
            key = (
                None,
                None,
                ent.text.lower().strip(),
                ent.entity_type,
            )

        if key in seen:
            continue

        seen.add(key)
        unique.append(ent)

    return unique


def write_csv(
    path: Path,
    rows: list[dict],
    fieldnames: list[str],
):
    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(rows)


def score_model(
    gold_by_doc,
    pred_by_doc,
    criterion: str,
):
    """
    Score only the entity types for which MACCROBAT provides a directly
    corresponding reference category.

    Cancer type and cardiotoxicity remain available as system outputs, but
    they are excluded from the primary MACCROBAT Precision/Recall/F1 because
    there is no directly corresponding gold category in this evaluation.
    """

    totals = {
        "tp": 0,
        "fp": 0,
        "fn": 0,
    }

    per_type = {
        entity_type: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }
        for entity_type in REFERENCE_TYPES
    }

    per_doc = {}
    matched_gold_ids = set()
    false_negatives = []
    false_positives = []

    for doc_id in sorted(gold_by_doc):

        gold = [
            g
            for g in gold_by_doc[doc_id]
            if g["label"] in REFERENCE_TYPES
        ]

        pred = [
            p
            for p in pred_by_doc.get(
                doc_id,
                [],
            )
            if p["label"] in REFERENCE_TYPES
        ]

        pairs, used_g, used_p = match_entities(
            gold,
            pred,
            criterion,
        )

        tp = len(pairs)
        fp = len(pred) - len(used_p)
        fn = len(gold) - len(used_g)

        totals["tp"] += tp
        totals["fp"] += fp
        totals["fn"] += fn

        per_doc[doc_id] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

        for gi, pi in pairs:

            g = gold[gi]

            per_type[
                g["label"]
            ]["tp"] += 1

            matched_gold_ids.add(
                (
                    doc_id,
                    gi,
                )
            )

        for gi, g in enumerate(gold):

            if gi not in used_g:

                per_type[
                    g["label"]
                ]["fn"] += 1

                false_negatives.append(g)

        for pi, p in enumerate(pred):

            if pi not in used_p:

                per_type[
                    p["label"]
                ]["fp"] += 1

                false_positives.append(p)

    overall = metrics(**totals)

    type_rows = []

    for entity_type in REFERENCE_TYPES:

        m = metrics(
            **per_type[entity_type]
        )

        type_rows.append(
            {
                "entity_type":
                    DISPLAY[entity_type],

                "internal_type":
                    entity_type,

                "reference":
                    (
                        per_type[entity_type]["tp"]
                        + per_type[entity_type]["fn"]
                    ),

                **m,
            }
        )

    return (
        overall,
        type_rows,
        per_doc,
        matched_gold_ids,
        false_negatives,
        false_positives,
    )


def percentile(values, q):
    if not values:
        return 0.0

    vals = sorted(values)
    pos = (len(vals) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)

    if lo == hi:
        return vals[lo]

    return (
        vals[lo] * (hi - pos)
        + vals[hi] * (pos - lo)
    )


def bootstrap_ci(
    per_doc: dict,
    n_boot: int = 1000,
    seed: int = 42,
):
    rng = random.Random(seed)
    doc_ids = sorted(per_doc)

    ps = []
    rs = []
    fs = []

    for _ in range(n_boot):

        sample = [
            rng.choice(doc_ids)
            for _ in doc_ids
        ]

        tp = sum(
            per_doc[d]["tp"]
            for d in sample
        )

        fp = sum(
            per_doc[d]["fp"]
            for d in sample
        )

        fn = sum(
            per_doc[d]["fn"]
            for d in sample
        )

        m = metrics(
            tp,
            fp,
            fn,
        )

        ps.append(m["precision"])
        rs.append(m["recall"])
        fs.append(m["f1"])

    return {
        "precision_low":
            percentile(ps, 0.025),

        "precision_high":
            percentile(ps, 0.975),

        "recall_low":
            percentile(rs, 0.025),

        "recall_high":
            percentile(rs, 0.975),

        "f1_low":
            percentile(fs, 0.025),

        "f1_high":
            percentile(fs, 0.975),
    }


def latex_escape(s: str) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
    )


def overall_tex(
    path: Path,
    title: str,
    label: str,
    rows: list[dict],
):
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{title}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        (
            r"\textbf{Approach} & "
            r"\textbf{Precision} & "
            r"\textbf{Recall} & "
            r"\textbf{F1-score} \\"
        ),
        r"\midrule",
    ]

    for row in rows:

        lines.append(
            f"{latex_escape(row['approach'])} & "
            f"{row['precision']:.3f} & "
            f"{row['recall']:.3f} & "
            f"{row['f1']:.3f} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def per_type_tex(
    path: Path,
    exact_rows: list[dict],
    overlap_rows: list[dict],
    caption_prefix: str,
):
    by_exact = {
        row["internal_type"]: row
        for row in exact_rows
    }

    by_overlap = {
        row["internal_type"]: row
        for row in overlap_rows
    }

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (
            rf"\caption{{{caption_prefix} ensemble NER "
            r"performance by entity type.}"
        ),
        r"\label{tab:ner_final_per_type}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        (
            r"\textbf{Entity type} & "
            r"\textbf{Ref.} & "
            r"\textbf{Exact F1} & "
            r"\textbf{Overlap P/R} & "
            r"\textbf{Overlap F1} \\"
        ),
        r"\midrule",
    ]

    for entity_type in REFERENCE_TYPES:

        exact = by_exact[entity_type]
        relaxed = by_overlap[entity_type]

        lines.append(
            f"{DISPLAY[entity_type]} & "
            f"{exact['reference']} & "
            f"{exact['f1']:.3f} & "
            f"{relaxed['precision']:.3f}/"
            f"{relaxed['recall']:.3f} & "
            f"{relaxed['f1']:.3f} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "NER evaluation on the fixed MACCROBAT "
            "train/validation/test split."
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
        "--model-path",
        default=(
            "models/"
            "gliner-cardio-oncology-final/"
            "final"
        ),
    )

    parser.add_argument(
        "--project-root",
        default=".",
    )

    parser.add_argument(
        "--partition",
        choices=[
            "validation",
            "test",
        ],
        default="test",
    )

    parser.add_argument(
        "--output-dir",
        default=None,
    )

    parser.add_argument(
        "--bootstrap",
        type=int,
        default=1000,
    )

    args = parser.parse_args()

    project_root = Path(
        args.project_root
    ).resolve()

    sys.path.insert(
        0,
        str(project_root),
    )

    data_dir = (
        (project_root / args.data).resolve()
        if not Path(args.data).is_absolute()
        else Path(args.data)
    )

    split_path = (
        (project_root / args.split).resolve()
        if not Path(args.split).is_absolute()
        else Path(args.split)
    )

    model_path = (
        (project_root / args.model_path).resolve()
        if not Path(args.model_path).is_absolute()
        else Path(args.model_path)
    )

    if args.output_dir:

        out_dir = (
            (project_root / args.output_dir).resolve()
            if not Path(args.output_dir).is_absolute()
            else Path(args.output_dir)
        )

    else:

        output_name = (
            "validation_fixed"
            if args.partition == "validation"
            else "heldout_fixed"
        )

        out_dir = (
            project_root
            / "chapter4_results"
            / "ner_final"
            / output_name
        ).resolve()

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not model_path.exists():

        raise FileNotFoundError(
            f"Final adapted model not found at {model_path}. "
            "Run the final training step before evaluating."
        )

    split = json.loads(
        split_path.read_text(
            encoding="utf-8"
        )
    )

    split_key = (
        "validation_doc_ids"
        if args.partition == "validation"
        else "test_doc_ids"
    )

    document_ids = split[split_key]

    # Resolve raw documents.
    all_txt = (
        sorted(data_dir.glob("*.txt"))
        or sorted(data_dir.rglob("*.txt"))
    )

    text_by_id = {
        p.stem: p
        for p in all_txt
        if p.with_suffix(".ann").exists()
    }

    missing = [
        doc_id
        for doc_id in document_ids
        if doc_id not in text_by_id
    ]

    if missing:

        raise FileNotFoundError(
            f"Missing documents: {missing[:10]}"
        )

    gold_by_doc = {}
    texts = {}

    for doc_id in document_ids:

        txt_path = text_by_id[doc_id]

        text = txt_path.read_text(
            encoding="utf-8",
            errors="replace",
        )

        texts[doc_id] = text

        gold_by_doc[doc_id] = (
            read_gold_for_document(
                txt_path.with_suffix(".ann"),
                text,
                doc_id,
            )
        )

    n_gold = sum(
        len(values)
        for values in gold_by_doc.values()
    )

    print(
        f"{args.partition.title()} documents: "
        f"{len(document_ids)}"
    )

    print(
        f"Mapped reference entities: {n_gold}"
    )

    from src.adapters.ner.regex_ner import (
        RegexNERAdapter,
    )

    from src.adapters.ner.biomedical_ner import (
        BiomedicalNERAdapter,
    )

    from src.adapters.ner.gliner_ner import (
        GLiNERAdapter,
    )

    from src.adapters.ner.finetuned_gliner import (
        FinetunedGLiNERAdapter,
    )

    regex_model = RegexNERAdapter()

    transformer_model = (
        BiomedicalNERAdapter(
            threshold=0.70
        )
    )

    zero_model = GLiNERAdapter(
        threshold=0.40
    )

    adapted_model = (
        FinetunedGLiNERAdapter(
            model_path=str(model_path),
            threshold=0.40,
        )
    )

    model_names = [
        "Regex baseline",
        "General biomedical transformer",
        "GLiNER-BioMed zero-shot",
        "Adapted GLiNER-BioMed",
        "Ensemble",
    ]

    pred_by_model = {
        name: {}
        for name in model_names
    }

    for i, doc_id in enumerate(
        document_ids,
        start=1,
    ):

        print(
            f"[{i}/{len(document_ids)}] "
            f"{doc_id}"
        )

        text = texts[doc_id]

        regex_entities = (
            regex_model.extract(text)
        )

        transformer_entities = (
            transformer_model.extract(text)
        )

        zero_entities = (
            zero_model.extract(text)
        )

        adapted_entities = (
            adapted_model.extract(text)
        )

        ensemble_entities = (
            combine_ensemble(
                adapted_entities
                + transformer_entities,
                threshold=0.40,
            )
        )

        raw = {
            "Regex baseline":
                regex_entities,

            "General biomedical transformer":
                transformer_entities,

            "GLiNER-BioMed zero-shot":
                zero_entities,

            "Adapted GLiNER-BioMed":
                adapted_entities,

            "Ensemble":
                ensemble_entities,
        }

        for name, entities in raw.items():

            preds = []

            for entity in entities:

                prediction = (
                    prediction_to_dict(
                        entity,
                        doc_id,
                    )
                )

                if prediction is not None:
                    preds.append(
                        prediction
                    )

            pred_by_model[
                name
            ][doc_id] = preds

    # Save predictions.
    pred_fields = [
        "report_id",
        "start",
        "end",
        "label",
        "text",
        "confidence",
        "source",
    ]

    for name in model_names:

        rows = []

        for doc_id in document_ids:
            rows.extend(
                pred_by_model[
                    name
                ][doc_id]
            )

        write_csv(
            out_dir
            / (
                "predictions_"
                f"{safe_name(name)}.csv"
            ),
            rows,
            pred_fields,
        )

    summary_by_criterion = {}
    bootstrap_rows = []
    ensemble_details = {}

    caption_prefix = (
        "Final held-out"
        if args.partition == "test"
        else "Validation"
    )

    for criterion in (
        "exact",
        "overlap",
    ):

        overall_rows = []
        summary_by_criterion[
            criterion
        ] = {}

        for name in model_names:

            result = score_model(
                gold_by_doc,
                pred_by_model[name],
                criterion,
            )

            (
                overall,
                type_rows,
                per_doc,
                matched_gold,
                fn_rows,
                fp_rows,
            ) = result

            summary_by_criterion[
                criterion
            ][name] = result

            overall_rows.append(
                {
                    "approach": name,
                    **overall,
                }
            )

            ci = bootstrap_ci(
                per_doc,
                n_boot=args.bootstrap,
                seed=42,
            )

            bootstrap_rows.append(
                {
                    "criterion":
                        criterion,

                    "approach":
                        name,

                    **overall,
                    **ci,
                }
            )

            write_csv(
                out_dir
                / (
                    f"per_type_{criterion}_"
                    f"{safe_name(name)}.csv"
                ),
                type_rows,
                [
                    "entity_type",
                    "internal_type",
                    "reference",
                    "tp",
                    "fp",
                    "fn",
                    "precision",
                    "recall",
                    "f1",
                ],
            )

            if name == "Ensemble":

                ensemble_details[
                    criterion
                ] = result

                write_csv(
                    out_dir
                    / (
                        "false_negatives_"
                        f"ensemble_{criterion}.csv"
                    ),
                    fn_rows,
                    [
                        "report_id",
                        "start",
                        "end",
                        "label",
                        "text",
                        "source_label",
                    ],
                )

                write_csv(
                    out_dir
                    / (
                        "false_positives_"
                        f"ensemble_{criterion}.csv"
                    ),
                    fp_rows,
                    [
                        "report_id",
                        "start",
                        "end",
                        "label",
                        "text",
                        "confidence",
                        "source",
                    ],
                )

        write_csv(
            out_dir
            / f"overall_{criterion}.csv",
            overall_rows,
            [
                "approach",
                "tp",
                "fp",
                "fn",
                "precision",
                "recall",
                "f1",
            ],
        )

        overall_tex(
            out_dir
            / (
                "ner_final_overall_"
                f"{criterion}.tex"
            ),
            (
                f"{caption_prefix} NER performance "
                f"using {criterion} span matching."
            ),
            (
                "tab:ner_final_overall_"
                f"{criterion}"
            ),
            overall_rows,
        )

    write_csv(
        out_dir
        / "bootstrap_95ci.csv",
        bootstrap_rows,
        [
            "criterion",
            "approach",
            "tp",
            "fp",
            "fn",
            "precision",
            "recall",
            "f1",
            "precision_low",
            "precision_high",
            "recall_low",
            "recall_high",
            "f1_low",
            "f1_high",
        ],
    )

    exact_type = (
        ensemble_details[
            "exact"
        ][1]
    )

    overlap_type = (
        ensemble_details[
            "overlap"
        ][1]
    )

    per_type_tex(
        out_dir
        / "ner_final_ensemble_per_type.tex",
        exact_type,
        overlap_type,
        caption_prefix,
    )

    # Reference distribution.
    ref_counts = defaultdict(int)

    for doc_gold in gold_by_doc.values():

        for gold in doc_gold:

            ref_counts[
                gold["label"]
            ] += 1

    ref_rows = [
        {
            "entity_type":
                DISPLAY[entity_type],

            "internal_type":
                entity_type,

            "reference":
                ref_counts[entity_type],
        }

        for entity_type
        in REFERENCE_TYPES
    ]

    write_csv(
        out_dir
        / "reference_distribution.csv",
        ref_rows,
        [
            "entity_type",
            "internal_type",
            "reference",
        ],
    )

    # Complementarity on relaxed-overlap matches.
    adapted_matched = (
        summary_by_criterion[
            "overlap"
        ][
            "Adapted GLiNER-BioMed"
        ][3]
    )

    transformer_matched = (
        summary_by_criterion[
            "overlap"
        ][
            "General biomedical transformer"
        ][3]
    )

    ensemble_matched = (
        summary_by_criterion[
            "overlap"
        ][
            "Ensemble"
        ][3]
    )

    both = (
        adapted_matched
        & transformer_matched
    )

    adapted_only = (
        adapted_matched
        - transformer_matched
    )

    transformer_only = (
        transformer_matched
        - adapted_matched
    )

    union = (
        adapted_matched
        | transformer_matched
    )

    all_gold_ids = {
        (
            doc_id,
            i,
        )

        for doc_id, gold
        in gold_by_doc.items()

        for i
        in range(len(gold))
    }

    missed_both = (
        all_gold_ids
        - union
    )

    jaccard = (
        len(both) / len(union)
        if union
        else 0.0
    )

    comp_rows = [
        {
            "adapted_correct":
                len(adapted_matched),

            "transformer_correct":
                len(transformer_matched),

            "both":
                len(both),

            "adapted_only":
                len(adapted_only),

            "transformer_only":
                len(transformer_only),

            "union":
                len(union),

            "missed_by_both":
                len(missed_both),

            "ensemble_correct":
                len(ensemble_matched),

            "jaccard":
                jaccard,
        }
    ]

    write_csv(
        out_dir
        / "model_complementarity_overlap.csv",
        comp_rows,
        list(
            comp_rows[0].keys()
        ),
    )

    exact_ensemble = (
        summary_by_criterion[
            "exact"
        ][
            "Ensemble"
        ][0]
    )

    overlap_ensemble = (
        summary_by_criterion[
            "overlap"
        ][
            "Ensemble"
        ][0]
    )

    heading = (
        "FINAL HELD-OUT NER EVALUATION"
        if args.partition == "test"
        else "NER VALIDATION EVALUATION"
    )

    summary = f"""{heading}

Partition: {args.partition}
Documents: {len(document_ids)}
Mapped reference entities: {n_gold}

Scored entity types:
{", ".join(DISPLAY[t] for t in REFERENCE_TYPES)}

Excluded from primary MACCROBAT scoring:
{", ".join(DISPLAY[t] for t in UNSUPPORTED_REFERENCE_TYPES)}

ENSEMBLE — EXACT
TP={exact_ensemble['tp']} FP={exact_ensemble['fp']} FN={exact_ensemble['fn']}
Precision={exact_ensemble['precision']:.3f}
Recall={exact_ensemble['recall']:.3f}
F1={exact_ensemble['f1']:.3f}

ENSEMBLE — OVERLAP
TP={overlap_ensemble['tp']} FP={overlap_ensemble['fp']} FN={overlap_ensemble['fn']}
Precision={overlap_ensemble['precision']:.3f}
Recall={overlap_ensemble['recall']:.3f}
F1={overlap_ensemble['f1']:.3f}

COMPLEMENTARITY — OVERLAP
Adapted correct={len(adapted_matched)}
Transformer correct={len(transformer_matched)}
Both={len(both)}
Adapted only={len(adapted_only)}
Transformer only={len(transformer_only)}
Union={len(union)}
Missed by both={len(missed_both)}
Ensemble correct={len(ensemble_matched)}
Jaccard={jaccard:.3f}
"""

    (
        out_dir
        / "chapter4_ner_final_summary.txt"
    ).write_text(
        summary,
        encoding="utf-8",
    )

    print(
        f"\n=== {heading} ==="
    )

    print(
        f"Documents: "
        f"{len(document_ids)}"
    )

    print(
        f"Reference entities: "
        f"{n_gold}"
    )

    print(
        "\nENSEMBLE — EXACT"
    )

    print(
        f"P={exact_ensemble['precision']:.3f} "
        f"R={exact_ensemble['recall']:.3f} "
        f"F1={exact_ensemble['f1']:.3f}"
    )

    print(
        "\nENSEMBLE — OVERLAP"
    )

    print(
        f"P={overlap_ensemble['precision']:.3f} "
        f"R={overlap_ensemble['recall']:.3f} "
        f"F1={overlap_ensemble['f1']:.3f}"
    )

    print(
        "\nPrimary MACCROBAT scoring excludes "
        "Cancer type and Cardiotoxicity because "
        "the corpus has no directly corresponding "
        "reference categories."
    )

    print(
        f"\nResults written to: "
        f"{out_dir}"
    )

    print(
        "Use ner_final_overall_exact.tex, "
        "ner_final_overall_overlap.tex and "
        "ner_final_ensemble_per_type.tex in Overleaf."
    )


if __name__ == "__main__":
    main()
