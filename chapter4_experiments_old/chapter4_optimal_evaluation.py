from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path
from typing import Any

import pandas as pd
import spacy
import torch
from datasets import load_dataset
from glirel import GLiREL


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "jackboyla/glirel-large-v0"

DATASET_NAME = "DFKI-SLT/OptimAL"
DATASET_CONFIG = "OptimALBaselineDataset"

THRESHOLD = 0.4
TOP_K = 5

MAX_TOKENS = 480


# Strict mapping used for the main evaluation.
#
# OptimAL:
#   effect                -> CAUSES
#   indication_treatment  -> TREATS
#
# We deliberately exclude indication_symptomatic_relief
# from the strict TREATS evaluation because the OptimAL
# paper defines it separately from direct treatment.
TASKS = {
    "CAUSES": {
        "glirel_label": "causes",
        "positive_labels": {
            "effect",
        },
        "negative_labels": {
            "indication_treatment",
            "indication_symptomatic_relief",
            "contraindication",
            "unrelated",
        },
    },
    "TREATS": {
        "glirel_label": "treats",
        "positive_labels": {
            "indication_treatment",
        },
        "negative_labels": {
            "effect",
            "contraindication",
            "unrelated",
        },
    },
}


# ============================================================
# TEXT HELPERS
# ============================================================

def clean_context(value: Any) -> str:
    """
    Normalize OptimAL context.

    Some OptimAL rows contain strings that are representations
    of Python lists, e.g.:

        "['text 1', 'text 2', None]"

    This converts them into normal text.
    """

    if value is None:
        return ""

    text = str(value).strip()

    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)

            if isinstance(parsed, list):
                parts = [
                    str(item)
                    for item in parsed
                    if item is not None
                    and str(item).strip()
                    and str(item).lower() != "none"
                ]

                text = " ".join(parts)

        except (ValueError, SyntaxError):
            pass

    # Normalize whitespace.
    text = re.sub(r"\s+", " ", text).strip()

    return text


def normalize_text(value: Any) -> str:
    """
    Normalization only for comparing entity names/predictions.
    """

    if isinstance(value, list):
        value = " ".join(str(x) for x in value)

    value = str(value)

    value = re.sub(r"\s+", " ", value)

    return value.strip().casefold()


def find_occurrences(text: str, entity: str) -> list[tuple[int, int]]:
    """
    Find all exact case-insensitive occurrences of an entity.

    Returns character offsets:
        [(start, end), ...]
    """

    if not text or not entity:
        return []

    pattern = re.compile(
        re.escape(entity.strip()),
        flags=re.IGNORECASE,
    )

    return [
        (match.start(), match.end())
        for match in pattern.finditer(text)
    ]


# ============================================================
# BUILD GLIREL INPUT
# ============================================================

def char_occurrences_to_spans(
    doc,
    occurrences: list[tuple[int, int]],
):
    """
    Convert character offsets to spaCy token spans.
    """

    spans = []

    for start_char, end_char in occurrences:

        span = doc.char_span(
            start_char,
            end_char,
            alignment_mode="expand",
        )

        if span is None:
            continue

        spans.append(span)

    return spans


def choose_closest_pair(drug_spans, disease_spans):
    """
    OptimAL contains document-level drug-disease pairs.

    If either entity occurs several times, use the pair of mentions
    that is closest in the document.
    """

    candidates = []

    for drug_span in drug_spans:
        for disease_span in disease_spans:

            pair_start = min(drug_span.start, disease_span.start)
            pair_end = max(drug_span.end, disease_span.end)

            width = pair_end - pair_start

            candidates.append(
                (
                    width,
                    drug_span,
                    disease_span,
                )
            )

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0])

    _, drug_span, disease_span = candidates[0]

    return drug_span, disease_span


def build_glirel_input(
    nlp,
    context: str,
    drug_name: str,
    disease_name: str,
):
    """
    Create tokens + gold entity spans for GLiREL.

    IMPORTANT:
    We do NOT invent aliases.

    If OptimAL says:
        drug_name = Perindopril

    but the context only contains:
        ACEON

    the row is skipped.

    This avoids injecting external drug-brand knowledge into
    the evaluation.
    """

    doc = nlp(context)

    drug_occurrences = find_occurrences(
        context,
        drug_name,
    )

    disease_occurrences = find_occurrences(
        context,
        disease_name,
    )

    if not drug_occurrences:
        return None, "drug_not_in_text"

    if not disease_occurrences:
        return None, "disease_not_in_text"

    drug_spans = char_occurrences_to_spans(
        doc,
        drug_occurrences,
    )

    disease_spans = char_occurrences_to_spans(
        doc,
        disease_occurrences,
    )

    if not drug_spans:
        return None, "drug_span_alignment_failed"

    if not disease_spans:
        return None, "disease_span_alignment_failed"

    pair = choose_closest_pair(
        drug_spans,
        disease_spans,
    )

    if pair is None:
        return None, "no_entity_pair"

    drug_span, disease_span = pair

    pair_start = min(
        drug_span.start,
        disease_span.start,
    )

    pair_end = max(
        drug_span.end,
        disease_span.end,
    )

    pair_width = pair_end - pair_start

    if pair_width > MAX_TOKENS:
        return None, "entities_too_far_apart"

    # --------------------------------------------------------
    # Keep full context when it fits inside the model window.
    # Otherwise crop around the annotated entity pair.
    # --------------------------------------------------------

    if len(doc) <= MAX_TOKENS:
        window_start = 0
        window_end = len(doc)

    else:

        remaining = MAX_TOKENS - pair_width

        left_context = remaining // 2

        window_start = max(
            0,
            pair_start - left_context,
        )

        window_end = window_start + MAX_TOKENS

        if window_end > len(doc):
            window_end = len(doc)
            window_start = max(
                0,
                window_end - MAX_TOKENS,
            )

    tokens = [
        token.text
        for token in doc[window_start:window_end]
    ]

    # GLiREL NER input uses inclusive token end positions.
    drug_start = drug_span.start - window_start
    drug_end = drug_span.end - 1 - window_start

    disease_start = disease_span.start - window_start
    disease_end = disease_span.end - 1 - window_start

    ner = [
        [
            drug_start,
            drug_end,
            "OTHER",
            drug_span.text,
        ],
        [
            disease_start,
            disease_end,
            "OTHER",
            disease_span.text,
        ],
    ]

    result = {
        "tokens": tokens,
        "ner": ner,
        "drug_text": drug_span.text,
        "disease_text": disease_span.text,
        "cropped": len(doc) > MAX_TOKENS,
        "original_token_count": len(doc),
        "window_token_count": len(tokens),
    }

    return result, None


# ============================================================
# GLIREL OUTPUT HELPERS
# ============================================================

def relation_matches_direction(
    relation: dict,
    relation_label: str,
    drug_name: str,
    disease_name: str,
) -> bool:

    predicted_label = normalize_text(
        relation.get("label", "")
    )

    if predicted_label != normalize_text(relation_label):
        return False

    head_text = normalize_text(
        relation.get("head_text", "")
    )

    tail_text = normalize_text(
        relation.get("tail_text", "")
    )

    return (
        head_text == normalize_text(drug_name)
        and
        tail_text == normalize_text(disease_name)
    )


def relation_is_reverse(
    relation: dict,
    relation_label: str,
    drug_name: str,
    disease_name: str,
) -> bool:

    predicted_label = normalize_text(
        relation.get("label", "")
    )

    if predicted_label != normalize_text(relation_label):
        return False

    head_text = normalize_text(
        relation.get("head_text", "")
    )

    tail_text = normalize_text(
        relation.get("tail_text", "")
    )

    return (
        head_text == normalize_text(disease_name)
        and
        tail_text == normalize_text(drug_name)
    )


# ============================================================
# METRICS
# ============================================================

def safe_div(a: int, b: int) -> float:
    return a / b if b else 0.0


def calculate_metrics(
    tp: int,
    fp: int,
    fn: int,
    tn: int,
):
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    accuracy = safe_div(
        tp + tn,
        tp + fp + fn + tn,
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


# ============================================================
# TASK EVALUATION
# ============================================================

def evaluate_task(
    df: pd.DataFrame,
    model,
    nlp,
    task_name: str,
    task_config: dict,
    output_dir: Path,
):

    relation_label = task_config["glirel_label"]

    positive_labels = task_config["positive_labels"]
    negative_labels = task_config["negative_labels"]

    supported_labels = (
        positive_labels
        | negative_labels
    )

    task_df = df[
        df["optimal_label"].isin(supported_labels)
    ].copy()

    print()
    print("=" * 70)
    print(task_name)
    print("=" * 70)

    print(
        f"Relevant OptimAL rows: {len(task_df)}"
    )

    print(
        f"Positive gold rows: "
        f"{task_df['optimal_label'].isin(positive_labels).sum()}"
    )

    print(
        f"Negative gold rows: "
        f"{task_df['optimal_label'].isin(negative_labels).sum()}"
    )

    records = []
    skipped = []

    tp = 0
    fp = 0
    fn = 0
    tn = 0

    reverse_predictions = 0

    for number, (_, row) in enumerate(
        task_df.iterrows(),
        start=1,
    ):

        context = row["context"]
        drug_name = row["drug_name"]
        disease_name = row["disease_name"]
        optimal_label = row["optimal_label"]

        is_positive = (
            optimal_label in positive_labels
        )

        prepared, skip_reason = build_glirel_input(
            nlp=nlp,
            context=context,
            drug_name=drug_name,
            disease_name=disease_name,
        )

        if prepared is None:

            skipped.append({
                "unit_id": row["unit_id"],
                "task": task_name,
                "optimal_label": optimal_label,
                "drug_name": drug_name,
                "disease_name": disease_name,
                "reason": skip_reason,
                "context": context,
            })

            continue

        try:

            with torch.no_grad():

                predictions = model.predict_relations(
                    prepared["tokens"],

                    # IMPORTANT:
                    # Task-aligned single relation evaluation.
                    [relation_label],

                    threshold=THRESHOLD,
                    ner=prepared["ner"],
                    top_k=TOP_K,
                )

        except Exception as exc:

            skipped.append({
                "unit_id": row["unit_id"],
                "task": task_name,
                "optimal_label": optimal_label,
                "drug_name": drug_name,
                "disease_name": disease_name,
                "reason": f"inference_error: {exc}",
                "context": context,
            })

            continue

        correct_direction = any(
            relation_matches_direction(
                relation,
                relation_label,
                prepared["drug_text"],
                prepared["disease_text"],
            )
            for relation in predictions
        )

        reverse_direction = any(
            relation_is_reverse(
                relation,
                relation_label,
                prepared["drug_text"],
                prepared["disease_text"],
            )
            for relation in predictions
        )

        if reverse_direction:
            reverse_predictions += 1

        y_true = 1 if is_positive else 0
        y_pred = 1 if correct_direction else 0

        if y_true == 1 and y_pred == 1:
            result = "TP"
            tp += 1

        elif y_true == 0 and y_pred == 1:
            result = "FP"
            fp += 1

        elif y_true == 1 and y_pred == 0:
            result = "FN"
            fn += 1

        else:
            result = "TN"
            tn += 1

        # Highest score for the requested relation in
        # the correct drug -> disease direction.
        matching_scores = [
            float(relation.get("score", 0.0))
            for relation in predictions
            if relation_matches_direction(
                relation,
                relation_label,
                prepared["drug_text"],
                prepared["disease_text"],
            )
        ]

        best_score = (
            max(matching_scores)
            if matching_scores
            else None
        )

        records.append({
            "unit_id": row["unit_id"],
            "task": task_name,
            "optimal_label": optimal_label,
            "gold_relation": (
                relation_label
                if is_positive
                else "NONE"
            ),
            "drug_name": drug_name,
            "disease_name": disease_name,
            "drug_mention": prepared["drug_text"],
            "disease_mention": prepared["disease_text"],
            "predicted": bool(y_pred),
            "best_score": best_score,
            "reverse_prediction": reverse_direction,
            "result": result,
            "cropped": prepared["cropped"],
            "original_token_count":
                prepared["original_token_count"],
            "window_token_count":
                prepared["window_token_count"],
            "number_predictions": len(predictions),
            "context": context,
        })

        if (
            number % 20 == 0
            or number == len(task_df)
        ):
            print(
                f"Processed {number}/{len(task_df)}"
            )

    metrics = calculate_metrics(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
    )

    evaluated = tp + fp + fn + tn

    print()
    print(f"{task_name} RESULTS")
    print("-" * 50)

    print(f"Evaluated: {evaluated}")
    print(f"Skipped:   {len(skipped)}")

    print()
    print(f"TP: {tp}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TN: {tn}")

    print()
    print(
        f"Precision: {metrics['precision']:.3f}"
    )

    print(
        f"Recall:    {metrics['recall']:.3f}"
    )

    print(
        f"F1:        {metrics['f1']:.3f}"
    )

    print(
        f"Accuracy:  {metrics['accuracy']:.3f}"
    )

    print(
        f"Reverse relation predictions: "
        f"{reverse_predictions}"
    )

    predictions_df = pd.DataFrame(records)
    skipped_df = pd.DataFrame(skipped)

    predictions_file = (
        output_dir
        / f"optimal_{task_name.lower()}_predictions.csv"
    )

    skipped_file = (
        output_dir
        / f"optimal_{task_name.lower()}_skipped.csv"
    )

    predictions_df.to_csv(
        predictions_file,
        index=False,
    )

    skipped_df.to_csv(
        skipped_file,
        index=False,
    )

    summary = {
        "task": task_name,
        "glirel_label": relation_label,
        "threshold": THRESHOLD,
        "top_k": TOP_K,
        "candidate_rows": len(task_df),
        "evaluated": evaluated,
        "skipped": len(skipped),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "accuracy": metrics["accuracy"],
        "reverse_predictions": reverse_predictions,
    }

    return summary


# ============================================================
# OPTIONAL SENSITIVITY ANALYSIS
# ============================================================

def evaluate_extended_treats(
    df,
    model,
    nlp,
    output_dir,
):
    """
    Optional secondary experiment.

    Here symptomatic relief is also mapped to TREATS.

    This should NOT replace the strict result.
    It is only useful as a sensitivity analysis.
    """

    config = {
        "glirel_label": "treats",

        "positive_labels": {
            "indication_treatment",
            "indication_symptomatic_relief",
        },

        "negative_labels": {
            "effect",
            "contraindication",
            "unrelated",
        },
    }

    return evaluate_task(
        df=df,
        model=model,
        nlp=nlp,
        task_name="TREATS_EXTENDED",
        task_config=config,
        output_dir=output_dir,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--extended-treats",
        action="store_true",
        help=(
            "Also evaluate an alternative mapping where "
            "OptimAL symptomatic relief is considered TREATS."
        ),
    )

    args = parser.parse_args()

    project_root = (
        Path(__file__).resolve().parents[1]
    )

    output_dir = (
        project_root
        / "chapter4_experiments"
        / "results"
        / "optimal"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load OptimAL
    # --------------------------------------------------------

    print("Loading OptimAL...")

    dataset = load_dataset(
        DATASET_NAME,
        DATASET_CONFIG,
        split="train",
    )

    df = dataset.to_pandas()

    df = df.rename(
        columns={
            "_unit_id": "unit_id",
            "Worker Answer": "optimal_label",
        }
    )

    df["optimal_label"] = (
        df["optimal_label"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df["context"] = (
        df["context"]
        .apply(clean_context)
    )

    df["drug_name"] = (
        df["drug_name"]
        .astype(str)
        .str.strip()
    )

    df["disease_name"] = (
        df["disease_name"]
        .astype(str)
        .str.strip()
    )

    raw_file = (
        output_dir
        / "optimal_raw.csv"
    )

    df.to_csv(
        raw_file,
        index=False,
    )

    print()
    print("OptimAL label distribution:")
    print(
        df["optimal_label"]
        .value_counts(dropna=False)
    )

    print()
    print(f"Total rows: {len(df)}")

    # --------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------

    nlp = spacy.blank("en")

    # --------------------------------------------------------
    # GLiREL
    # --------------------------------------------------------

    print()
    print(
        f"Loading GLiREL model: {MODEL_NAME}"
    )

    model = GLiREL.from_pretrained(
        MODEL_NAME
    )

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    try:
        model = model.to(device)
        model.device = device
    except Exception:
        pass

    try:
        model.eval()
    except Exception:
        pass

    print(f"Device: {device}")

    print(
        f"Threshold: {THRESHOLD}"
    )

    print(
        f"Top-k: {TOP_K}"
    )

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    summaries = []

    for task_name, task_config in TASKS.items():

        summary = evaluate_task(
            df=df,
            model=model,
            nlp=nlp,
            task_name=task_name,
            task_config=task_config,
            output_dir=output_dir,
        )

        summaries.append(summary)

    if args.extended_treats:

        summary = evaluate_extended_treats(
            df=df,
            model=model,
            nlp=nlp,
            output_dir=output_dir,
        )

        summaries.append(summary)

    summary_df = pd.DataFrame(
        summaries
    )

    summary_file = (
        output_dir
        / "optimal_summary.csv"
    )

    summary_df.to_csv(
        summary_file,
        index=False,
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("OPTIMAL FINAL SUMMARY")
    print("=" * 70)

    columns = [
        "task",
        "evaluated",
        "skipped",
        "tp",
        "fp",
        "fn",
        "tn",
        "precision",
        "recall",
        "f1",
        "accuracy",
    ]

    print(
        summary_df[columns]
        .to_string(index=False)
    )

    print()
    print(
        f"Results saved to:"
        f"\n{output_dir}"
    )


if __name__ == "__main__":
    main()