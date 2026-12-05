"""
evaluate_re.py
--------------
Relation Extraction evaluation for the cardio-oncology thesis.

Metrics calculated:
  1. Strict P/R/F1   — head + tail + relation must all match exactly
  2. Relaxed P/R/F1  — entity text overlap >= 50% is accepted, relation must match
  3. Boundary P/R/F1 — head + tail must match, relation type is ignored
  4. Per-relation-type P/R/F1 breakdown
  5. Relation classification accuracy (given correct entity pair)
  6. Confusion matrix of relation types

Relation matching is performed at document level. Different textual
occurrences of the same clinical concept within the same document are
treated as equivalent for relation-level evaluation.

Usage:
    python evaluate_re.py \
        --gold gold_standard.json \
        --output results/re_evaluation

The script runs GLiREL on the gold-standard documents using entities
produced by the final NER ensemble, compares predictions against the
annotated relations, and writes:
  - re_metrics_summary.json
  - re_overall_metrics.tex
  - re_per_relation_metrics.tex
  - re_confusion_matrix.tex
  - re_predictions_debug.json
  - re_evaluation_log.json
"""

import json
import sys
import argparse
from pathlib import Path

# ── Add project root to path ──────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.adapters.re.glirel_re import GLiRELAdapter
from src.adapters.ner.ensemble_ner import EnsembleNERAdapter
from src.adapters.ner.finetuned_gliner import FinetunedGLiNERAdapter
from src.adapters.ner.biomedical_ner import BiomedicalNERAdapter
from src.domain.entities.clinical import RelationType


# ═══════════════════════════════════════════════════════════════════════════
# 1. MATCHING FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def _text_overlap(pred_text: str, gold_text: str) -> float:
    """Token-level Jaccard overlap between two text spans."""
    pred_tokens = set(
        pred_text.lower().split()
    )

    gold_tokens = set(
        gold_text.lower().split()
    )

    if not gold_tokens:
        return 0.0

    intersection = (
        pred_tokens
        & gold_tokens
    )

    union = (
        pred_tokens
        | gold_tokens
    )

    return (
        len(intersection) / len(union)
        if union
        else 0.0
    )


def _same_document(
    pred: dict,
    gold: dict,
) -> bool:
    """Prediction and reference relation must belong to the same document."""
    return (
        pred.get("doc_id")
        == gold.get("doc_id")
    )


def strict_match(
    pred: dict,
    gold: dict,
) -> bool:
    """
    Document-level strict relation matching.

    Head text, tail text and relation type must match exactly within the
    same document. Different occurrences of the same clinical expression
    are treated as equivalent for relation-level evaluation.
    """
    return (
        _same_document(
            pred,
            gold,
        )

        and pred["head_text"].lower().strip()
        == gold["head"]["text"].lower().strip()

        and pred["tail_text"].lower().strip()
        == gold["tail"]["text"].lower().strip()

        and pred["relation"]
        == gold["relation"]
    )


def relaxed_match(
    pred: dict,
    gold: dict,
    threshold: float = 0.5,
) -> bool:
    """
    Document-level relation matching allowing partial textual overlap.

    The entity pair must occur in the same document, head and tail must
    reach the configured token-level Jaccard threshold, and the relation
    type must match.
    """
    if not _same_document(
        pred,
        gold,
    ):
        return False

    head_ok = (
        _text_overlap(
            pred["head_text"],
            gold["head"]["text"],
        )
        >= threshold
    )

    tail_ok = (
        _text_overlap(
            pred["tail_text"],
            gold["tail"]["text"],
        )
        >= threshold
    )

    relation_ok = (
        pred["relation"]
        == gold["relation"]
    )

    return (
        head_ok
        and tail_ok
        and relation_ok
    )


def boundary_match(
    pred: dict,
    gold: dict,
    threshold: float = 0.5,
) -> bool:
    """
    Document-level entity-pair matching.

    Head and tail must match within the same document, allowing partial
    textual overlap. The predicted relation type is ignored.
    """
    if not _same_document(
        pred,
        gold,
    ):
        return False

    head_ok = (
        _text_overlap(
            pred["head_text"],
            gold["head"]["text"],
        )
        >= threshold
    )

    tail_ok = (
        _text_overlap(
            pred["tail_text"],
            gold["tail"]["text"],
        )
        >= threshold
    )

    return (
        head_ok
        and tail_ok
    )


# ═══════════════════════════════════════════════════════════════════════════
# 2. CORE METRIC CALCULATION
# ═══════════════════════════════════════════════════════════════════════════

def compute_prf(
    tp: int,
    fp: int,
    fn: int,
) -> dict:
    """Compute precision, recall and F1 from counts."""

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    f1 = (
        2
        * precision
        * recall
        / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "precision": round(
            precision,
            4,
        ),
        "recall": round(
            recall,
            4,
        ),
        "f1": round(
            f1,
            4,
        ),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def evaluate_matching(
    predictions: list[dict],
    gold: list[dict],
    match_fn,
) -> dict:
    """
    Greedy one-to-one matching.

    Each gold relation can be matched to at most one prediction and each
    prediction can be consumed at most once.
    """

    used_gold = set()
    used_pred = set()

    for pi, pred in enumerate(
        predictions
    ):
        for gi, g in enumerate(
            gold
        ):
            if gi in used_gold:
                continue

            if match_fn(
                pred,
                g,
            ):
                used_pred.add(
                    pi
                )

                used_gold.add(
                    gi
                )

                break

    tp = len(
        used_pred
    )

    fp = (
        len(predictions)
        - tp
    )

    fn = (
        len(gold)
        - len(used_gold)
    )

    return compute_prf(
        tp,
        fp,
        fn,
    )


def evaluate_per_relation(
    predictions: list[dict],
    gold: list[dict],
    match_fn,
    relation_types: list[str],
) -> dict:
    """Calculate P/R/F1 independently for each relation type."""

    results = {}

    for relation_type in relation_types:

        predictions_for_type = [
            prediction
            for prediction in predictions
            if prediction["relation"]
            == relation_type
        ]

        gold_for_type = [
            reference
            for reference in gold
            if reference["relation"]
            == relation_type
        ]

        results[
            relation_type
        ] = evaluate_matching(
            predictions_for_type,
            gold_for_type,
            match_fn,
        )

        results[
            relation_type
        ][
            "support"
        ] = len(
            gold_for_type
        )

    return results


def compute_confusion_matrix(
    predictions: list[dict],
    gold: list[dict],
    relation_types: list[str],
) -> dict:
    """
    Build the relation-type confusion matrix.

    Entity pairs are matched one-to-one using boundary matching so that a
    reference pair cannot be counted multiple times.
    """

    matrix = {
        gold_relation: {
            predicted_relation: 0
            for predicted_relation
            in relation_types
        }
        for gold_relation
        in relation_types
    }

    matrix[
        "_unmatched"
    ] = {
        predicted_relation: 0
        for predicted_relation
        in relation_types
    }

    used_gold = set()

    for pred in predictions:

        matched_gold = None

        for gi, g in enumerate(
            gold
        ):

            if gi in used_gold:
                continue

            if boundary_match(
                pred,
                g,
                threshold=0.5,
            ):
                matched_gold = g

                used_gold.add(
                    gi
                )

                break

        predicted_relation = (
            pred["relation"]
        )

        if matched_gold is not None:

            gold_relation = (
                matched_gold[
                    "relation"
                ]
            )

            if (
                predicted_relation
                in relation_types

                and gold_relation
                in relation_types
            ):
                matrix[
                    gold_relation
                ][
                    predicted_relation
                ] += 1

        else:

            if (
                predicted_relation
                in relation_types
            ):
                matrix[
                    "_unmatched"
                ][
                    predicted_relation
                ] += 1

    return matrix


def compute_classification_accuracy(
    predictions: list[dict],
    gold: list[dict],
) -> dict:
    """
    Relation classification accuracy for correctly identified entity pairs.

    Boundary-matched entity pairs are consumed one-to-one before comparing
    the predicted and reference relation types.
    """

    used_gold = set()

    correct = 0
    total = 0

    for pred in predictions:

        for gi, g in enumerate(
            gold
        ):

            if gi in used_gold:
                continue

            if boundary_match(
                pred,
                g,
                threshold=0.5,
            ):

                used_gold.add(
                    gi
                )

                total += 1

                if (
                    pred["relation"]
                    == g["relation"]
                ):
                    correct += 1

                break

    accuracy = (
        correct / total
        if total > 0
        else 0.0
    )

    return {
        "accuracy": round(
            accuracy,
            4,
        ),
        "correct": correct,
        "total_matched_pairs":
            total,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 3. RUN GLIREL ON GOLD DOCUMENTS
# ═══════════════════════════════════════════════════════════════════════════

def run_glirel_on_document(
    text: str,
    entities,
    re_adapter,
    doc_id: str,
) -> list[dict]:
    """
    Run GLiREL using exactly the entities produced by the final NER ensemble.
    """

    if len(
        entities
    ) < 2:
        return []

    relations = (
        re_adapter.extract_relations(
            text,
            entities,
        )
    )

    flat = []

    for relation in relations:

        flat.append({
            "doc_id":
                doc_id,

            "head_text":
                relation.head.text,

            "head_type":
                relation.head.entity_type.value,

            "head_start":
                relation.head.start,

            "head_end":
                relation.head.end,

            "tail_text":
                relation.tail.text,

            "tail_type":
                relation.tail.entity_type.value,

            "tail_start":
                relation.tail.start,

            "tail_end":
                relation.tail.end,

            "relation":
                relation.relation.value,

            "confidence":
                relation.confidence,

            "source":
                relation.source
                or "glirel",
        })

    return flat


# ═══════════════════════════════════════════════════════════════════════════
# 4. LATEX OUTPUT
# ═══════════════════════════════════════════════════════════════════════════

def write_overall_latex(
    metrics: dict,
    path: Path,
):
    """Write strict/relaxed/boundary metrics as a LaTeX table."""

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Relation Extraction: overall evaluation metrics.}",
        r"\label{tab:re-overall-metrics}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        (
            r"\textbf{Matching} & "
            r"\textbf{Precision} & "
            r"\textbf{Recall} & "
            r"\textbf{F1} & "
            r"\textbf{TP} & "
            r"\textbf{FP+FN} \\"
        ),
        r"\midrule",
    ]

    for name, key in [
        (
            "Strict",
            "strict",
        ),
        (
            "Relaxed",
            "relaxed",
        ),
        (
            "Boundary",
            "boundary",
        ),
    ]:

        metric = (
            metrics[
                key
            ]
        )

        lines.append(
            f"{name} & "
            f"{metric['precision']:.3f} & "
            f"{metric['recall']:.3f} & "
            f"{metric['f1']:.3f} & "
            f"{metric['tp']} & "
            f"{metric['fp']}+"
            f"{metric['fn']} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]

    path.write_text(
        "\n".join(
            lines
        ),
        encoding="utf-8",
    )


def write_per_relation_latex(
    per_rel: dict,
    path: Path,
):
    """Write per-relation-type metrics as a LaTeX table."""

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (
            r"\caption{Relation Extraction: "
            r"per-relation-type evaluation "
            r"(strict matching).}"
        ),
        r"\label{tab:re-per-relation-metrics}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        (
            r"\textbf{Relation type} & "
            r"\textbf{Precision} & "
            r"\textbf{Recall} & "
            r"\textbf{F1} & "
            r"\textbf{Support} \\"
        ),
        r"\midrule",
    ]

    for relation_type, metric in sorted(
        per_rel.items()
    ):

        if (
            metric[
                "support"
            ] == 0

            and metric[
                "tp"
            ] == 0

            and metric[
                "fp"
            ] == 0
        ):
            continue

        relation_display = (
            relation_type
            .replace(
                "_",
                " ",
            )
            .capitalize()
        )

        lines.append(
            f"{relation_display} & "
            f"{metric['precision']:.3f} & "
            f"{metric['recall']:.3f} & "
            f"{metric['f1']:.3f} & "
            f"{metric['support']} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]

    path.write_text(
        "\n".join(
            lines
        ),
        encoding="utf-8",
    )


def write_confusion_matrix_latex(
    matrix: dict,
    relation_types: list[str],
    path: Path,
):
    """Write confusion matrix as a LaTeX table."""

    active = [
        relation
        for relation
        in relation_types
        if any(
            matrix
            .get(
                gold_relation,
                {},
            )
            .get(
                relation,
                0,
            )
            > 0

            for gold_relation
            in list(
                matrix.keys()
            )
        )
        or any(
            matrix
            .get(
                relation,
                {},
            )
            .get(
                predicted_relation,
                0,
            )
            > 0

            for predicted_relation
            in relation_types
        )
    ]

    if not active:
        active = (
            relation_types[
                :4
            ]
        )

    column_specification = (
        "l"
        + "c"
        * len(
            active
        )
    )

    short = {
        relation: (
            relation
            .replace(
                "_",
                " ",
            )
            .split()[0][:6]
            .capitalize()
        )
        for relation
        in active
    }

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (
            r"\caption{Relation classification confusion matrix "
            r"(boundary-matched pairs).}"
        ),
        r"\label{tab:re-confusion-matrix}",
        (
            f"\\begin{{tabular}}"
            f"{{{column_specification}}}"
        ),
        r"\toprule",
        (
            r"\textbf{Gold $\downarrow$ / Pred $\rightarrow$} & "
            + " & ".join(
                f"\\textbf{{{short[relation]}}}"
                for relation
                in active
            )
            + r" \\"
        ),
        r"\midrule",
    ]

    for gold_relation in active:

        row = matrix.get(
            gold_relation,
            {},
        )

        cells = (
            " & ".join(
                str(
                    row.get(
                        predicted_relation,
                        0,
                    )
                )
                for predicted_relation
                in active
            )
        )

        lines.append(
            f"{short[gold_relation]} & "
            f"{cells} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]

    path.write_text(
        "\n".join(
            lines
        ),
        encoding="utf-8",
    )


def write_classification_accuracy_latex(
    accuracy: dict,
    path: Path,
):
    """Write classification accuracy as a small LaTeX table."""

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (
            r"\caption{Relation classification accuracy "
            r"on boundary-matched entity pairs.}"
        ),
        r"\label{tab:re-classification-accuracy}",
        r"\begin{tabular}{lc}",
        r"\toprule",
        r"\textbf{Metric} & \textbf{Value} \\",
        r"\midrule",
        (
            f"Matched entity pairs & "
            f"{accuracy['total_matched_pairs']} \\\\"
        ),
        (
            f"Correctly classified & "
            f"{accuracy['correct']} \\\\"
        ),
        (
            f"Classification accuracy & "
            f"{accuracy['accuracy']:.3f} \\\\"
        ),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]

    path.write_text(
        "\n".join(
            lines
        ),
        encoding="utf-8",
    )


# ═══════════════════════════════════════════════════════════════════════════
# 5. MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Relation Extraction "
            "using the final NER ensemble and GLiREL."
        )
    )

    parser.add_argument(
        "--gold",
        required=True,
        help="Path to gold standard JSON",
    )

    parser.add_argument(
        "--output",
        default="results/re_evaluation",
        help="Output directory",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4,
        help="GLiREL confidence threshold",
    )

    args = (
        parser.parse_args()
    )

    output_dir = Path(
        args.output
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ── Load gold standard ────────────────────────────────────────────────

    with open(
        args.gold,
        "r",
        encoding="utf-8",
    ) as file:
        gold_data = (
            json.load(
                file
            )
        )

    # ── Final NER configuration ──────────────────────────────────────────

    final_gliner_path = (
        PROJECT_ROOT
        / "models"
        / "gliner-cardio-oncology-final"
        / "final"
    )

    if not final_gliner_path.exists():

        raise FileNotFoundError(
            "Final adapted GLiNER checkpoint "
            "not found at: "
            f"{final_gliner_path}"
        )

    print(
        "Loading final NER ensemble..."
    )

    adapted_gliner = (
        FinetunedGLiNERAdapter(
            model_path=str(
                final_gliner_path
            ),
            threshold=0.40,
        )
    )

    biomedical_transformer = (
        BiomedicalNERAdapter(
            threshold=0.70,
        )
    )

    ner_adapter = (
        EnsembleNERAdapter(
            adapters=[
                adapted_gliner,
                biomedical_transformer,
            ],
            confidence_threshold=0.40,
            overlap_strategy=(
                "highest_confidence"
            ),
        )
    )

    # ── Relation Extraction ──────────────────────────────────────────────

    print(
        "Loading RE model (GLiREL)..."
    )

    re_adapter = (
        GLiRELAdapter(
            threshold=(
                args.threshold
            )
        )
    )

    all_relation_types = [
        relation_type.value
        for relation_type
        in RelationType
    ]

    # ── Result containers ────────────────────────────────────────────────

    all_predictions = []
    all_gold = []
    per_doc_results = []
    evaluation_log = []

    # ── Evaluate each document ───────────────────────────────────────────

    for doc in gold_data[
        "documents"
    ]:

        doc_id = (
            doc["doc_id"]
        )

        text = (
            doc["text"]
        )

        # Attach document identity to the reference relations.
        gold_relations = [
            {
                **relation,
                "doc_id":
                    doc_id,
            }
            for relation
            in doc["relations"]
        ]

        print(
            f"\nProcessing: "
            f"{doc_id} "
            f"({len(gold_relations)} "
            f"gold relations)"
        )

        # Run final NER ensemble exactly once.
        ner_entities = (
            ner_adapter.extract(
                text
            )
        )

        print(
            f"  NER extracted "
            f"{len(ner_entities)} "
            f"entities:"
        )

        for entity in ner_entities:

            print(
                f"    '{entity.text}' "
                f"[{entity.entity_type.value}] "
                f"conf="
                f"{entity.confidence:.3f} "
                f"({entity.start}-"
                f"{entity.end})"
            )

        # Diagnostic only:
        # check which gold endpoint surface forms are absent from NER.
        gold_entity_texts = set()

        for gold_relation in gold_relations:

            gold_entity_texts.add(
                gold_relation[
                    "head"
                ][
                    "text"
                ].lower()
            )

            gold_entity_texts.add(
                gold_relation[
                    "tail"
                ][
                    "text"
                ].lower()
            )

        ner_texts = {
            entity.text.lower()
            for entity
            in ner_entities
        }

        missing = (
            gold_entity_texts
            - ner_texts
        )

        if missing:

            print(
                "  ⚠ Gold entities NOT "
                "found by NER: "
                f"{missing}"
            )

        else:

            print(
                "  ✓ All gold relation "
                "endpoints found by NER"
            )

        # Run GLiREL using exactly these NER entities.
        predictions = (
            run_glirel_on_document(
                text=text,
                entities=ner_entities,
                re_adapter=re_adapter,
                doc_id=doc_id,
            )
        )

        print(
            f"  GLiREL predicted: "
            f"{len(predictions)} "
            f"relations"
        )

        for prediction in predictions:

            print(
                f"    "
                f"{prediction['head_text']} "
                f"--["
                f"{prediction['relation']}"
                f"]--> "
                f"{prediction['tail_text']} "
                f"("
                f"{prediction['confidence']:.3f}"
                f")"
            )

        # Save execution evidence.
        evaluation_log.append({
            "doc_id":
                doc_id,

            "ner_entities": [
                {
                    "text":
                        entity.text,

                    "type":
                        entity.entity_type.value,

                    "start":
                        entity.start,

                    "end":
                        entity.end,

                    "confidence":
                        entity.confidence,

                    "source":
                        entity.source,
                }
                for entity
                in ner_entities
            ],

            "gold_relations":
                gold_relations,

            "predicted_relations":
                predictions,
        })

        all_predictions.extend(
            predictions
        )

        all_gold.extend(
            gold_relations
        )

        # Per-document strict metrics.
        doc_strict = (
            evaluate_matching(
                predictions,
                gold_relations,
                strict_match,
            )
        )

        per_doc_results.append({
            "doc_id":
                doc_id,

            "n_gold":
                len(
                    gold_relations
                ),

            "n_predicted":
                len(
                    predictions
                ),

            **doc_strict,
        })

    # ═══════════════════════════════════════════════════════════════════════
    # OVERALL RESULTS
    # ═══════════════════════════════════════════════════════════════════════

    print(
        f"\n{'=' * 60}"
    )

    print(
        f"TOTAL: "
        f"{len(all_gold)} "
        f"gold relations, "
        f"{len(all_predictions)} "
        f"predictions"
    )

    print(
        f"{'=' * 60}"
    )

    metrics = {
        "strict":
            evaluate_matching(
                all_predictions,
                all_gold,
                strict_match,
            ),

        "relaxed":
            evaluate_matching(
                all_predictions,
                all_gold,
                relaxed_match,
            ),

        "boundary":
            evaluate_matching(
                all_predictions,
                all_gold,
                boundary_match,
            ),
    }

    for name, metric in (
        metrics.items()
    ):

        print(
            f"\n{name.upper()} "
            f"matching:"
        )

        print(
            f"  P="
            f"{metric['precision']:.3f}  "
            f"R="
            f"{metric['recall']:.3f}  "
            f"F1="
            f"{metric['f1']:.3f}  "
            f"(TP="
            f"{metric['tp']} "
            f"FP="
            f"{metric['fp']} "
            f"FN="
            f"{metric['fn']})"
        )

    # ── Per-relation-type results ────────────────────────────────────────

    per_relation = (
        evaluate_per_relation(
            all_predictions,
            all_gold,
            strict_match,
            all_relation_types,
        )
    )

    print(
        "\nPer-relation-type "
        "(strict):"
    )

    for relation, metric in sorted(
        per_relation.items()
    ):

        if (
            metric[
                "support"
            ] > 0

            or metric[
                "fp"
            ] > 0
        ):

            print(
                f"  {relation:25s}  "
                f"P="
                f"{metric['precision']:.3f}  "
                f"R="
                f"{metric['recall']:.3f}  "
                f"F1="
                f"{metric['f1']:.3f}  "
                f"support="
                f"{metric['support']}"
            )

    # ── Relation classification accuracy ────────────────────────────────

    classification_accuracy = (
        compute_classification_accuracy(
            all_predictions,
            all_gold,
        )
    )

    print(
        "\nRelation classification "
        "accuracy: "
        f"{classification_accuracy['accuracy']:.3f} "
        f"("
        f"{classification_accuracy['correct']}"
        f"/"
        f"{classification_accuracy['total_matched_pairs']}"
        f")"
    )

    # ── Confusion matrix ─────────────────────────────────────────────────

    confusion_matrix = (
        compute_confusion_matrix(
            all_predictions,
            all_gold,
            all_relation_types,
        )
    )

    # ═══════════════════════════════════════════════════════════════════════
    # SAVE RESULTS
    # ═══════════════════════════════════════════════════════════════════════

    full_results = {

        "overall":
            metrics,

        "per_relation_type":
            per_relation,

        "classification_accuracy":
            classification_accuracy,

        "confusion_matrix":
            confusion_matrix,

        "per_document":
            per_doc_results,

        "summary": {

            "total_gold":
                len(
                    all_gold
                ),

            "total_predicted":
                len(
                    all_predictions
                ),

            "n_documents":
                len(
                    gold_data[
                        "documents"
                    ]
                ),

            "glirel_threshold":
                args.threshold,
        },

        "configuration": {

            "ner": {

                "adapted_gliner_checkpoint":
                    (
                        "models/"
                        "gliner-cardio-oncology-final/"
                        "final"
                    ),

                "adapted_gliner_threshold":
                    0.40,

                "biomedical_transformer":
                    "d4data/biomedical-ner-all",

                "biomedical_transformer_threshold":
                    0.70,

                "biomedical_transformer_aggregation":
                    "average",

                "ensemble_threshold":
                    0.40,

                "ensemble_overlap_strategy":
                    "highest_confidence",
            },

            "relation_extraction": {

                "model":
                    "jackboyla/glirel-large-v0",

                "threshold":
                    args.threshold,

                "top_k":
                    1,

                "same_sentence_only":
                    True,

                "bidirectional_deduplication":
                    True,
            },

            "evaluation": {

                "unit":
                    (
                        "document-level semantic "
                        "relation matching"
                    ),

                "strict":
                    (
                        "same document, exact head "
                        "and tail surface forms, "
                        "and relation type"
                    ),

                "relaxed":
                    (
                        "same document, head and tail "
                        "token Jaccard >= 0.5, "
                        "and relation type"
                    ),

                "boundary":
                    (
                        "same document, head and tail "
                        "token Jaccard >= 0.5; "
                        "relation type ignored"
                    ),

                "mention_offsets":
                    (
                        "stored for inspection but "
                        "not required for relation "
                        "matching"
                    ),
            },
        },
    }

    # ── Main JSON ────────────────────────────────────────────────────────

    (
        output_dir
        / "re_metrics_summary.json"
    ).write_text(
        json.dumps(
            full_results,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ── Raw prediction/reference output ──────────────────────────────────

    (
        output_dir
        / "re_predictions_debug.json"
    ).write_text(
        json.dumps(
            {
                "predictions":
                    all_predictions,

                "gold":
                    all_gold,
            },
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )

    # ── Per-document reproducibility log ─────────────────────────────────

    (
        output_dir
        / "re_evaluation_log.json"
    ).write_text(
        json.dumps(
            evaluation_log,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )

    # ── LaTeX outputs ────────────────────────────────────────────────────

    write_overall_latex(
        metrics,
        output_dir
        / "re_overall_metrics.tex",
    )

    write_per_relation_latex(
        per_relation,
        output_dir
        / "re_per_relation_metrics.tex",
    )

    write_confusion_matrix_latex(
        confusion_matrix,
        all_relation_types,
        output_dir
        / "re_confusion_matrix.tex",
    )

    write_classification_accuracy_latex(
        classification_accuracy,
        output_dir
        / "re_classification_accuracy.tex",
    )

    print(
        f"\nResults saved to: "
        f"{output_dir}"
    )

    print(
        "LaTeX tables ready "
        "for Overleaf:"
    )

    for file in sorted(
        output_dir.glob(
            "*.tex"
        )
    ):

        print(
            f"  {file.name}"
        )

    print(
        "\nReproducibility files:"
    )

    print(
        "  re_metrics_summary.json"
    )

    print(
        "  re_predictions_debug.json"
    )

    print(
        "  re_evaluation_log.json"
    )


if __name__ == "__main__":
    main()