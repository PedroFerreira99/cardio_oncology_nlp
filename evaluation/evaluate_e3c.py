from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


# ---------------------------------------------------------
# Project imports
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.adapters.ner.biomedical_ner import (
    _is_valid,
    _iter_sentences,
    _load,
)

from src.adapters.ner.finetuned_gliner import (
    FINETUNED_LABELS,
    _load_finetuned_model,
)

from src.adapters.ner.gliner_ner import (
    CARDIO_ONCOLOGY_LABELS,
)


# ---------------------------------------------------------
# E3C mapping
# ---------------------------------------------------------

# E3C CLINENTITY corresponds to disorders, pathologies
# and symptoms.
#
# We therefore evaluate only labels from each model that
# can reasonably be mapped to this E3C category.

D4DATA_E3C_LABELS = {
    "Disease_disorder",
    "Sign_symptom",
}


GLINER_E3C_LABELS = {
    # Fine-tuned labels
    "disease or disorder",
    "clinical sign or symptom",

    # Cardio-oncology labels
    "disease",
    "disorder",
    "cancer",
    "tumor",
    "carcinoma",
    "cardiotoxicity",
    "heart failure",
    "cardiomyopathy",
    "arrhythmia",
    "ventricular dysfunction",
    "sign",
    "symptom",
    "cancer type",
    "breast cancer",
    "lymphoma",
    "leukemia",
}


# ---------------------------------------------------------
# Data structures
# ---------------------------------------------------------

@dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str
    score: float | None = None
    source: str | None = None
    label: str | None = None


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, other: "Counts"):
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn

    def metrics(self):
        precision = (
            self.tp / (self.tp + self.fp)
            if (self.tp + self.fp)
            else 0.0
        )

        recall = (
            self.tp / (self.tp + self.fn)
            if (self.tp + self.fn)
            else 0.0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if (precision + recall)
            else 0.0
        )

        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }


# ---------------------------------------------------------
# XML helpers
# ---------------------------------------------------------

def local_name(value: str) -> str:

    if "}" in value:
        return value.rsplit("}", 1)[-1]

    return value


def normalized_name(value: str) -> str:

    return re.sub(
        r"[^a-z0-9]",
        "",
        local_name(value).lower(),
    )


def xml_attributes(
    element: ET.Element,
) -> dict[str, str]:

    return {
        normalized_name(key): value
        for key, value
        in element.attrib.items()
    }


# ---------------------------------------------------------
# Official E3C train/test split
# ---------------------------------------------------------

def read_train_ids(
    e3c_root: Path,
) -> set[str]:

    split_file = (
        e3c_root
        / "documentation"
        / "train_test_split.txt"
    )

    if not split_file.exists():
        raise FileNotFoundError(
            f"Official E3C split file not found: "
            f"{split_file}"
        )

    content = split_file.read_text(
        encoding="utf-8",
    )

    match = re.search(
        r"ENGLISH\s*\n([^\n]+)",
        content,
        flags=re.IGNORECASE,
    )

    if not match:
        raise RuntimeError(
            "Could not parse the English training "
            "documents from train_test_split.txt"
        )

    train_ids = set(
        re.findall(
            r"EN\d+",
            match.group(1),
        )
    )

    if len(train_ids) != 36:
        raise RuntimeError(
            "Expected 36 English training documents, "
            f"but found {len(train_ids)}."
        )

    return train_ids


# ---------------------------------------------------------
# Locate E3C Layer 1
# ---------------------------------------------------------

def find_layer1_dir(
    e3c_root: Path,
    explicit: Path | None,
) -> Path:

    if explicit is not None:

        if not explicit.exists():
            raise FileNotFoundError(
                f"Layer-1 directory not found: "
                f"{explicit}"
            )

        return explicit


    candidates = [
        (
            e3c_root
            / "data_annotation"
            / "English"
            / "layer1"
        ),
        (
            e3c_root
            / "data_annotation"
            / "English"
            / "Layer1"
        ),
    ]


    for candidate in candidates:

        if candidate.exists():
            return candidate


    # Fallback in case directory naming differs.

    counts: dict[Path, int] = {}

    files = (
        list(
            e3c_root.rglob("EN*.xml")
        )
        +
        list(
            e3c_root.rglob("EN*.xmi")
        )
    )


    for path in files:

        counts[path.parent] = (
            counts.get(
                path.parent,
                0,
            )
            + 1
        )


    if not counts:

        raise FileNotFoundError(
            "Could not locate E3C English "
            "Layer-1 XML/XMI files."
        )


    layer1_counts = {
        directory: count
        for directory, count
        in counts.items()
        if (
            "layer1"
            in re.sub(
                r"[^a-z0-9]",
                "",
                str(directory).lower(),
            )
        )
    }


    possible = (
        layer1_counts
        if layer1_counts
        else counts
    )


    return max(
        possible,
        key=possible.get,
    )


def document_id(
    path: Path,
) -> str:

    match = re.search(
        r"EN\d+",
        path.name,
    )

    if not match:

        raise ValueError(
            f"Could not determine E3C "
            f"document ID from {path.name}"
        )

    return match.group(0)


def collect_test_files(
    layer1_dir: Path,
    train_ids: set[str],
) -> list[Path]:

    files = (
        list(
            layer1_dir.glob("EN*.xml")
        )
        +
        list(
            layer1_dir.glob("EN*.xmi")
        )
    )


    if not files:

        files = (
            list(
                layer1_dir.rglob("EN*.xml")
            )
            +
            list(
                layer1_dir.rglob("EN*.xmi")
            )
        )


    by_id: dict[str, Path] = {}


    for path in sorted(files):

        by_id.setdefault(
            document_id(path),
            path,
        )


    all_ids = set(by_id)

    test_ids = sorted(
        all_ids - train_ids
    )

    test_files = [
        by_id[doc_id]
        for doc_id
        in test_ids
    ]


    # Official English Layer 1:
    # 84 total = 36 train + 48 test.

    if (
        len(all_ids) != 84
        or len(test_files) != 48
    ):

        raise RuntimeError(
            "Unexpected E3C dataset structure.\n"
            f"Found {len(all_ids)} English "
            f"Layer-1 documents and "
            f"{len(test_files)} test documents.\n"
            "Expected 84 total and 48 test."
        )


    return test_files


# ---------------------------------------------------------
# Read E3C gold annotations
# ---------------------------------------------------------

def load_e3c_gold(
    path: Path,
) -> tuple[
    str,
    list[Span],
    int,
]:

    tree = ET.parse(path)

    root = tree.getroot()


    # UIMA CAS stores the source document
    # in the Sofa sofaString attribute.

    text = None


    for element in root.iter():

        a = xml_attributes(
            element
        )

        if "sofastring" in a:

            text = a["sofastring"]

            break


    if text is None:

        raise RuntimeError(
            f"No UIMA sofaString found "
            f"in {path}"
        )


    gold: list[Span] = []

    seen = set()

    discontinuous_excluded = 0


    for element in root.iter():

        a = xml_attributes(
            element
        )

        tag = normalized_name(
            element.tag
        )


        if (
            "begin" not in a
            or "end" not in a
        ):
            continue


        # Robust identification of
        # E3C CLINENTITY annotations.

        is_clinentity = (
            "clinicalentity" in tag
            or "clinentity" in tag
            or "entityid" in a
        )


        if not is_clinentity:
            continue


        try:

            start = int(
                a["begin"]
            )

            end = int(
                a["end"]
            )

        except ValueError:

            continue


        if (
            start < 0
            or end <= start
            or end > len(text)
        ):
            continue


        # Our NER predicts continuous spans.
        # Discontinuous E3C entities are excluded
        # rather than transformed artificially.

        discontinuous = next(
            (
                value
                for key, value
                in a.items()
                if "discont" in key
            ),
            "",
        )


        if (
            discontinuous
            .strip()
            .lower()
            in {
                "true",
                "1",
                "yes",
            }
        ):

            discontinuous_excluded += 1

            continue


        key = (
            start,
            end,
        )


        if key in seen:
            continue


        seen.add(key)


        gold.append(
            Span(
                start=start,
                end=end,
                text=text[
                    start:end
                ],
                source="e3c-gold",
                label="CLINENTITY",
            )
        )


    gold.sort(
        key=lambda span: (
            span.start,
            span.end,
        )
    )


    return (
        text,
        gold,
        discontinuous_excluded,
    )


# ---------------------------------------------------------
# d4data / biomedical-ner-all
# ---------------------------------------------------------

def predict_d4data(
    text: str,
    threshold: float,
) -> list[Span]:

    pipeline = _load()

    predictions: list[Span] = []

    seen = set()


    # Use exactly the same sentence segmentation
    # and offset reconstruction as biomedical_ner.py.

    for (
        sentence,
        sentence_start,
    ) in _iter_sentences(text):

        results = pipeline(
            sentence
        )


        for result in results:

            score = float(
                result["score"]
            )

            label = result.get(
                "entity_group",
                "",
            )


            if (
                score < threshold
                or label
                not in D4DATA_E3C_LABELS
            ):
                continue


            start = (
                sentence_start
                + int(
                    result["start"]
                )
            )

            end = (
                sentence_start
                + int(
                    result["end"]
                )
            )


            if (
                start < 0
                or end <= start
                or end > len(text)
            ):
                continue


            entity_text = text[
                start:end
            ]


            if not _is_valid(
                entity_text
            ):
                continue


            key = (
                start,
                end,
            )


            if key in seen:
                continue


            seen.add(key)


            predictions.append(
                Span(
                    start=start,
                    end=end,
                    text=entity_text,
                    score=score,
                    source=(
                        "biomedical-ner-all"
                    ),
                    label=label,
                )
            )


    predictions.sort(
        key=lambda span: (
            span.start,
            span.end,
        )
    )


    return predictions


# ---------------------------------------------------------
# Fine-tuned GLiNER
# ---------------------------------------------------------

def predict_gliner(
    text: str,
    model,
    threshold: float,
) -> list[Span]:

    # Same complete label configuration
    # used in FinetunedGLiNERAdapter.

    labels = (
        FINETUNED_LABELS
        +
        [
            label
            for label
            in CARDIO_ONCOLOGY_LABELS
            if label
            not in FINETUNED_LABELS
        ]
    )


    raw_predictions = (
        model.predict_entities(
            text,
            labels,
            threshold=threshold,
        )
    )


    predictions: list[Span] = []

    seen = set()


    for prediction in raw_predictions:

        label = prediction.get(
            "label",
            "",
        )


        if (
            label
            not in GLINER_E3C_LABELS
        ):
            continue


        start = int(
            prediction["start"]
        )

        end = int(
            prediction["end"]
        )


        if (
            start < 0
            or end <= start
            or end > len(text)
        ):
            continue


        key = (
            start,
            end,
        )


        if key in seen:
            continue


        seen.add(key)


        predictions.append(
            Span(
                start=start,
                end=end,
                text=text[
                    start:end
                ],
                score=float(
                    prediction["score"]
                ),
                source=(
                    "gliner-finetuned"
                ),
                label=label,
            )
        )


    predictions.sort(
        key=lambda span: (
            span.start,
            span.end,
        )
    )


    return predictions


# ---------------------------------------------------------
# Ensemble
# ---------------------------------------------------------

def build_ensemble(
    gliner_predictions: list[Span],
    d4data_predictions: list[Span],
    threshold: float,
) -> list[Span]:

    # Both model outputs have already been mapped
    # to the single E3C class CLINENTITY.
    #
    # Apply the same highest-confidence principle
    # used by the project's ensemble.

    candidates = [
        entity
        for entity
        in (
            gliner_predictions
            + d4data_predictions
        )
        if (
            entity.score
            is not None
            and entity.score
            >= threshold
        )
    ]


    candidates.sort(
        key=lambda entity: (
            entity.start,
            -(
                entity.score
                or 0.0
            ),
            entity.end,
        )
    )


    resolved: list[Span] = []


    for entity in candidates:

        overlaps = [
            existing
            for existing
            in resolved
            if (
                entity.start
                < existing.end
                and entity.end
                > existing.start
            )
        ]


        if not overlaps:

            resolved.append(
                entity
            )

            continue


        best_existing = max(
            (
                existing.score
                or 0.0
            )
            for existing
            in overlaps
        )


        if (
            entity.score
            or 0.0
        ) > best_existing:

            for existing in overlaps:

                resolved.remove(
                    existing
                )


            resolved.append(
                entity
            )


    # Exact duplicate protection.

    unique = {}


    for entity in resolved:

        key = (
            entity.start,
            entity.end,
        )

        previous = unique.get(
            key
        )


        if (
            previous is None
            or (
                entity.score
                or 0.0
            )
            >
            (
                previous.score
                or 0.0
            )
        ):

            unique[key] = entity


    return sorted(
        unique.values(),
        key=lambda entity: (
            entity.start,
            entity.end,
        ),
    )


# ---------------------------------------------------------
# Evaluation
# ---------------------------------------------------------

def overlap_chars(
    first: Span,
    second: Span,
) -> int:

    return max(
        0,
        min(
            first.end,
            second.end,
        )
        -
        max(
            first.start,
            second.start,
        ),
    )


def match_spans(
    gold: list[Span],
    predictions: list[Span],
    mode: str,
):

    candidates = []


    for gold_index, gold_span in enumerate(
        gold
    ):

        for (
            prediction_index,
            prediction_span,
        ) in enumerate(
            predictions
        ):

            if mode == "exact":

                if (
                    gold_span.start
                    == prediction_span.start
                    and gold_span.end
                    == prediction_span.end
                ):

                    candidates.append(
                        (
                            1.0,
                            (
                                gold_span.end
                                - gold_span.start
                            ),
                            gold_index,
                            prediction_index,
                        )
                    )


            elif mode == "overlap":

                intersection = (
                    overlap_chars(
                        gold_span,
                        prediction_span,
                    )
                )


                if intersection > 0:

                    union = (
                        max(
                            gold_span.end,
                            prediction_span.end,
                        )
                        -
                        min(
                            gold_span.start,
                            prediction_span.start,
                        )
                    )

                    iou = (
                        intersection
                        / union
                    )


                    candidates.append(
                        (
                            iou,
                            intersection,
                            gold_index,
                            prediction_index,
                        )
                    )


            else:

                raise ValueError(
                    "mode must be "
                    "'exact' or 'overlap'"
                )


    # One-to-one matching.
    #
    # For overlap evaluation, prefer the pair with
    # the highest IoU / overlap.

    candidates.sort(
        reverse=True
    )


    matched_gold = set()

    matched_predictions = set()


    for (
        _,
        _,
        gold_index,
        prediction_index,
    ) in candidates:

        if (
            gold_index
            in matched_gold
            or prediction_index
            in matched_predictions
        ):
            continue


        matched_gold.add(
            gold_index
        )

        matched_predictions.add(
            prediction_index
        )


    tp = len(
        matched_gold
    )

    fp = (
        len(predictions)
        - tp
    )

    fn = (
        len(gold)
        - tp
    )


    return (
        Counts(
            tp=tp,
            fp=fp,
            fn=fn,
        ),
        matched_gold,
        matched_predictions,
    )


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "External NER evaluation on "
            "E3C English Layer 1."
        )
    )


    parser.add_argument(
        "--e3c-root",
        type=Path,
        required=True,
    )


    parser.add_argument(
        "--layer1-dir",
        type=Path,
        default=None,
    )


    parser.add_argument(
        "--gliner-model",
        type=Path,
        default=Path(
            "models/"
            "gliner-cardio-oncology-final/"
            "final"
        ),
    )


    parser.add_argument(
        "--gliner-threshold",
        type=float,
        default=0.40,
    )


    parser.add_argument(
        "--d4data-threshold",
        type=float,
        default=0.70,
    )


    parser.add_argument(
        "--ensemble-threshold",
        type=float,
        default=0.40,
    )


    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "evaluation/results/e3c"
        ),
    )


    args = parser.parse_args()


    if not args.e3c_root.exists():

        raise FileNotFoundError(
            f"E3C root not found: "
            f"{args.e3c_root}"
        )


    if not args.gliner_model.exists():

        raise FileNotFoundError(
            "Final GLiNER checkpoint "
            "not found:\n"
            f"{args.gliner_model}\n\n"
            "The external evaluation "
            "intentionally does NOT "
            "fall back to another model."
        )


    train_ids = read_train_ids(
        args.e3c_root
    )


    layer1_dir = find_layer1_dir(
        args.e3c_root,
        args.layer1_dir,
    )


    test_files = collect_test_files(
        layer1_dir,
        train_ids,
    )


    print(
        f"E3C Layer 1: "
        f"{layer1_dir}"
    )

    print(
        f"Official test documents: "
        f"{len(test_files)}"
    )

    print(
        f"GLiNER checkpoint: "
        f"{args.gliner_model}"
    )

    print(
        f"GLiNER threshold: "
        f"{args.gliner_threshold}"
    )

    print(
        f"d4data threshold: "
        f"{args.d4data_threshold}"
    )

    print(
        f"Ensemble threshold: "
        f"{args.ensemble_threshold}"
    )

    print()


    # Load both models once.

    gliner_model = (
        _load_finetuned_model(
            str(
                args.gliner_model
            )
        )
    )


    _load()


    model_names = (
        "d4data",
        "gliner",
        "ensemble",
    )


    totals = {
        model: {
            "exact": Counts(),
            "overlap": Counts(),
        }
        for model
        in model_names
    }


    details = []

    errors = []

    total_gold = 0

    total_discontinuous = 0


    # -----------------------------------------------------
    # Run the 48 test documents
    # -----------------------------------------------------

    for index, path in enumerate(
        test_files,
        start=1,
    ):

        (
            text,
            gold,
            discontinuous,
        ) = load_e3c_gold(
            path
        )


        total_gold += len(
            gold
        )

        total_discontinuous += (
            discontinuous
        )


        d4data_predictions = (
            predict_d4data(
                text,
                args.d4data_threshold,
            )
        )


        gliner_predictions = (
            predict_gliner(
                text,
                gliner_model,
                args.gliner_threshold,
            )
        )


        ensemble_predictions = (
            build_ensemble(
                gliner_predictions,
                d4data_predictions,
                args.ensemble_threshold,
            )
        )


        predictions = {
            "d4data":
                d4data_predictions,

            "gliner":
                gliner_predictions,

            "ensemble":
                ensemble_predictions,
        }


        doc_id = document_id(
            path
        )


        document_results = {
            "document":
                doc_id,

            "gold":
                len(gold),

            "models":
                {},
        }


        for (
            model_name,
            model_predictions,
        ) in predictions.items():


            (
                exact_counts,
                _,
                _,
            ) = match_spans(
                gold,
                model_predictions,
                "exact",
            )


            (
                overlap_counts,
                matched_gold,
                matched_predictions,
            ) = match_spans(
                gold,
                model_predictions,
                "overlap",
            )


            totals[
                model_name
            ][
                "exact"
            ].add(
                exact_counts
            )


            totals[
                model_name
            ][
                "overlap"
            ].add(
                overlap_counts
            )


            document_results[
                "models"
            ][
                model_name
            ] = {
                "predictions":
                    len(
                        model_predictions
                    ),

                "exact":
                    exact_counts.metrics(),

                "overlap":
                    overlap_counts.metrics(),
            }


            # Save FN and FP examples
            # using the overlap criterion.

            for (
                gold_index,
                gold_span,
            ) in enumerate(
                gold
            ):

                if (
                    gold_index
                    not in matched_gold
                ):

                    errors.append(
                        {
                            "document":
                                doc_id,

                            "model":
                                model_name,

                            "error":
                                "FN_overlap",

                            "start":
                                gold_span.start,

                            "end":
                                gold_span.end,

                            "text":
                                gold_span.text,

                            "label":
                                "CLINENTITY",

                            "score":
                                "",

                            "source":
                                "e3c-gold",
                        }
                    )


            for (
                prediction_index,
                prediction,
            ) in enumerate(
                model_predictions
            ):

                if (
                    prediction_index
                    not in matched_predictions
                ):

                    errors.append(
                        {
                            "document":
                                doc_id,

                            "model":
                                model_name,

                            "error":
                                "FP_overlap",

                            "start":
                                prediction.start,

                            "end":
                                prediction.end,

                            "text":
                                prediction.text,

                            "label":
                                prediction.label
                                or "",

                            "score":
                                prediction.score
                                or "",

                            "source":
                                prediction.source
                                or "",
                        }
                    )


        details.append(
            document_results
        )


        print(
            f"[{index:02d}/48] "
            f"{doc_id}: "
            f"gold={len(gold)} | "
            f"d4data="
            f"{len(d4data_predictions)} | "
            f"gliner="
            f"{len(gliner_predictions)} | "
            f"ensemble="
            f"{len(ensemble_predictions)}"
        )


    # -----------------------------------------------------
    # Final results
    # -----------------------------------------------------

    print(
        "\n=== E3C MICRO RESULTS ==="
    )


    print(
        f"{'Model':<10}"
        f"{'Exact P':>10}"
        f"{'Exact R':>10}"
        f"{'Exact F1':>10}"
        f"{'Ov P':>10}"
        f"{'Ov R':>10}"
        f"{'Ov F1':>10}"
    )


    summary_rows = []


    summary = {
        "dataset":
            (
                "E3C English Layer 1 "
                "official test split"
            ),

        "documents":
            len(
                test_files
            ),

        "continuous_gold_entities":
            total_gold,

        "discontinuous_gold_excluded":
            total_discontinuous,

        "gliner_checkpoint":
            str(
                args.gliner_model
            ),

        "thresholds": {
            "gliner":
                args.gliner_threshold,

            "d4data":
                args.d4data_threshold,

            "ensemble":
                args.ensemble_threshold,
        },

        "results":
            {},
    }


    for model_name in model_names:

        exact = (
            totals[
                model_name
            ][
                "exact"
            ].metrics()
        )


        overlap = (
            totals[
                model_name
            ][
                "overlap"
            ].metrics()
        )


        summary[
            "results"
        ][
            model_name
        ] = {
            "exact":
                exact,

            "overlap":
                overlap,
        }


        print(
            f"{model_name:<10}"
            f"{exact['precision']:>10.3f}"
            f"{exact['recall']:>10.3f}"
            f"{exact['f1']:>10.3f}"
            f"{overlap['precision']:>10.3f}"
            f"{overlap['recall']:>10.3f}"
            f"{overlap['f1']:>10.3f}"
        )


        summary_rows.append(
            {
                "model":
                    model_name,

                "exact_tp":
                    exact["tp"],

                "exact_fp":
                    exact["fp"],

                "exact_fn":
                    exact["fn"],

                "exact_precision":
                    exact["precision"],

                "exact_recall":
                    exact["recall"],

                "exact_f1":
                    exact["f1"],

                "overlap_tp":
                    overlap["tp"],

                "overlap_fp":
                    overlap["fp"],

                "overlap_fn":
                    overlap["fn"],

                "overlap_precision":
                    overlap[
                        "precision"
                    ],

                "overlap_recall":
                    overlap[
                        "recall"
                    ],

                "overlap_f1":
                    overlap["f1"],
            }
        )


    print(
        f"\nContinuous gold entities "
        f"evaluated: {total_gold}"
    )


    print(
        f"Discontinuous gold entities "
        f"excluded: {total_discontinuous}"
    )


    # -----------------------------------------------------
    # Save outputs
    # -----------------------------------------------------

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    with (
        args.output_dir
        / "summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
        )


    with (
        args.output_dir
        / "details.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            details,
            file,
            indent=2,
            ensure_ascii=False,
        )


    with (
        args.output_dir
        / "summary.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                summary_rows[0].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            summary_rows
        )


    error_fields = [
        "document",
        "model",
        "error",
        "start",
        "end",
        "text",
        "label",
        "score",
        "source",
    ]


    with (
        args.output_dir
        / "errors_overlap.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=error_fields,
        )

        writer.writeheader()

        writer.writerows(
            errors
        )


    print(
        f"\nResults saved in: "
        f"{args.output_dir}"
    )


if __name__ == "__main__":
    main()