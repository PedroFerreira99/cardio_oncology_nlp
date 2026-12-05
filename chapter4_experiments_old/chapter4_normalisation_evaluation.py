from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


def read_reference(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def safe_div(a: int, b: int) -> float:
    return a / b if b else 0.0


def latex_escape(value: str) -> str:
    return (
        str(value)
        .replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Final evaluation of the curated cardio-oncology semantic normaliser."
    )
    parser.add_argument(
        "--reference",
        default="chapter4_experiments/semantic_normalisation_reference.csv",
    )
    parser.add_argument(
        "--project-root",
        default=".",
    )
    parser.add_argument(
        "--output-dir",
        default="chapter4_results/normalisation_final",
    )
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    sys.path.insert(0, str(project_root))

    reference_path = (
        (project_root / args.reference).resolve()
        if not Path(args.reference).is_absolute()
        else Path(args.reference)
    )
    output_dir = (
        (project_root / args.output_dir).resolve()
        if not Path(args.output_dir).is_absolute()
        else Path(args.output_dir)
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    from src.adapters.normalizers.clinical_normalizer import (
        ClinicalNormalizer,
        CARDIO_ONCOLOGY_ONTOLOGY,
    )
    from src.domain.entities.clinical import ClinicalEntity, EntityType

    normalizer = ClinicalNormalizer()
    rows = read_reference(reference_path)

    detail_rows = []
    aggregate = defaultdict(lambda: {
        "n": 0,
        "mapped": 0,
        "correct": 0,
        "correct_rejection": 0,
        "false_mapping": 0,
    })

    total_positive = 0
    mapped_positive = 0
    correct_positive = 0
    total_negative = 0
    correct_rejections = 0
    false_mappings = 0

    for row in rows:
        text = row["input_text"]
        expected_status = row["expected_status"].strip().lower()
        expected_cui = row["expected_umls_cui"].strip()
        expected_snomed = row["expected_snomed_id"].strip()
        expected_norm = row["expected_normalized_term"].strip()
        expected_code = row["expected_code"].strip()

        # Determine expected category only for constructing a valid ClinicalEntity.
        cat = row["category"].lower()
        if "medication" in cat:
            etype = EntityType.MEDICATION
        elif "cancer" in cat:
            etype = EntityType.CANCER_TYPE
        elif "examination" in cat or "biomarker" in cat:
            etype = EntityType.EXAM
        elif "diagnosis" in cat or "cardiotoxicity" in cat:
            etype = EntityType.DIAGNOSIS
        else:
            etype = EntityType.FINDING

        entity = ClinicalEntity(
            text=text,
            entity_type=etype,
            normalized_term=text,
            confidence=1.0,
            start=0,
            end=len(text),
            source="normalisation-evaluation",
        )

        # Determine matching path independently of the normalizer output.
        key = text.lower().strip()
        if key in CARDIO_ONCOLOGY_ONTOLOGY:
            observed_match_type = "exact"
        else:
            looked_up = normalizer._lookup(text)
            observed_match_type = "partial" if looked_up else "unmapped"

        result = normalizer.normalize_entity(entity)
        mapped = bool(result.umls_cui)

        observed_cui = result.umls_cui or ""
        observed_snomed = result.snomed_id or ""
        observed_normalized = result.normalized_term or ""

        # The implementation stores ICD-10/ATC inside normalized_term.
        observed_code = ""
        if "[" in observed_normalized and observed_normalized.endswith("]"):
            observed_code = observed_normalized.rsplit("[", 1)[1][:-1]
            observed_base_term = observed_normalized.rsplit("[", 1)[0].strip()
        else:
            observed_base_term = observed_normalized

        if expected_status == "unmapped":
            total_negative += 1
            correct = not mapped
            if correct:
                correct_rejections += 1
            else:
                false_mappings += 1
        else:
            total_positive += 1
            if mapped:
                mapped_positive += 1

            # Correctness requires concept identity, not merely "something mapped".
            correct = (
                mapped
                and observed_cui == expected_cui
                and observed_snomed == expected_snomed
                and observed_base_term == expected_norm
                and observed_code == expected_code
            )
            if correct:
                correct_positive += 1

        group = row["category"]
        aggregate[group]["n"] += 1
        aggregate[group]["mapped"] += int(mapped)
        aggregate[group]["correct"] += int(correct)
        aggregate[group]["correct_rejection"] += int(expected_status == "unmapped" and correct)
        aggregate[group]["false_mapping"] += int(expected_status == "unmapped" and mapped)

        detail_rows.append({
            **row,
            "observed_match_type": observed_match_type,
            "mapped": int(mapped),
            "observed_normalized_term": observed_base_term,
            "observed_umls_cui": observed_cui,
            "observed_snomed_id": observed_snomed,
            "observed_code": observed_code,
            "correct": int(correct),
        })

    coverage = safe_div(mapped_positive, total_positive)
    mapping_accuracy = safe_div(correct_positive, mapped_positive)
    end_to_end_accuracy = safe_div(correct_positive, total_positive)
    rejection_accuracy = safe_div(correct_rejections, total_negative)
    false_mapping_rate = safe_div(false_mappings, total_negative)

    by_expected = {}
    for status in ("exact", "partial", "unmapped"):
        subset = [r for r in detail_rows if r["expected_status"] == status]
        n = len(subset)
        mapped_n = sum(int(r["mapped"]) for r in subset)
        correct_n = sum(int(r["correct"]) for r in subset)
        by_expected[status] = {
            "n": n,
            "mapped": mapped_n,
            "correct": correct_n,
            "coverage": safe_div(mapped_n, n) if status != "unmapped" else None,
            "accuracy": safe_div(correct_n, mapped_n) if status != "unmapped" and mapped_n else (
                safe_div(correct_n, n) if status == "unmapped" else 0.0
            ),
        }

    category_rows = []
    for category, stats in sorted(aggregate.items()):
        category_rows.append({
            "category": category,
            "n": stats["n"],
            "mapped": stats["mapped"],
            "correct": stats["correct"],
            "accuracy": safe_div(stats["correct"], stats["n"]),
            "false_mappings": stats["false_mapping"],
        })

    write_csv(
        output_dir / "normalisation_detailed_results.csv",
        detail_rows,
        list(detail_rows[0].keys()),
    )
    write_csv(
        output_dir / "normalisation_by_category.csv",
        category_rows,
        ["category", "n", "mapped", "correct", "accuracy", "false_mappings"],
    )

    error_rows = [r for r in detail_rows if not int(r["correct"])]
    write_csv(
        output_dir / "normalisation_errors.csv",
        error_rows,
        list(detail_rows[0].keys()),
    )

    summary = {
        "total_cases": len(rows),
        "positive_cases": total_positive,
        "negative_cases": total_negative,
        "mapped_positive": mapped_positive,
        "correct_positive": correct_positive,
        "coverage": coverage,
        "mapping_accuracy_among_mapped": mapping_accuracy,
        "end_to_end_positive_accuracy": end_to_end_accuracy,
        "correct_rejections": correct_rejections,
        "false_mappings": false_mappings,
        "rejection_accuracy": rejection_accuracy,
        "false_mapping_rate": false_mapping_rate,
        "by_expected_status": by_expected,
    }

    (output_dir / "normalisation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # LaTeX summary table
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Final semantic normalisation evaluation.}",
        r"\label{tab:normalisation_final}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"\textbf{Subset} & \textbf{N} & \textbf{Coverage} & \textbf{Accuracy} \\",
        r"\midrule",
    ]
    for status, label in (
        ("exact", "Exact dictionary forms"),
        ("partial", "Partial/extended forms"),
    ):
        s = by_expected[status]
        lines.append(
            f"{label} & {s['n']} & {s['coverage']:.3f} & {s['accuracy']:.3f} \\\\"
        )
    s = by_expected["unmapped"]
    lines.append(
        f"Expected unmapped & {s['n']} & -- & {s['accuracy']:.3f} \\\\"
    )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (output_dir / "normalisation_final.tex").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    txt = f"""FINAL SEMANTIC NORMALISATION EVALUATION

Total cases: {len(rows)}
Positive in-scope cases: {total_positive}
Negative/unmapped cases: {total_negative}

Positive coverage: {coverage:.3f}
Mapping accuracy among mapped positives: {mapping_accuracy:.3f}
End-to-end positive accuracy: {end_to_end_accuracy:.3f}

Correct rejection rate: {rejection_accuracy:.3f}
False mapping rate: {false_mapping_rate:.3f}

EXACT
N={by_expected['exact']['n']}
Coverage={by_expected['exact']['coverage']:.3f}
Accuracy={by_expected['exact']['accuracy']:.3f}

PARTIAL
N={by_expected['partial']['n']}
Coverage={by_expected['partial']['coverage']:.3f}
Accuracy={by_expected['partial']['accuracy']:.3f}

UNMAPPED
N={by_expected['unmapped']['n']}
Correct rejection={by_expected['unmapped']['accuracy']:.3f}
"""
    (output_dir / "normalisation_summary.txt").write_text(txt, encoding="utf-8")

    print(txt)
    print(f"Results written to: {output_dir}")


if __name__ == "__main__":
    main()
