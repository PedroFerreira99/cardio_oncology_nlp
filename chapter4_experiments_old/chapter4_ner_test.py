from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

# Save this script in the project root (the folder that contains src/),
# or run it with --project-root pointing to that folder.

ENTITY_TYPE_EN = {
    "diagnóstico": "Diagnosis",
    "medicamento": "Medication",
    "procedimento": "Procedure",
    "exame": "Examination",
    "achado_clinico": "Clinical finding",
    "cardiotoxicidade": "Cardiotoxicity",
    "tipo_cancro": "Cancer type",
    "outro": "Other",
}

DEFAULT_REPORT = """Patient with a history of hypertension, type 2 diabetes and heart failure.
The patient is a smoker and presents relevant cardiovascular findings, including blood pressure measurements and assessment of the left ventricular ejection fraction."""


def latex_escape(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in value)


def read_report(path: str | None) -> str:
    if path:
        return Path(path).read_text(encoding="utf-8").strip()
    return DEFAULT_REPORT.strip()


def write_entities_csv(path: Path, entities) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "entity_type", "confidence", "start", "end", "source"])
        for e in entities:
            type_value = e.entity_type.value if hasattr(e.entity_type, "value") else str(e.entity_type)
            writer.writerow([
                e.text,
                ENTITY_TYPE_EN.get(type_value, type_value),
                f"{e.confidence:.3f}",
                e.start,
                e.end,
                e.source or "",
            ])


def write_entities_tex(path: Path, entities) -> None:
    rows = []
    for e in entities:
        type_value = e.entity_type.value if hasattr(e.entity_type, "value") else str(e.entity_type)
        type_en = ENTITY_TYPE_EN.get(type_value, type_value)
        rows.append(
            f"{latex_escape(e.text)} & {latex_escape(type_en)} & {e.confidence:.3f} \\\\"
        )

    content = r"""\begin{table}[htbp]
\centering
\caption{Entities extracted by GLiNER-BioMed in the preliminary experiment.}
\label{tab:ner-extracted-entities}
\begin{tabular}{p{6cm}p{4cm}c}
\toprule
\textbf{Extracted expression} & \textbf{Entity type} & \textbf{Confidence} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    path.write_text(content, encoding="utf-8")


def write_metrics_csv(path: Path, metrics: list[tuple[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerows(metrics)


def write_metrics_tex(path: Path, metrics: list[tuple[str, str]]) -> None:
    rows = [f"{latex_escape(k)} & {latex_escape(v)} \\\\" for k, v in metrics]
    content = r"""\begin{table}[htbp]
\centering
\caption{Operational results obtained in the preliminary GLiNER-BioMed experiment.}
\label{tab:ner-operational-metrics}
\begin{tabular}{lc}
\toprule
\textbf{Metric} & \textbf{Value} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    path.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the preliminary Chapter 4 GLiNER-BioMed experiment.")
    parser.add_argument("--input", help="UTF-8 .txt file containing the clinical report.")
    parser.add_argument("--threshold", type=float, default=0.4, help="GLiNER confidence threshold (default: 0.4).")
    parser.add_argument("--project-root", default=".", help="Project root containing src/ (default: current directory).")
    parser.add_argument("--output-dir", default="chapter4_results/ner", help="Directory for generated results.")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    sys.path.insert(0, str(project_root))

    from src.adapters.ner.gliner_ner import GLiNERAdapter

    text = read_report(args.input)
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    model = GLiNERAdapter(threshold=args.threshold)
    entities = model.extract(text)
    entities = sorted(
        entities,
        key=lambda e: (
            e.start if e.start is not None else 10**12,
            e.end if e.end is not None else 10**12,
            -e.confidence,
        ),
    )

    confidences = [e.confidence for e in entities]
    word_count = len(text.split())
    low_conf = sum(c < 0.6 for c in confidences)
    per_100_words = (len(entities) / word_count * 100) if word_count else 0.0

    type_counts = Counter()
    for e in entities:
        type_value = e.entity_type.value if hasattr(e.entity_type, "value") else str(e.entity_type)
        type_counts[ENTITY_TYPE_EN.get(type_value, type_value)] += 1

    metrics = [
        ("Report word count", str(word_count)),
        ("Entities extracted", str(len(entities))),
        ("Average confidence", f"{mean(confidences):.3f}" if confidences else "N/A"),
        ("Minimum confidence", f"{min(confidences):.3f}" if confidences else "N/A"),
        ("Maximum confidence", f"{max(confidences):.3f}" if confidences else "N/A"),
        ("Predictions with confidence below 0.6", str(low_conf)),
        ("Entities per 100 words", f"{per_100_words:.2f}"),
    ]

    (out_dir / "clinical_report.txt").write_text(text + "\n", encoding="utf-8")
    write_entities_csv(out_dir / "ner_entities.csv", entities)
    write_entities_tex(out_dir / "ner_entities.tex", entities)
    write_metrics_csv(out_dir / "ner_metrics.csv", metrics)
    write_metrics_tex(out_dir / "ner_metrics.tex", metrics)

    with (out_dir / "ner_type_distribution.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["entity_type", "count"])
        for entity_type, count in sorted(type_counts.items()):
            writer.writerow([entity_type, count])

    print("\n=== GLiNER-BioMed preliminary experiment ===")
    print(f"Threshold: {args.threshold}")
    print(f"Words: {word_count}")
    print(f"Entities: {len(entities)}")
    print(f"Average confidence: {mean(confidences):.3f}" if confidences else "Average confidence: N/A")
    print(f"Predictions below 0.6: {low_conf}")
    print("\nEntities:")
    for e in entities:
        type_value = e.entity_type.value if hasattr(e.entity_type, "value") else str(e.entity_type)
        print(f"- {e.text!r} | {ENTITY_TYPE_EN.get(type_value, type_value)} | {e.confidence:.3f}")

    print(f"\nResults written to: {out_dir}")
    print("Use ner_entities.tex and ner_metrics.tex directly in Overleaf if desired.")


if __name__ == "__main__":
    main()
