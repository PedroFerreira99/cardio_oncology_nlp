from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

# Save this script in the project root (the folder that contains src/),
# or run it with --project-root pointing to that folder.

DEFAULT_REPORT = """Patient: John Smith, a 67-year-old man, was evaluated at Massachusetts General Hospital on 12/03/2025.
MRN 12345678. Contact number: 617-555-1234. The patient was reviewed by Dr. Kevin OBrien for heart failure after chemotherapy."""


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


def write_phi_csv(path: Path, phi_entities) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["original", "phi_type", "replacement", "score"])
        for p in phi_entities:
            writer.writerow([p.original, p.phi_type, p.replacement, f"{p.score:.3f}"])


def write_phi_tex(path: Path, phi_entities) -> None:
    rows = []
    for p in phi_entities:
        rows.append(
            f"{latex_escape(p.original)} & {latex_escape(p.phi_type)} & "
            f"{latex_escape(p.replacement)} & {p.score:.3f} \\\\"
        )

    content = r"""\begin{table}[htbp]
\centering
\caption{Identifying expressions detected in the preliminary de-identification experiment.}
\label{tab:deid-detected-phi}
\begin{tabular}{p{4.5cm}p{2.5cm}p{3.5cm}c}
\toprule
\textbf{Detected expression} & \textbf{PHI type} & \textbf{Replacement} & \textbf{Score} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    path.write_text(content, encoding="utf-8")


def write_comparison_tex(path: Path, original: str, anonymized: str) -> None:
    content = r"""\begin{table}[htbp]
\centering
\caption{Example of the de-identification applied to the clinical text.}
\label{tab:anonymization-example}
\begin{tabular}{p{0.44\textwidth}p{0.44\textwidth}}
\toprule
\textbf{Original text} & \textbf{De-identified text} \\
\midrule
""" + latex_escape(original) + " & " + latex_escape(anonymized) + r""" \\
\bottomrule
\end{tabular}
\end{table}
"""
    path.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the preliminary Chapter 4 de-identification experiment.")
    parser.add_argument("--input", help="UTF-8 .txt file containing the clinical report.")
    parser.add_argument("--project-root", default=".", help="Project root containing src/ (default: current directory).")
    parser.add_argument("--output-dir", default="chapter4_results/deid", help="Directory for generated results.")
    parser.add_argument("--regex-only", action="store_true", help="Disable the RoBERTa model and use rules only.")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    sys.path.insert(0, str(project_root))

    from src.adapters.anonymizers.roberta_anonymizer import RoBERTaAnonymizer

    text = read_report(args.input)
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    anonymizer = RoBERTaAnonymizer(use_model=not args.regex_only)
    anonymized, phi_entities = anonymizer.anonymize(text)

    type_counts = Counter(p.phi_type for p in phi_entities)

    (out_dir / "original_report.txt").write_text(text + "\n", encoding="utf-8")
    (out_dir / "deidentified_report.txt").write_text(anonymized + "\n", encoding="utf-8")
    write_phi_csv(out_dir / "deid_entities.csv", phi_entities)
    write_phi_tex(out_dir / "deid_entities.tex", phi_entities)
    write_comparison_tex(out_dir / "deid_comparison.tex", text, anonymized)

    with (out_dir / "deid_type_distribution.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["phi_type", "count"])
        for phi_type, count in sorted(type_counts.items()):
            writer.writerow([phi_type, count])

    print("\n=== De-identification preliminary experiment ===")
    print(f"PHI expressions detected: {len(phi_entities)}")
    print("\nDetected PHI:")
    for p in phi_entities:
        print(f"- {p.original!r} | {p.phi_type} | {p.replacement} | {p.score:.3f}")

    print("\n--- Original text ---")
    print(text)
    print("\n--- De-identified text ---")
    print(anonymized)
    print(f"\nResults written to: {out_dir}")
    print("Use deid_entities.tex and/or deid_comparison.tex directly in Overleaf if desired.")


if __name__ == "__main__":
    main()
