from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

# -----------------------------------------------------------------------------
# Final anonymisation evaluation for Chapter 4
#
# Expected annotation CSV columns:
# report_id,start,end,label,text
#
# Example:
# report_01,0,10,PATIENT,John Smith
# report_01,42,59,STAFF,Dr. Kevin O'Brien
# report_01,120,142,EMAIL,john.smith@example.com
#
# start is inclusive, end is exclusive, exactly as Python slicing text[start:end].
# -----------------------------------------------------------------------------

ALLOWED_LABELS = {
    "PATIENT",
    "STAFF",
    "HOSP",
    "LOC",
    "DATE",
    "AGE",
    "ID",
    "PHONE",
    "EMAIL",
}

LABEL_ALIASES = {
    "PATIENT": "PATIENT",
    "PATIENT NAME": "PATIENT",
    "PATIENT_NAME": "PATIENT",
    "STAFF": "STAFF",
    "PHYSICIAN": "STAFF",
    "HEALTHCARE PROFESSIONAL": "STAFF",
    "HEALTHCARE_PROFESSIONAL": "STAFF",
    "DOCTOR": "STAFF",
    "HOSP": "HOSP",
    "HOSPITAL": "HOSP",
    "LOC": "LOC",
    "LOCATION": "LOC",
    "DATE": "DATE",
    "AGE": "AGE",
    "ID": "ID",
    "IDENTIFIER": "ID",
    "MEDICAL RECORD IDENTIFIER": "ID",
    "MEDICAL_RECORD_IDENTIFIER": "ID",
    "MRN": "ID",
    "PHONE": "PHONE",
    "TELEPHONE": "PHONE",
    "EMAIL": "EMAIL",
    "E-MAIL": "EMAIL",
}

DISPLAY_LABEL = {
    "PATIENT": "Patient name",
    "STAFF": "Healthcare professional",
    "HOSP": "Hospital",
    "LOC": "Location",
    "DATE": "Date",
    "AGE": "Age",
    "ID": "Medical record identifier",
    "PHONE": "Telephone",
    "EMAIL": "Email",
}

LABEL_ORDER = ["DATE", "STAFF", "HOSP", "AGE", "PATIENT", "PHONE", "EMAIL", "LOC", "ID"]


@dataclass(frozen=True)
class Span:
    report_id: str
    start: int
    end: int
    label: str
    text: str
    source: str = ""
    score: float | None = None


def canonical_label(value: str) -> str:
    key = value.strip().upper()
    if key == "PROFESSION":
        raise ValueError("PROFESSION is outside the final evaluation scope. Remove it from the annotation CSV.")
    if key not in LABEL_ALIASES:
        raise ValueError(f"Unknown PHI label: {value!r}")
    label = LABEL_ALIASES[key]
    if label not in ALLOWED_LABELS:
        raise ValueError(f"Unsupported PHI label after mapping: {label!r}")
    return label


def normalize_report_id(value: str) -> str:
    value = value.strip()
    return Path(value).stem


def read_reports(reports_dir: Path) -> dict[str, str]:
    reports = {}
    for path in sorted(reports_dir.glob("*.txt")):
        report_id = path.stem
        reports[report_id] = path.read_text(encoding="utf-8")
    if not reports:
        raise SystemExit(f"No .txt reports found in: {reports_dir}")
    return reports


def read_annotations(path: Path, reports: dict[str, str]) -> dict[str, list[Span]]:
    annotations: dict[str, list[Span]] = defaultdict(list)
    seen = set()

    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"report_id", "start", "end", "label", "text"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"Annotation CSV is missing columns: {sorted(missing)}")

        for line_no, row in enumerate(reader, start=2):
            report_id = normalize_report_id(row["report_id"])
            if report_id not in reports:
                raise SystemExit(f"Line {line_no}: report_id {report_id!r} has no matching .txt file")

            try:
                start = int(row["start"])
                end = int(row["end"])
                label = canonical_label(row["label"])
            except ValueError as exc:
                raise SystemExit(f"Line {line_no}: {exc}") from exc

            text = row["text"]
            report = reports[report_id]
            if not (0 <= start < end <= len(report)):
                raise SystemExit(
                    f"Line {line_no}: invalid span [{start}:{end}] for report {report_id} "
                    f"with length {len(report)}"
                )

            actual = report[start:end]
            if actual != text:
                raise SystemExit(
                    f"Line {line_no}: annotation text does not match source.\n"
                    f"  CSV:    {text!r}\n"
                    f"  Source: {actual!r}\n"
                    f"  Span:   {report_id}[{start}:{end}]"
                )

            key = (report_id, start, end, label)
            if key in seen:
                raise SystemExit(f"Line {line_no}: duplicate annotation {key}")
            seen.add(key)
            annotations[report_id].append(Span(report_id, start, end, label, text, source="gold"))

    # Ensure all reports have an entry even if no PHI was annotated.
    for report_id in reports:
        annotations.setdefault(report_id, [])

    return annotations


def merge_predictions(model_ents: list[dict], regex_ents: list[dict]) -> list[dict]:
    """Replicate the overlap resolution used by roberta_anonymizer.py, preserving spans."""
    all_ents = list(model_ents)
    for re_ent in regex_ents:
        re_len = re_ent["end"] - re_ent["start"]
        overlapping = [
            e for e in all_ents
            if re_ent["start"] < e["end"] and re_ent["end"] > e["start"]
        ]
        if not overlapping:
            all_ents.append(re_ent)
        else:
            max_len = max(e["end"] - e["start"] for e in overlapping)
            if re_len > max_len:
                for old in overlapping:
                    all_ents.remove(old)
                all_ents.append(re_ent)
    return sorted(all_ents, key=lambda x: (x["start"], x["end"], x["type"]))


def run_predictions(report_id: str, text: str, mode: str, anon_module) -> list[Span]:
    model_ents: list[dict] = []
    regex_ents: list[dict] = []

    if mode in {"hybrid", "model"}:
        model_ents = anon_module._roberta_detect(text)
    if mode in {"hybrid", "regex"}:
        regex_ents = anon_module._regex_detect(text)

    if mode == "hybrid":
        ents = merge_predictions(model_ents, regex_ents)
    elif mode == "model":
        ents = sorted(model_ents, key=lambda x: (x["start"], x["end"], x["type"]))
    else:
        ents = sorted(regex_ents, key=lambda x: (x["start"], x["end"], x["type"]))

    predictions = []
    for e in ents:
        raw_label = str(e["type"]).upper()
        # Ignore outputs outside the declared final evaluation schema.
        if raw_label not in ALLOWED_LABELS:
            continue
        predictions.append(
            Span(
                report_id=report_id,
                start=int(e["start"]),
                end=int(e["end"]),
                label=raw_label,
                text=text[int(e["start"]):int(e["end"])],
                source=mode,
                score=float(e.get("score", 1.0)),
            )
        )
    return predictions


def compatible(gold: Span, pred: Span, criterion: str) -> bool:
    if gold.label != pred.label:
        return False
    if criterion == "exact":
        return gold.start == pred.start and gold.end == pred.end
    return gold.start < pred.end and pred.start < gold.end


def overlap_size(a: Span, b: Span) -> int:
    return max(0, min(a.end, b.end) - max(a.start, b.start))


def match_spans(gold: list[Span], pred: list[Span], criterion: str):
    """One-to-one matching. For relaxed matching, prefer the largest overlap."""
    candidates = []
    for gi, g in enumerate(gold):
        for pi, p in enumerate(pred):
            if compatible(g, p, criterion):
                ov = overlap_size(g, p)
                # Exact candidates naturally have full overlap; for relaxed choose largest overlap first.
                candidates.append((ov, -abs((g.end - g.start) - (p.end - p.start)), gi, pi))

    candidates.sort(reverse=True)
    matched_g = set()
    matched_p = set()
    pairs = []
    for _, _, gi, pi in candidates:
        if gi in matched_g or pi in matched_p:
            continue
        matched_g.add(gi)
        matched_p.add(pi)
        pairs.append((gi, pi))

    tp = len(pairs)
    fp = len(pred) - tp
    fn = len(gold) - tp
    unmatched_gold = [g for i, g in enumerate(gold) if i not in matched_g]
    unmatched_pred = [p for i, p in enumerate(pred) if i not in matched_p]
    return tp, fp, fn, pairs, unmatched_gold, unmatched_pred


def metrics(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def latex_escape(value: str) -> str:
    repl = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in value)


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def write_reference_tex(path: Path, counts: Counter) -> None:
    total = sum(counts.values())
    rows = []
    for label in LABEL_ORDER:
        count = counts.get(label, 0)
        if count == 0:
            continue
        share = 100 * count / total if total else 0.0
        rows.append(f"{latex_escape(DISPLAY_LABEL[label])} & {count} & {share:.1f} \\\\")
    rows.append(r"\midrule")
    rows.append(f"Total & {total} & 100.0 \\\\")
    content = r"""\begin{table}[htbp]
\centering
\caption{Distribution of reference PHI annotations in the anonymisation evaluation set.}
\label{tab:anon_reference_distribution}
\begin{tabular}{lrr}
\toprule
\textbf{PHI category} & \textbf{Reference} & \textbf{Share (\%)} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    path.write_text(content, encoding="utf-8")


def write_overall_tex(path: Path, result: dict) -> None:
    content = rf"""\begin{{table}}[htbp]
\centering
\caption{{Overall anonymisation performance ({result['criterion']} span matching).}}
\label{{tab:anon_overall_{result['criterion']}}}
\begin{{tabular}}{{lc}}
\toprule
\textbf{{Measure}} & \textbf{{Result}} \\
\midrule
Reference PHI expressions & {result['gold']} \\
Predicted PHI expressions & {result['pred']} \\
True positives & {result['tp']} \\
False positives & {result['fp']} \\
False negatives & {result['fn']} \\
Precision & {result['precision']:.3f} \\
Recall & {result['recall']:.3f} \\
F1-score & {result['f1']:.3f} \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    path.write_text(content, encoding="utf-8")


def write_per_type_tex(path: Path, rows: list[dict], criterion: str) -> None:
    tex_rows = []
    for r in rows:
        tex_rows.append(
            f"{latex_escape(r['display'])} & {r['gold']} & {r['tp']} & {r['fp']} & "
            f"{r['fn']} & {r['precision']:.3f} & {r['recall']:.3f} & {r['f1']:.3f} \\\\" 
        )
    content = r"""\begin{table}[htbp]
\centering
\caption{Anonymisation performance by PHI category (""" + criterion + r""" span matching).}
\label{tab:anon_per_type_""" + criterion + r"""}
\scriptsize
\begin{tabular}{lrrrrccc}
\toprule
\textbf{PHI category} & \textbf{Ref.} & \textbf{TP} & \textbf{FP} & \textbf{FN} & \textbf{P} & \textbf{R} & \textbf{F1} \\
\midrule
""" + "\n".join(tex_rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    path.write_text(content, encoding="utf-8")


def evaluate(reports, gold_by_report, pred_by_report, criterion: str):
    total_tp = total_fp = total_fn = 0
    false_negatives: list[Span] = []
    false_positives: list[Span] = []
    per_type = {}

    # Overall + error rows
    for report_id in reports:
        gold = gold_by_report[report_id]
        pred = pred_by_report[report_id]
        tp, fp, fn, _, miss_g, miss_p = match_spans(gold, pred, criterion)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        false_negatives.extend(miss_g)
        false_positives.extend(miss_p)

    # Per type (same one-to-one matching, restricted to each label)
    for label in LABEL_ORDER:
        g_total = p_total = tp_total = fp_total = fn_total = 0
        for report_id in reports:
            gold = [s for s in gold_by_report[report_id] if s.label == label]
            pred = [s for s in pred_by_report[report_id] if s.label == label]
            tp, fp, fn, *_ = match_spans(gold, pred, criterion)
            g_total += len(gold)
            p_total += len(pred)
            tp_total += tp
            fp_total += fp
            fn_total += fn
        if g_total == 0 and p_total == 0:
            continue
        p, r, f1 = metrics(tp_total, fp_total, fn_total)
        per_type[label] = {
            "label": label,
            "display": DISPLAY_LABEL[label],
            "gold": g_total,
            "pred": p_total,
            "tp": tp_total,
            "fp": fp_total,
            "fn": fn_total,
            "precision": p,
            "recall": r,
            "f1": f1,
        }

    precision, recall, f1 = metrics(total_tp, total_fp, total_fn)
    overall = {
        "criterion": criterion,
        "gold": sum(len(v) for v in gold_by_report.values()),
        "pred": sum(len(v) for v in pred_by_report.values()),
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
    return overall, per_type, false_negatives, false_positives


def main() -> None:
    parser = argparse.ArgumentParser(description="Final Chapter 4 anonymisation evaluation.")
    parser.add_argument("--reports-dir", required=True, help="Directory containing the 20 UTF-8 .txt reports.")
    parser.add_argument("--annotations", required=True, help="CSV with report_id,start,end,label,text.")
    parser.add_argument("--project-root", default=".", help="Project root containing src/.")
    parser.add_argument("--output-dir", default="chapter4_results/deid_final", help="Output directory.")
    parser.add_argument("--mode", choices=["hybrid", "model", "regex"], default="hybrid")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    reports_dir = Path(args.reports_dir)
    if not reports_dir.is_absolute():
        reports_dir = project_root / reports_dir
    annotations_path = Path(args.annotations)
    if not annotations_path.is_absolute():
        annotations_path = project_root / annotations_path
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(project_root))
    import src.adapters.anonymizers.roberta_anonymizer as anon_module

    reports = read_reports(reports_dir)
    gold_by_report = read_annotations(annotations_path, reports)

    pred_by_report: dict[str, list[Span]] = {}
    for i, (report_id, text) in enumerate(reports.items(), start=1):
        print(f"[{i}/{len(reports)}] {report_id}")
        pred_by_report[report_id] = run_predictions(report_id, text, args.mode, anon_module)

    # Save all predictions once.
    pred_rows = []
    for report_id in reports:
        for p in pred_by_report[report_id]:
            pred_rows.append([
                p.report_id, p.start, p.end, p.label, p.text,
                f"{p.score:.3f}" if p.score is not None else "", p.source,
            ])
    write_csv(
        out_dir / f"predictions_{args.mode}.csv",
        ["report_id", "start", "end", "label", "text", "score", "source"],
        pred_rows,
    )

    reference_counts = Counter(s.label for spans in gold_by_report.values() for s in spans)
    ref_rows = []
    total_gold = sum(reference_counts.values())
    for label in LABEL_ORDER:
        count = reference_counts.get(label, 0)
        if count:
            ref_rows.append([DISPLAY_LABEL[label], count, f"{100 * count / total_gold:.1f}"])
    write_csv(out_dir / "reference_distribution.csv", ["PHI category", "Reference", "Share (%)"], ref_rows)
    write_reference_tex(out_dir / "deid_reference_distribution.tex", reference_counts)

    summary_lines = [
        f"Mode: {args.mode}",
        f"Reports: {len(reports)}",
        f"Reference PHI expressions: {total_gold}",
        "",
    ]

    overall_csv_rows = []
    for criterion in ("exact", "overlap"):
        overall, per_type, fns, fps = evaluate(reports, gold_by_report, pred_by_report, criterion)

        overall_csv_rows.append([
            criterion, overall["gold"], overall["pred"], overall["tp"], overall["fp"], overall["fn"],
            f"{overall['precision']:.6f}", f"{overall['recall']:.6f}", f"{overall['f1']:.6f}",
        ])

        per_type_rows = [per_type[label] for label in LABEL_ORDER if label in per_type]
        write_csv(
            out_dir / f"per_type_{criterion}.csv",
            ["label", "PHI category", "reference", "predicted", "TP", "FP", "FN", "precision", "recall", "f1"],
            [[
                r["label"], r["display"], r["gold"], r["pred"], r["tp"], r["fp"], r["fn"],
                f"{r['precision']:.6f}", f"{r['recall']:.6f}", f"{r['f1']:.6f}",
            ] for r in per_type_rows],
        )
        write_overall_tex(out_dir / f"deid_overall_{criterion}.tex", overall)
        write_per_type_tex(out_dir / f"deid_per_type_{criterion}.tex", per_type_rows, criterion)

        write_csv(
            out_dir / f"false_negatives_{criterion}.csv",
            ["report_id", "start", "end", "label", "PHI category", "text"],
            [[x.report_id, x.start, x.end, x.label, DISPLAY_LABEL[x.label], x.text] for x in fns],
        )
        write_csv(
            out_dir / f"false_positives_{criterion}.csv",
            ["report_id", "start", "end", "label", "PHI category", "text", "score"],
            [[
                x.report_id, x.start, x.end, x.label, DISPLAY_LABEL[x.label], x.text,
                f"{x.score:.3f}" if x.score is not None else "",
            ] for x in fps],
        )

        summary_lines.extend([
            f"{criterion.upper()} MATCHING",
            f"TP={overall['tp']}  FP={overall['fp']}  FN={overall['fn']}",
            f"Precision={overall['precision']:.3f}",
            f"Recall={overall['recall']:.3f}",
            f"F1={overall['f1']:.3f}",
            "",
        ])

    write_csv(
        out_dir / "overall_metrics.csv",
        ["criterion", "reference", "predicted", "TP", "FP", "FN", "precision", "recall", "f1"],
        overall_csv_rows,
    )

    (out_dir / "chapter4_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    print("\n=== Final anonymisation evaluation ===")
    print("\n".join(summary_lines))
    print(f"Results written to: {out_dir}")
    print("Use deid_reference_distribution.tex, deid_overall_exact.tex and deid_per_type_exact.tex in Overleaf.")
    print("The overlap tables are useful as a secondary boundary-tolerant analysis.")


if __name__ == "__main__":
    main()
