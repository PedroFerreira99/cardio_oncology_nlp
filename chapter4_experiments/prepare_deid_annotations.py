from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")

ALLOWED_LABELS = {
    "PATIENT", "STAFF", "HOSP", "LOC", "DATE", "AGE", "ID", "PHONE", "EMAIL"
}

ALIASES = {
    "PATIENT": "PATIENT", "PATIENT NAME": "PATIENT", "PATIENT_NAME": "PATIENT",
    "STAFF": "STAFF", "PHYSICIAN": "STAFF", "HEALTHCARE PROFESSIONAL": "STAFF",
    "HEALTHCARE_PROFESSIONAL": "STAFF", "DOCTOR": "STAFF",
    "HOSP": "HOSP", "HOSPITAL": "HOSP",
    "LOC": "LOC", "LOCATION": "LOC",
    "DATE": "DATE", "AGE": "AGE",
    "ID": "ID", "IDENTIFIER": "ID", "MEDICAL RECORD IDENTIFIER": "ID",
    "MEDICAL_RECORD_IDENTIFIER": "ID", "MRN": "ID",
    "PHONE": "PHONE", "TELEPHONE": "PHONE",
    "EMAIL": "EMAIL", "E-MAIL": "EMAIL",
}


def canon(label: str) -> str | None:
    key = label.strip().upper()
    if key == "PROFESSION":
        return None
    mapped = ALIASES.get(key)
    if mapped not in ALLOWED_LABELS:
        raise ValueError(f"Unknown/unsupported label: {label!r}")
    return mapped


def read_reports(reports_dir: Path) -> dict[str, str]:
    reports = {p.stem: p.read_text(encoding="utf-8") for p in sorted(reports_dir.glob("*.txt"))}
    if not reports:
        raise SystemExit(f"No .txt reports found in {reports_dir}")
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create the final de-identification reference CSV: remove PROFESSION and add EMAIL annotations."
    )
    parser.add_argument("--reports-dir", required=True)
    parser.add_argument("--input-annotations", required=True,
                        help="Existing CSV with report_id,start,end,label,text (may include PROFESSION).")
    parser.add_argument("--output", default="chapter4_experiments/deid_annotations.csv")
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir)
    input_path = Path(args.input_annotations)
    output_path = Path(args.output)
    reports = read_reports(reports_dir)

    rows: list[dict[str, str]] = []
    seen: set[tuple[str, int, int, str]] = set()
    removed_profession = 0

    with input_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"report_id", "start", "end", "label", "text"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"Missing columns in input annotations: {sorted(missing)}")

        for line_no, row in enumerate(reader, start=2):
            report_id = Path(row["report_id"].strip()).stem
            if report_id not in reports:
                raise SystemExit(f"Line {line_no}: no report file for {report_id!r}")

            raw_label = row["label"].strip()
            label = canon(raw_label)
            if label is None:
                removed_profession += 1
                continue

            start = int(row["start"])
            end = int(row["end"])
            text = row["text"]
            source = reports[report_id]
            if not (0 <= start < end <= len(source)):
                raise SystemExit(f"Line {line_no}: invalid span {report_id}[{start}:{end}]")
            actual = source[start:end]
            if actual != text:
                raise SystemExit(
                    f"Line {line_no}: span text mismatch for {report_id}[{start}:{end}]\n"
                    f"CSV={text!r}\nSOURCE={actual!r}"
                )

            key = (report_id, start, end, label)
            if key in seen:
                continue
            seen.add(key)
            rows.append({"report_id": report_id, "start": str(start), "end": str(end),
                         "label": label, "text": text})

    added_emails = 0
    for report_id, text in reports.items():
        for m in EMAIL_RE.finditer(text):
            key = (report_id, m.start(), m.end(), "EMAIL")
            if key in seen:
                continue
            seen.add(key)
            rows.append({"report_id": report_id, "start": str(m.start()), "end": str(m.end()),
                         "label": "EMAIL", "text": m.group(0)})
            added_emails += 1

    rows.sort(key=lambda r: (r["report_id"], int(r["start"]), int(r["end"]), r["label"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["report_id", "start", "end", "label", "text"])
        writer.writeheader()
        writer.writerows(rows)

    print("=== Final annotation preparation ===")
    print(f"Reports: {len(reports)}")
    print(f"PROFESSION annotations removed: {removed_profession}")
    print(f"EMAIL annotations added automatically: {added_emails}")
    print(f"Final annotations: {len(rows)}")
    print(f"Written to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
