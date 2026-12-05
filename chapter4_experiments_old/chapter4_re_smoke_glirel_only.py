from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


RELATION_NAME_MAP = {
    "CAUSES": "causes",
    "TREATS": "treats",
    "INDICATES": "indicates",
    "CONTRAINDICATED": "contraindicated for",
    "ASSOCIATED_WITH": "associated with",
    "REVEALS": "reveals",
    "REDUCES": "reduces",
    "INCREASES": "increases risk of",
}


def load_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def relation_name(value) -> str:
    name = getattr(value, "name", "")
    if name in RELATION_NAME_MAP:
        return RELATION_NAME_MAP[name]
    return str(getattr(value, "value", value)).strip().lower()


def entity_type_name(value) -> str:
    return str(
        getattr(value, "name", getattr(value, "value", value))
    ).upper()


def safe_div(a, b):
    return a / b if b else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reference",
        default="chapter4_experiments/re_smoke_reference.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        default="chapter4_results/re_smoke_glirel_only",
    )
    args = parser.parse_args()

    root = Path(".").resolve()
    sys.path.insert(0, str(root))

    from src.domain.entities.clinical import ClinicalEntity, EntityType
    from src.adapters.re.glirel_re import GLiRELAdapter

    cases = load_jsonl((root / args.reference).resolve())
    out = (root / args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    adapter = GLiRELAdapter(threshold=0.4)

    tp = fp = fn = 0
    rows = []

    for i, case in enumerate(cases, 1):
        print(f"[{i}/{len(cases)}] {case['id']}")

        entities = []
        for e in case["entities"]:
            entities.append(
                ClinicalEntity(
                    text=e["text"],
                    entity_type=getattr(EntityType, e["entity_type"]),
                    confidence=1.0,
                    start=e["start"],
                    end=e["end"],
                    source="re-smoke-reference",
                )
            )

        preds_raw = adapter.extract_relations_glirel_only(
            case["text"],
            entities,
        )

        preds = {
            (
                r.head.start,
                r.head.end,
                relation_name(r.relation),
                r.tail.start,
                r.tail.end,
            )
            for r in preds_raw
        }

        gold = set()
        for g in case["relations"]:
            h = case["entities"][g["head"]]
            t = case["entities"][g["tail"]]
            gold.add(
                (
                    h["start"],
                    h["end"],
                    g["relation"],
                    t["start"],
                    t["end"],
                )
            )

        case_tp = len(preds & gold)
        case_fp = len(preds - gold)
        case_fn = len(gold - preds)

        tp += case_tp
        fp += case_fp
        fn += case_fn

        rows.append({
            "case_id": case["id"],
            "gold_relations": len(gold),
            "predicted_relations": len(preds),
            "tp": case_tp,
            "fp": case_fp,
            "fn": case_fn,
        })

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)

    with (out / "re_smoke_glirel_only.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "case_id",
                "gold_relations",
                "predicted_relations",
                "tp",
                "fp",
                "fn",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = (
        "=== GLiREL-ONLY SMOKE TEST ===\n"
        f"TP={tp} FP={fp} FN={fn}\n"
        f"Precision={precision:.3f}\n"
        f"Recall={recall:.3f}\n"
        f"F1={f1:.3f}\n"
    )

    (out / "re_smoke_summary.txt").write_text(
        summary,
        encoding="utf-8",
    )

    print()
    print(summary)
    print(f"Results written to: {out}")


if __name__ == "__main__":
    main()
