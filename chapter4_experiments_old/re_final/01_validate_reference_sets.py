from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from collections import Counter

from re_common import (
    ALL_LABELS, ENTITY_TYPES, load_jsonl
)

FILES = [
    "re_development_challenge.jsonl",
    "re_final_challenge.jsonl",
    "re_final_cardio_oncology_reports.jsonl",
]

def validate(path: Path):
    cases=load_jsonl(path)
    errors=[]
    labels=Counter()
    for c in cases:
        text=c["text"]
        ids=set()
        for e in c["entities"]:
            if e["id"] in ids:
                errors.append(f"{c['case_id']}: duplicate entity id {e['id']}")
            ids.add(e["id"])
            if e["type"] not in ENTITY_TYPES:
                errors.append(f"{c['case_id']}: bad entity type {e['type']}")
            if text[e["start"]:e["end"]] != e["text"]:
                errors.append(f"{c['case_id']}: bad span for {e['text']!r}")
        expected={(a["id"],b["id"]) for a in c["entities"] for b in c["entities"] if a["id"]!=b["id"]}
        got={(p["head"],p["tail"]) for p in c["pairs"]}
        if expected!=got:
            errors.append(f"{c['case_id']}: pair coverage mismatch")
        for p in c["pairs"]:
            if p["label"] not in ALL_LABELS:
                errors.append(f"{c['case_id']}: bad label {p['label']!r}")
            labels[p["label"]]+=1
    return cases,labels,errors

def main():
    root=PROJECT_ROOT
    base=root/"chapter4_experiments/re_final_data"
    any_errors=False
    for name in FILES:
        path=base/name
        cases,labels,errors=validate(path)
        print(f"\n=== {name} ===")
        print(f"Cases: {len(cases)}")
        print(f"Pairs: {sum(labels.values())}")
        for label,count in labels.items():
            print(f"  {label}: {count}")
        if errors:
            any_errors=True
            for e in errors[:50]:
                print("ERROR:",e)
        else:
            print("Validation: OK")
    if any_errors:
        raise SystemExit(1)

if __name__=="__main__":
    main()
