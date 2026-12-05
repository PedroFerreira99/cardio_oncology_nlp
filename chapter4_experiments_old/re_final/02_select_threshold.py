from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import argparse

from re_common import (
    POSITIVE_LABELS, confusion_oracle, load_jsonl, make_gold_entities,
    predictions_as_pair_map, summary_from_confusion, write_csv, write_json,
    relation_label, pair_key_from_relation, dedupe_highest_per_directed_pair
)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="chapter4_experiments/re_final_data/re_development_challenge.jsonl")
    p.add_argument("--out",default="chapter4_results/re_final/development")
    p.add_argument("--min",type=float,default=0.20)
    p.add_argument("--max",type=float,default=0.70)
    p.add_argument("--step",type=float,default=0.05)
    args=p.parse_args()

    from src.adapters.re.glirel_re import GLiRELAdapter

    root=PROJECT_ROOT
    cases=load_jsonl(root/args.data)
    out=root/args.out; out.mkdir(parents=True,exist_ok=True)

    adapter=GLiRELAdapter(threshold=args.min)
    raw={}
    for i,c in enumerate(cases,1):
        print(f"[{i}/{len(cases)}] development | {c['case_id']}")
        rels=adapter.extract_relations_glirel_only(c["text"],make_gold_entities(c))
        raw[c["case_id"]]=dedupe_highest_per_directed_pair(rels)

    thresholds=[]
    x=args.min
    while x <= args.max+1e-9:
        thresholds.append(round(x,10)); x+=args.step

    rows=[]
    for th in thresholds:
        pred={}
        for c in cases:
            pairmap={}
            for r in raw[c["case_id"]]:
                if float(r.confidence)<th: continue
                lbl=relation_label(r.relation)
                if lbl in POSITIVE_LABELS:
                    pairmap[pair_key_from_relation(r)]=lbl
            pred[c["case_id"]]=pairmap

        s=summary_from_confusion(confusion_oracle(cases,pred))
        rows.append({
            "threshold":th,
            "accuracy_including_none":s["accuracy_including_none"],
            "micro_precision":s["micro"]["precision"],
            "micro_recall":s["micro"]["recall"],
            "micro_f1":s["micro"]["f1"],
            "macro_precision":s["macro"]["precision"],
            "macro_recall":s["macro"]["recall"],
            "macro_f1":s["macro"]["f1"],
        })

    best=max(rows,key=lambda r:(r["macro_f1"],r["micro_f1"],r["threshold"]))
    write_csv(out/"threshold_search.csv",rows)

    config={
        "threshold":best["threshold"],
        "top_k":1,
        "selection_dataset":"controlled development challenge set",
        "selection_metric":"positive-class macro-F1; positive-relation micro-F1 tie-break; higher threshold final tie-break",
        "development_macro_f1":best["macro_f1"],
        "development_micro_f1":best["micro_f1"],
        "relation_labels":POSITIVE_LABELS,
    }
    write_json(root/"chapter4_experiments/re_final_data/re_frozen_config.json",config)

    print("\n=== THRESHOLD SELECTION — DEVELOPMENT ONLY ===")
    for r in rows:
        flag=" <-- SELECTED" if r["threshold"]==best["threshold"] else ""
        print(f"{r['threshold']:.2f}: microF1={r['micro_f1']:.3f} macroF1={r['macro_f1']:.3f}{flag}")
    print(f"\nFrozen threshold: {best['threshold']:.2f}")

if __name__=="__main__":
    main()
