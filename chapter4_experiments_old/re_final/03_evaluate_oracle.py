from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import argparse, csv

from re_common import (
    ALL_LABELS, POSITIVE_LABELS, bootstrap_oracle, confusion_oracle,
    load_jsonl, make_gold_entities, predictions_as_pair_map,
    read_json, summary_from_confusion, write_csv, write_json
)

DATASETS={
    "challenge":"chapter4_experiments/re_final_data/re_final_challenge.jsonl",
    "reports":"chapter4_experiments/re_final_data/re_final_cardio_oncology_reports.jsonl",
}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=DATASETS,required=True)
    p.add_argument("--config",default="chapter4_experiments/re_final_data/re_frozen_config.json")
    p.add_argument("--bootstrap",type=int,default=1000)
    args=p.parse_args()

    from src.adapters.re.glirel_re import GLiRELAdapter

    root=PROJECT_ROOT
    cases=load_jsonl(root/DATASETS[args.dataset])
    config=read_json(root/args.config)
    threshold=float(config["threshold"])

    out=root/f"chapter4_results/re_final/{args.dataset}/oracle"
    out.mkdir(parents=True,exist_ok=True)

    adapter=GLiRELAdapter(threshold=threshold)
    pred={}
    for i,c in enumerate(cases,1):
        print(f"[{i}/{len(cases)}] {args.dataset} oracle | {c['case_id']}")
        rels=adapter.extract_relations_glirel_only(c["text"],make_gold_entities(c))
        pred[c["case_id"]]=predictions_as_pair_map(rels)

    conf=confusion_oracle(cases,pred)
    s=summary_from_confusion(conf)
    ci=bootstrap_oracle(cases,pred,args.bootstrap,42)

    overall=[{
        "dataset":args.dataset,"threshold":threshold,"cases":len(cases),"pairs":s["pairs"],
        "accuracy_including_none":s["accuracy_including_none"],
        "micro_precision":s["micro"]["precision"],"micro_recall":s["micro"]["recall"],"micro_f1":s["micro"]["f1"],
        "macro_precision":s["macro"]["precision"],"macro_recall":s["macro"]["recall"],"macro_f1":s["macro"]["f1"],
    }]
    write_csv(out/"overall.csv",overall)

    per=[]
    for label in POSITIVE_LABELS:
        per.append({"relation":label,**s["per_relation"][label]})
    write_csv(out/"per_relation.csv",per)

    with (out/"confusion_matrix.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["gold\\pred"]+ALL_LABELS)
        for g in ALL_LABELS:
            w.writerow([g]+[conf[(g,p)] for p in ALL_LABELS])

    write_json(out/"bootstrap_95ci.json",ci)

    # Pair-level errors for audit
    errors=[]
    for c in cases:
        goldmap={}
        ents={e["id"]:e for e in c["entities"]}
        for p0 in c["pairs"]:
            h,t=ents[p0["head"]],ents[p0["tail"]]
            key=(h["start"],h["end"],t["start"],t["end"])
            goldmap[key]=(p0["label"],h,t)
        pm=pred.get(c["case_id"],{})
        for key,(gl,h,t) in goldmap.items():
            pl=pm.get(key,"NONE")
            if gl!=pl:
                errors.append({
                    "case_id":c["case_id"],"report_id":c["report_id"],
                    "gold_label":gl,"pred_label":pl,
                    "head_text":h["text"],"tail_text":t["text"],"text":c["text"],
                })
    write_csv(out/"errors.csv",errors,["case_id","report_id","gold_label","pred_label","head_text","tail_text","text"])

    summary=f"""=== FINAL RE ORACLE — {args.dataset.upper()} ===

Cases: {len(cases)}
Reviewed directed pairs: {s['pairs']}
Frozen threshold: {threshold:.2f}

Positive relations — micro:
P={s['micro']['precision']:.3f}
R={s['micro']['recall']:.3f}
F1={s['micro']['f1']:.3f}

Positive relations — macro:
P={s['macro']['precision']:.3f}
R={s['macro']['recall']:.3f}
F1={s['macro']['f1']:.3f}

Accuracy including NONE={s['accuracy_including_none']:.3f}
Micro-F1 95% CI=[{ci['micro_f1_95ci'][0]:.3f}, {ci['micro_f1_95ci'][1]:.3f}]
Macro-F1 95% CI=[{ci['macro_f1_95ci'][0]:.3f}, {ci['macro_f1_95ci'][1]:.3f}]
"""
    (out/"summary.txt").write_text(summary,encoding="utf-8")
    print("\n"+summary)

if __name__=="__main__":
    main()
