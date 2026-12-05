from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import argparse

from re_common import (
    bootstrap_pipeline, combine_final_ner_ensemble, load_jsonl, read_json,
    score_pipeline, write_csv
)

DATASETS={
    "challenge":"chapter4_experiments/re_final_data/re_final_challenge.jsonl",
    "reports":"chapter4_experiments/re_final_data/re_final_cardio_oncology_reports.jsonl",
}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=DATASETS,required=True)
    p.add_argument("--config",default="chapter4_experiments/re_final_data/re_frozen_config.json")
    p.add_argument("--model-path",default="models/gliner-cardio-oncology-final/final")
    p.add_argument("--bootstrap",type=int,default=1000)
    args=p.parse_args()

    from src.adapters.ner.biomedical_ner import BiomedicalNERAdapter
    from src.adapters.ner.finetuned_gliner import FinetunedGLiNERAdapter
    from src.adapters.re.glirel_re import GLiRELAdapter

    root=PROJECT_ROOT
    cases=load_jsonl(root/DATASETS[args.dataset])
    config=read_json(root/args.config)
    out=root/f"chapter4_results/re_final/{args.dataset}/pipeline"
    out.mkdir(parents=True,exist_ok=True)

    model_path=(root/args.model_path).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Adapted NER model not found: {model_path}")

    general=BiomedicalNERAdapter(threshold=0.70)
    adapted=FinetunedGLiNERAdapter(model_path=str(model_path),threshold=0.40)
    re_model=GLiRELAdapter(threshold=float(config["threshold"]))

    pred={}
    counts=[]
    for i,c in enumerate(cases,1):
        print(f"[{i}/{len(cases)}] {args.dataset} pipeline | {c['case_id']}")
        text=c["text"]
        general_e=general.extract(text)
        adapted_e=adapted.extract(text)
        entities=combine_final_ner_ensemble(adapted_e+general_e,0.40)
        rels=re_model.extract_relations_glirel_only(text,entities)
        pred[c["case_id"]]=rels
        counts.append({
            "case_id":c["case_id"],
            "gold_entities":len(c["entities"]),
            "predicted_entities":len(entities),
            "predicted_relations":len(rels),
        })

    overall_rows=[]; per_rows=[]; errors=[]; ci_rows=[]
    for criterion in ("exact","overlap"):
        overall,per,errs=score_pipeline(cases,pred,criterion)
        overall_rows.append({"criterion":criterion,**overall})
        per_rows.extend({"criterion":criterion,**r} for r in per)
        errors.extend(errs)
        ci=bootstrap_pipeline(cases,pred,criterion,args.bootstrap,42)
        ci_rows.append({
            "criterion":criterion,
            "micro_f1_low":ci["micro_f1_95ci"][0],
            "micro_f1_high":ci["micro_f1_95ci"][1],
            "macro_f1_low":ci["macro_f1_95ci"][0],
            "macro_f1_high":ci["macro_f1_95ci"][1],
            "n_bootstrap":args.bootstrap,
        })

    write_csv(out/"overall.csv",overall_rows)
    write_csv(out/"per_relation.csv",per_rows)
    write_csv(out/"errors.csv",errors,["case_id","report_id","criterion","error_type","gold_label","pred_label","head_text","tail_text","text"])
    write_csv(out/"case_counts.csv",counts)
    write_csv(out/"bootstrap_95ci.csv",ci_rows)

    by={r["criterion"]:r for r in overall_rows}
    e,o=by["exact"],by["overlap"]
    summary=f"""=== FINAL RE PIPELINE — {args.dataset.upper()} ===

Cases: {len(cases)}
Frozen RE threshold: {float(config['threshold']):.2f}

Exact endpoint + type matching:
P={e['precision']:.3f}
R={e['recall']:.3f}
F1={e['f1']:.3f}
Macro-F1={e['macro_f1']:.3f}

Overlap endpoint + type matching:
P={o['precision']:.3f}
R={o['recall']:.3f}
F1={o['f1']:.3f}
Macro-F1={o['macro_f1']:.3f}
"""
    (out/"summary.txt").write_text(summary,encoding="utf-8")
    print("\n"+summary)

if __name__=="__main__":
    main()
