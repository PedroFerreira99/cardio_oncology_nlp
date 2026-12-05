from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
from collections import defaultdict

def div(a,b): return a/b if b else 0.0

def read_csv(p):
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def write_csv(p, rows, fields):
    with p.open("w", encoding="utf-8", newline="") as f:
        w=csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--reference", default="chapter4_experiments/semantic_normalisation_heldout_reference.csv")
    ap.add_argument("--output-dir", default="chapter4_results/normalisation_heldout")
    ap.add_argument("--project-root", default=".")
    a=ap.parse_args()

    root=Path(a.project_root).resolve()
    sys.path.insert(0,str(root))
    ref=(root/a.reference).resolve() if not Path(a.reference).is_absolute() else Path(a.reference)
    out=(root/a.output_dir).resolve() if not Path(a.output_dir).is_absolute() else Path(a.output_dir)
    out.mkdir(parents=True,exist_ok=True)

    from src.adapters.normalizers.clinical_normalizer import ClinicalNormalizer
    from src.domain.entities.clinical import ClinicalEntity, EntityType

    nrm=ClinicalNormalizer()
    rows=read_csv(ref)
    details=[]

    groups=defaultdict(lambda: {"n":0,"mapped":0,"correct":0})
    positives=0; mapped_pos=0; correct_pos=0
    negatives=0; correct_neg=0; false_map=0

    for r in rows:
        cat=r["category"].lower()
        if "medication" in cat: et=EntityType.MEDICATION
        elif "cancer" in cat: et=EntityType.CANCER_TYPE
        elif "examination" in cat or "biomarker" in cat: et=EntityType.EXAM
        elif "diagnosis" in cat or "cardiotoxicity" in cat: et=EntityType.DIAGNOSIS
        else: et=EntityType.FINDING

        e=ClinicalEntity(
            text=r["input_text"], entity_type=et, normalized_term=r["input_text"],
            confidence=1.0, start=0, end=len(r["input_text"]),
            source="normalisation-heldout"
        )
        res=nrm.normalize_entity(e)
        mapped=bool(res.umls_cui)
        observed_norm=res.normalized_term or ""
        observed_code=""
        if "[" in observed_norm and observed_norm.endswith("]"):
            observed_code=observed_norm.rsplit("[",1)[1][:-1]
            observed_base=observed_norm.rsplit("[",1)[0].strip()
        else:
            observed_base=observed_norm

        is_negative=r["test_group"]=="negative"
        if is_negative:
            negatives+=1
            correct=not mapped
            correct_neg+=int(correct)
            false_map+=int(mapped)
        else:
            positives+=1
            mapped_pos+=int(mapped)
            correct = (
                mapped
                and (res.umls_cui or "")==r["expected_umls_cui"]
                and (res.snomed_id or "")==r["expected_snomed_id"]
                and observed_base==r["expected_normalized_term"]
                and observed_code==r["expected_code"]
            )
            correct_pos+=int(correct)

        g=groups[r["test_group"]]
        g["n"]+=1; g["mapped"]+=int(mapped); g["correct"]+=int(correct)

        details.append({
            **r,
            "mapped": int(mapped),
            "observed_normalized_term": observed_base,
            "observed_umls_cui": res.umls_cui or "",
            "observed_snomed_id": res.snomed_id or "",
            "observed_code": observed_code,
            "correct": int(correct),
        })

    summary={
        "total_cases": len(rows),
        "positive_cases": positives,
        "negative_cases": negatives,
        "positive_coverage": div(mapped_pos, positives),
        "mapping_accuracy_among_mapped": div(correct_pos, mapped_pos),
        "end_to_end_positive_accuracy": div(correct_pos, positives),
        "correct_rejection_rate": div(correct_neg, negatives),
        "false_mapping_rate": div(false_map, negatives),
        "groups": {}
    }
    for name, g in groups.items():
        if name=="negative":
            summary["groups"][name]={
                **g,
                "correct_rejection_rate": div(g["correct"],g["n"])
            }
        else:
            summary["groups"][name]={
                **g,
                "coverage": div(g["mapped"],g["n"]),
                "end_to_end_accuracy": div(g["correct"],g["n"])
            }

    write_csv(out/"normalisation_heldout_detailed.csv", details, list(details[0].keys()))
    errs=[r for r in details if not int(r["correct"])]
    write_csv(out/"normalisation_heldout_errors.csv", errs, list(details[0].keys()))
    (out/"normalisation_heldout_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")

    lines=[
        "FINAL HELD-OUT SEMANTIC NORMALISATION EVALUATION",
        "",
        f"Total cases: {len(rows)}",
        f"Positive semantic cases: {positives}",
        f"Negative/unmapped cases: {negatives}",
        "",
        f"Positive coverage: {summary['positive_coverage']:.3f}",
        f"Mapping accuracy among mapped positives: {summary['mapping_accuracy_among_mapped']:.3f}",
        f"End-to-end positive accuracy: {summary['end_to_end_positive_accuracy']:.3f}",
        "",
        f"Correct rejection rate: {summary['correct_rejection_rate']:.3f}",
        f"False mapping rate: {summary['false_mapping_rate']:.3f}",
        ""
    ]
    for name in ("supported_variant","unseen_alias","negative"):
        g=summary["groups"][name]
        lines.append(name.upper())
        lines.append(f"N={g['n']}")
        if name=="negative":
            lines.append(f"Correct rejection={g['correct_rejection_rate']:.3f}")
        else:
            lines.append(f"Coverage={g['coverage']:.3f}")
            lines.append(f"End-to-end accuracy={g['end_to_end_accuracy']:.3f}")
        lines.append("")
    txt="\n".join(lines)
    (out/"normalisation_heldout_summary.txt").write_text(txt,encoding="utf-8")
    print(txt)
    print(f"Results written to: {out}")

if __name__=="__main__":
    main()
