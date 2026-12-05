"""
evaluate_deid.py — v3 (label mapping actualizado + merge + dedupe)
"""

import argparse
import json
import re
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.adapters.anonymizers.roberta_anonymizer import (
    _roberta_detect, _regex_detect,
)


# ── Mapping actualizado com base nos labels reais do obi/deid_roberta_i2b2 ──
# O modelo produz: PATIENT, STAFF, HOSP, LOC, DATE, AGE, ID, PHONE
# A regex produz: NAME (para "Dr." e "Patient:"), CONTACT (para telefones)
# PROFESSION não é anotado pelo i2b2 — limitação estrutural do modelo
GOLD_TO_SYSTEM = {
    "PATIENT":    {"PATIENT", "NAME"},
    "DOCTOR":     {"STAFF", "NAME"},
    "HOSPITAL":   {"HOSP"},
    "LOCATION":   {"LOC"},
    "PROFESSION": set(),          # Não suportado pelo modelo — reportado
    "DATE":       {"DATE"},
    "AGE":        {"AGE"},
    "ID":         {"ID"},
    "PHONE":      {"PHONE", "CONTACT"},
}


def load_gold(txt_path: Path) -> list[dict]:
    ann_path = txt_path.with_suffix(".ann")
    annotations = []
    for line in ann_path.read_text(encoding="utf-8").splitlines():
        m = re.match(r'T\d+\t(\S+)\s+(\d+)\s+(\d+)\t(.+)', line)
        if not m:
            continue
        annotations.append({
            "category": m.group(1),
            "start":    int(m.group(2)),
            "end":      int(m.group(3)),
            "text":     m.group(4),
        })
    return annotations


def merge_adjacent(preds, max_gap=3):
    """Merge same-label predictions with small gap between them."""
    if not preds:
        return preds
    sorted_preds = sorted(preds, key=lambda p: (p["start"], p["end"]))
    merged = [dict(sorted_preds[0])]
    for p in sorted_preds[1:]:
        last = merged[-1]
        if p["label"] == last["label"] and p["start"] - last["end"] <= max_gap:
            last["end"] = max(last["end"], p["end"])
        else:
            merged.append(dict(p))
    return merged


def dedupe_overlaps(preds):
    """Keep longest when multiple predictions cover same PHI."""
    if not preds:
        return preds

    def eff_cats(label):
        return {gold for gold, sys_labels in GOLD_TO_SYSTEM.items() if label in sys_labels}

    sorted_preds = sorted(preds, key=lambda p: -(p["end"] - p["start"]))
    kept = []
    for p in sorted_preds:
        p_cats = eff_cats(p["label"])
        overlaps_existing = False
        for k in kept:
            if not (p["start"] < k["end"] and p["end"] > k["start"]):
                continue
            k_cats = eff_cats(k["label"])
            if p_cats & k_cats:
                overlaps_existing = True
                break
        if not overlaps_existing:
            kept.append(p)
    return kept


def run_detectors(text: str) -> list[dict]:
    preds = []
    try:
        for e in _roberta_detect(text):
            preds.append({
                "label":  (e.get("type") or "").upper(),
                "start":  e["start"],
                "end":    e["end"],
                "text":   e.get("original", text[e["start"]:e["end"]]),
                "source": "roberta",
            })
    except Exception as ex:
        print(f"  RoBERTa detection failed: {ex}", file=sys.stderr)

    try:
        for e in _regex_detect(text):
            preds.append({
                "label":  (e.get("type") or "").upper(),
                "start":  e["start"],
                "end":    e["end"],
                "text":   e.get("original", text[e["start"]:e["end"]]),
                "source": "regex",
            })
    except Exception as ex:
        print(f"  Regex detection failed: {ex}", file=sys.stderr)

    preds = merge_adjacent(preds, max_gap=3)
    preds = dedupe_overlaps(preds)
    return preds


def category_matches(pred_label: str, gold_category: str) -> bool:
    if not pred_label:
        return False
    return pred_label in GOLD_TO_SYSTEM.get(gold_category, set())


def span_overlap(a0, a1, b0, b1):
    return a0 < b1 and a1 > b0


def match(gold, preds):
    remaining = list(preds)
    matched, unmatched_gold, cat_mismatches = [], [], []

    for g in gold:
        best_idx, best_score = None, -1
        for i, p in enumerate(remaining):
            if not category_matches(p["label"], g["category"]):
                continue
            if not span_overlap(g["start"], g["end"], p["start"], p["end"]):
                continue
            overlap = min(g["end"], p["end"]) - max(g["start"], p["start"])
            if overlap > best_score:
                best_score = overlap
                best_idx = i
        if best_idx is not None:
            matched.append((g, remaining.pop(best_idx)))
            continue

        wrong_label = None
        for p in remaining:
            if span_overlap(g["start"], g["end"], p["start"], p["end"]):
                wrong_label = p
                break
        if wrong_label:
            cat_mismatches.append((g, wrong_label))
        unmatched_gold.append(g)

    return matched, unmatched_gold, remaining, cat_mismatches


def context(text, start, end, window=60):
    lo, hi = max(0, start - window), min(len(text), end + window)
    left  = text[lo:start].replace("\n", " ")
    hit   = text[start:end].replace("\n", " ")
    right = text[end:hi].replace("\n", " ")
    return f"…{left}[[{hit}]]{right}…"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   default="deid_eval/reports")
    parser.add_argument("--output", default="deid_eval/results")
    args = parser.parse_args()

    data_dir = Path(args.data)
    out_dir  = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    txt_files = sorted(data_dir.glob("*.txt"))
    if not txt_files:
        print(f"No .txt files in {data_dir}", file=sys.stderr)
        return 1

    print(f"Running on {len(txt_files)} reports.\n")

    tp, fp, fn = Counter(), Counter(), Counter()
    all_fn, all_fp, all_mismatches = [], [], []

    for i, txt_path in enumerate(txt_files, 1):
        text  = txt_path.read_text(encoding="utf-8")
        gold  = load_gold(txt_path)
        preds = run_detectors(text)

        matched, missed, extras, mismatches = match(gold, preds)

        for g, _p in matched:
            tp[g["category"]] += 1
        for g in missed:
            fn[g["category"]] += 1
            all_fn.append({
                "report":   txt_path.stem,
                "category": g["category"],
                "text":     g["text"],
                "context":  context(text, g["start"], g["end"]),
            })
        for p in extras:
            fp[p["label"] or "UNKNOWN"] += 1
            all_fp.append({
                "report": txt_path.stem, "label": p["label"] or "UNKNOWN",
                "text": p["text"], "source": p["source"],
            })
        for g, p in mismatches:
            all_mismatches.append({
                "report": txt_path.stem,
                "gold_category": g["category"],
                "predicted_label": p["label"] or "UNKNOWN",
                "text": g["text"],
            })

        if i % 5 == 0:
            print(f"  {i}/{len(txt_files)} processed")

    all_cats = sorted(GOLD_TO_SYSTEM.keys())
    per_cat = {}
    total_tp = total_fn = 0
    for cat in all_cats:
        _tp, _fn = tp[cat], fn[cat]
        rec = _tp / (_tp + _fn) if (_tp + _fn) > 0 else 0.0
        per_cat[cat] = {"recall": round(rec, 4), "tp": _tp, "fn": _fn}
        total_tp += _tp
        total_fn += _fn

    total_fp = sum(fp.values())
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f = 2*micro_p*micro_r/(micro_p+micro_r) if (micro_p+micro_r) > 0 else 0.0

    print("\n" + "═"*72)
    print("  DE-IDENTIFICATION EVALUATION")
    print("═"*72)
    print(f"  Reports: {len(txt_files)}  |  Gold PHI: {total_tp + total_fn}  |  Predicted: {total_tp + total_fp}\n")
    print(f"  {'Gold category':13} {'Recall':>8}  {'TP':>5}  {'FN':>5}   (system label)")
    for cat in all_cats:
        m = per_cat[cat]
        mapping = ", ".join(sorted(GOLD_TO_SYSTEM[cat])) or "— unsupported"
        print(f"  {cat:13} {m['recall']:8.4f}  {m['tp']:5}  {m['fn']:5}   ({mapping})")
    print(f"  {'─'*72}")
    print(f"  MICRO   P={micro_p:.4f}  R={micro_r:.4f}  F1={micro_f:.4f}  TP={total_tp}  FP={total_fp}  FN={total_fn}\n")
    print(f"  FN (missed): {len(all_fn)}   |   Cat mismatches: {len(all_mismatches)}   |   FP: {len(all_fp)}\n")
    print("  Predicted labels breakdown (unmatched → FP):")
    for label, count in fp.most_common():
        print(f"    {label:12} {count}")

    (out_dir / "results_summary.json").write_text(json.dumps({
        "n_reports":  len(txt_files),
        "gold_total": total_tp + total_fn,
        "micro":      {"precision": round(micro_p, 4), "recall": round(micro_r, 4),
                       "f1": round(micro_f, 4), "tp": total_tp, "fp": total_fp, "fn": total_fn},
        "per_category": per_cat,
        "gold_to_system_label_mapping": {k: sorted(v) for k, v in GOLD_TO_SYSTEM.items()},
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    with (out_dir / "false_negatives.tsv").open("w", encoding="utf-8") as f:
        f.write("report\tcategory\ttext\tcontext\n")
        for x in all_fn:
            f.write(f"{x['report']}\t{x['category']}\t{x['text']}\t{x['context']}\n")

    with (out_dir / "category_mismatches.tsv").open("w", encoding="utf-8") as f:
        f.write("report\tgold_category\tpredicted_label\ttext\n")
        for x in all_mismatches:
            f.write(f"{x['report']}\t{x['gold_category']}\t{x['predicted_label']}\t{x['text']}\n")

    with (out_dir / "false_positives.tsv").open("w", encoding="utf-8") as f:
        f.write("report\tpredicted_label\ttext\tsource\n")
        for x in all_fp:
            f.write(f"{x['report']}\t{x['label']}\t{x['text']}\t{x['source']}\n")

    with (out_dir / "per_category.csv").open("w", encoding="utf-8") as f:
        f.write("category,recall,tp,fn\n")
        for cat in all_cats:
            m = per_cat[cat]
            f.write(f"{cat},{m['recall']},{m['tp']},{m['fn']}\n")

    print(f"\nOutput written to {out_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())