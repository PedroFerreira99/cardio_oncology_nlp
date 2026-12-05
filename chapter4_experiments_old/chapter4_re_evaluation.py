from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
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

STRATEGIES = ("glirel", "rules", "combined")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def safe_div(a, b):
    return a / b if b else 0.0


def overlaps(a_start, a_end, b_start, b_end):
    return a_start < b_end and b_start < a_end


def enum_relation_name(value) -> str:
    name = getattr(value, "name", "")
    if name in RELATION_NAME_MAP:
        return RELATION_NAME_MAP[name]
    raw = getattr(value, "value", value)
    return str(raw).strip().lower()


def enum_entity_name(value) -> str:
    return str(getattr(value, "name", getattr(value, "value", value))).upper()


def make_gold_entities(case, ClinicalEntity, EntityType):
    entities = []
    for e in case["entities"]:
        etype = getattr(EntityType, e["entity_type"])
        entities.append(ClinicalEntity(
            text=e["text"],
            entity_type=etype,
            confidence=1.0,
            start=e["start"],
            end=e["end"],
            source="re-reference",
        ))
    return entities


def extract_predicted_ner(text):
    from src.adapters.ner.ensemble_ner import build_best_ensemble
    ner = build_best_ensemble()
    for method_name in ("extract", "extract_entities", "recognize"):
        method = getattr(ner, method_name, None)
        if callable(method):
            return method(text)
    raise RuntimeError(
        "Could not find a supported extraction method on the ensemble NER adapter."
    )


def relation_to_dict(rel):
    return {
        "head_text": rel.head.text,
        "head_start": rel.head.start,
        "head_end": rel.head.end,
        "head_type": enum_entity_name(rel.head.entity_type),
        "relation": enum_relation_name(rel.relation),
        "tail_text": rel.tail.text,
        "tail_start": rel.tail.start,
        "tail_end": rel.tail.end,
        "tail_type": enum_entity_name(rel.tail.entity_type),
        "confidence": float(getattr(rel, "confidence", 0.0) or 0.0),
        "source": str(getattr(rel, "source", "")),
    }


def gold_relations(case):
    out = []
    for r in case["relations"]:
        h = case["entities"][r["head"]]
        t = case["entities"][r["tail"]]
        out.append({
            "head_text": h["text"],
            "head_start": h["start"],
            "head_end": h["end"],
            "head_type": h["entity_type"],
            "relation": r["relation"],
            "tail_text": t["text"],
            "tail_start": t["start"],
            "tail_end": t["end"],
            "tail_type": t["entity_type"],
        })
    return out


def endpoints_match(pred, gold, mode):
    if pred["relation"] != gold["relation"]:
        return False

    if mode == "exact":
        return (
            pred["head_start"] == gold["head_start"]
            and pred["head_end"] == gold["head_end"]
            and pred["tail_start"] == gold["tail_start"]
            and pred["tail_end"] == gold["tail_end"]
            and pred["head_type"] == gold["head_type"]
            and pred["tail_type"] == gold["tail_type"]
        )

    return (
        pred["head_type"] == gold["head_type"]
        and pred["tail_type"] == gold["tail_type"]
        and overlaps(
            pred["head_start"], pred["head_end"],
            gold["head_start"], gold["head_end"]
        )
        and overlaps(
            pred["tail_start"], pred["tail_end"],
            gold["tail_start"], gold["tail_end"]
        )
    )


def score_one(preds, golds, match_mode):
    used = set()
    tp = 0
    matched_pairs = []

    # Greedy one-to-one matching is sufficient here because the controlled
    # reference set contains unique directed gold relations per endpoint pair.
    for pi, pred in enumerate(preds):
        found = None
        for gi, gold in enumerate(golds):
            if gi in used:
                continue
            if endpoints_match(pred, gold, match_mode):
                found = gi
                break
        if found is not None:
            used.add(found)
            tp += 1
            matched_pairs.append((pi, found))

    fp = len(preds) - tp
    fn = len(golds) - tp
    return tp, fp, fn, matched_pairs


def run_strategy(adapter, strategy, text, entities):
    if strategy == "glirel":
        return adapter.extract_relations_glirel_only(text, entities)
    if strategy == "rules":
        return adapter.extract_relations_rules_only(text, entities)
    if strategy == "combined":
        return adapter.extract_relations(text, entities)
    raise ValueError(strategy)


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def evaluate(cases, entity_condition, output_dir, include_per_type=True):
    from src.domain.entities.clinical import ClinicalEntity, EntityType
    from src.adapters.re.glirel_re import GLiRELAdapter

    adapter = GLiRELAdapter(threshold=0.4)

    all_results = []
    prediction_rows = []
    error_rows = []

    for strategy in STRATEGIES:
        per_mode = {
            "exact": {"tp": 0, "fp": 0, "fn": 0},
            "overlap": {"tp": 0, "fp": 0, "fn": 0},
        }
        per_type = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

        for idx, case in enumerate(cases, 1):
            print(
                f"[{idx}/{len(cases)}] {entity_condition} | "
                f"{strategy} | {case['id']}"
            )

            if entity_condition == "oracle":
                entities = make_gold_entities(case, ClinicalEntity, EntityType)
            else:
                entities = extract_predicted_ner(case["text"])

            rels = run_strategy(adapter, strategy, case["text"], entities)
            preds = [relation_to_dict(r) for r in rels]
            golds = gold_relations(case)

            for p in preds:
                prediction_rows.append({
                    "case_id": case["id"],
                    "entity_condition": entity_condition,
                    "strategy": strategy,
                    **p,
                })

            for mode in ("exact", "overlap"):
                tp, fp, fn, pairs = score_one(preds, golds, mode)
                per_mode[mode]["tp"] += tp
                per_mode[mode]["fp"] += fp
                per_mode[mode]["fn"] += fn

                if mode == "overlap":
                    matched_pred = {p for p, _ in pairs}
                    matched_gold = {g for _, g in pairs}

                    for pi, gi in pairs:
                        rel = golds[gi]["relation"]
                        per_type[rel]["tp"] += 1

                    for pi, pred in enumerate(preds):
                        if pi not in matched_pred:
                            per_type[pred["relation"]]["fp"] += 1
                            error_rows.append({
                                "case_id": case["id"],
                                "entity_condition": entity_condition,
                                "strategy": strategy,
                                "error": "FP",
                                "relation": pred["relation"],
                                "head": pred["head_text"],
                                "tail": pred["tail_text"],
                                "text": case["text"],
                            })

                    for gi, gold in enumerate(golds):
                        if gi not in matched_gold:
                            per_type[gold["relation"]]["fn"] += 1
                            error_rows.append({
                                "case_id": case["id"],
                                "entity_condition": entity_condition,
                                "strategy": strategy,
                                "error": "FN",
                                "relation": gold["relation"],
                                "head": gold["head_text"],
                                "tail": gold["tail_text"],
                                "text": case["text"],
                            })

        for mode, counts in per_mode.items():
            p = safe_div(counts["tp"], counts["tp"] + counts["fp"])
            r = safe_div(counts["tp"], counts["tp"] + counts["fn"])
            f1 = safe_div(2 * p * r, p + r)
            all_results.append({
                "entity_condition": entity_condition,
                "strategy": strategy,
                "matching": mode,
                **counts,
                "precision": p,
                "recall": r,
                "f1": f1,
            })

        if include_per_type:
            rows = []
            for rel in sorted(per_type):
                c = per_type[rel]
                p = safe_div(c["tp"], c["tp"] + c["fp"])
                r = safe_div(c["tp"], c["tp"] + c["fn"])
                f1 = safe_div(2*p*r, p+r)
                rows.append({
                    "entity_condition": entity_condition,
                    "strategy": strategy,
                    "relation": rel,
                    **c,
                    "precision": p,
                    "recall": r,
                    "f1": f1,
                })
            if rows:
                write_csv(
                    output_dir / f"per_relation_{entity_condition}_{strategy}.csv",
                    rows,
                    list(rows[0].keys())
                )

    if prediction_rows:
        write_csv(
            output_dir / f"predictions_{entity_condition}.csv",
            prediction_rows,
            list(prediction_rows[0].keys())
        )
    if error_rows:
        write_csv(
            output_dir / f"errors_{entity_condition}.csv",
            error_rows,
            list(error_rows[0].keys())
        )

    return all_results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument(
        "--entity-condition",
        choices=["oracle", "predicted", "both"],
        default="oracle",
    )
    args = ap.parse_args()

    root = Path(".").resolve()
    sys.path.insert(0, str(root))
    reference = (root / args.reference).resolve()
    out = (root / args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    cases = load_jsonl(reference)
    conditions = (
        ["oracle", "predicted"]
        if args.entity_condition == "both"
        else [args.entity_condition]
    )

    results = []
    for condition in conditions:
        results.extend(evaluate(cases, condition, out))

    write_csv(
        out / "re_overall.csv",
        results,
        [
            "entity_condition","strategy","matching",
            "tp","fp","fn","precision","recall","f1"
        ],
    )

    print("\n=== RELATION EXTRACTION RESULTS ===")
    for row in results:
        print(
            f"{row['entity_condition']:9s} | "
            f"{row['strategy']:8s} | "
            f"{row['matching']:7s} | "
            f"P={row['precision']:.3f} "
            f"R={row['recall']:.3f} "
            f"F1={row['f1']:.3f} "
            f"(TP={row['tp']} FP={row['fp']} FN={row['fn']})"
        )

    print(f"\nResults written to: {out}")


if __name__ == "__main__":
    main()
