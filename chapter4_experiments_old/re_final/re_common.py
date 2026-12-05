from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

POSITIVE_LABELS = [
    "causes",
    "treats",
    "indicates",
    "contraindicated for",
    "associated with",
    "reveals",
    "reduces",
    "increases risk of",
]
ALL_LABELS = POSITIVE_LABELS + ["NONE"]
ENTITY_TYPES = [
    "DIAGNOSIS",
    "MEDICATION",
    "PROCEDURE",
    "EXAM",
    "FINDING",
    "CANCER_TYPE",
    "CARDIOTOXICITY",
]

REL_ENUM_TO_LABEL = {
    "CAUSES": "causes",
    "TREATS": "treats",
    "INDICATES": "indicates",
    "CONTRAINDICATED": "contraindicated for",
    "ASSOCIATED_WITH": "associated with",
    "REVEALS": "reveals",
    "REDUCES": "reduces",
    "INCREASES": "increases risk of",
}


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def relation_label(value) -> str:
    name = getattr(value, "name", "")
    if name in REL_ENUM_TO_LABEL:
        return REL_ENUM_TO_LABEL[name]
    raw = str(getattr(value, "value", value)).strip()
    if raw in REL_ENUM_TO_LABEL:
        return REL_ENUM_TO_LABEL[raw]
    return raw.lower()


def metrics(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * p * r / (p + r)) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}


def pair_key_from_entity_dict(h: dict, t: dict) -> tuple:
    return (int(h["start"]), int(h["end"]), int(t["start"]), int(t["end"]))


def pair_key_from_relation(r) -> tuple:
    return (
        int(r.head.start),
        int(r.head.end),
        int(r.tail.start),
        int(r.tail.end),
    )


def gold_pair_map(case: dict) -> dict[tuple, str]:
    ents = {e["id"]: e for e in case["entities"]}
    out = {}
    for p in case["pairs"]:
        out[pair_key_from_entity_dict(ents[p["head"]], ents[p["tail"]])] = p["label"]
    return out


def make_gold_entities(case: dict):
    from src.domain.entities.clinical import ClinicalEntity, EntityType

    entities = []
    for e in case["entities"]:
        entities.append(
            ClinicalEntity(
                text=e["text"],
                entity_type=EntityType[e["type"]],
                confidence=1.0,
                start=int(e["start"]),
                end=int(e["end"]),
                source="reference",
            )
        )
    return entities


def dedupe_highest_per_directed_pair(relations: list) -> list:
    """
    The evaluation task assigns at most one semantic relation to a directed
    entity pair. Keep the highest-confidence GLiREL prediction per pair.
    """
    best = {}
    for r in relations:
        key = pair_key_from_relation(r)
        if key not in best or float(r.confidence) > float(best[key].confidence):
            best[key] = r
    return list(best.values())


def predictions_as_pair_map(relations: list) -> dict[tuple, str]:
    out = {}
    for r in dedupe_highest_per_directed_pair(relations):
        label = relation_label(r.relation)
        if label in POSITIVE_LABELS:
            out[pair_key_from_relation(r)] = label
    return out


def confusion_oracle(cases: list[dict], pred_by_case: dict[str, dict[tuple, str]]) -> Counter:
    conf = Counter()
    for case in cases:
        gold = gold_pair_map(case)
        pred = pred_by_case.get(case["case_id"], {})
        for key, gold_label in gold.items():
            conf[(gold_label, pred.get(key, "NONE"))] += 1

        # This should normally be impossible because the gold files enumerate
        # every directed pair between the supplied reference entities.
        for key, pred_label in pred.items():
            if key not in gold:
                conf[("NONE", pred_label)] += 1
    return conf


def summary_from_confusion(conf: Counter) -> dict:
    per = {}
    mtp = mfp = mfn = 0

    for label in POSITIVE_LABELS:
        tp = conf[(label, label)]
        fp = sum(n for (g, p), n in conf.items() if p == label and g != label)
        fn = sum(n for (g, p), n in conf.items() if g == label and p != label)
        m = metrics(tp, fp, fn)
        m["support"] = sum(n for (g, _), n in conf.items() if g == label)
        m["predicted"] = sum(n for (_, p), n in conf.items() if p == label)
        per[label] = m
        mtp += tp
        mfp += fp
        mfn += fn

    micro = metrics(mtp, mfp, mfn)
    supported = [m for m in per.values() if m["support"] > 0]
    macro = {
        "precision": sum(m["precision"] for m in supported) / len(supported) if supported else 0.0,
        "recall": sum(m["recall"] for m in supported) / len(supported) if supported else 0.0,
        "f1": sum(m["f1"] for m in supported) / len(supported) if supported else 0.0,
        "supported_classes": len(supported),
    }

    total = sum(conf.values())
    correct = sum(conf[(l, l)] for l in ALL_LABELS)
    return {
        "micro": micro,
        "macro": macro,
        "per_relation": per,
        "accuracy_including_none": correct / total if total else 0.0,
        "pairs": total,
    }


def bootstrap_oracle(cases, pred_by_case, n_boot=1000, seed=42):
    rng = random.Random(seed)
    micro, macro = [], []
    for _ in range(n_boot):
        sample = [rng.choice(cases) for _ in range(len(cases))]
        conf = Counter()
        for c in sample:
            conf.update(confusion_oracle([c], pred_by_case))
        s = summary_from_confusion(conf)
        micro.append(s["micro"]["f1"])
        macro.append(s["macro"]["f1"])

    def percentile_ci(values):
        v = sorted(values)
        return [v[int(0.025*(len(v)-1))], v[int(0.975*(len(v)-1))]]

    return {
        "micro_f1_95ci": percentile_ci(micro),
        "macro_f1_95ci": percentile_ci(macro),
        "n_bootstrap": n_boot,
        "seed": seed,
    }


def overlap_len(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0))


def pred_entity_type_name(entity) -> str:
    return getattr(getattr(entity, "entity_type", None), "name", "")


def entity_match(gold: dict, pred, criterion: str) -> bool:
    if pred.start is None or pred.end is None:
        return False
    if pred_entity_type_name(pred) != gold["type"]:
        return False
    if criterion == "exact":
        return int(pred.start) == int(gold["start"]) and int(pred.end) == int(gold["end"])
    return overlap_len(
        int(gold["start"]), int(gold["end"]), int(pred.start), int(pred.end)
    ) > 0


def positive_gold_relations(case: dict) -> list[dict]:
    ents = {e["id"]: e for e in case["entities"]}
    out = []
    for p in case["pairs"]:
        if p["label"] == "NONE":
            continue
        out.append({
            "case_id": case["case_id"],
            "report_id": case["report_id"],
            "text": case["text"],
            "label": p["label"],
            "head": ents[p["head"]],
            "tail": ents[p["tail"]],
        })
    return out


def relation_instance_match(gold: dict, pred, criterion: str) -> bool:
    return (
        relation_label(pred.relation) == gold["label"]
        and entity_match(gold["head"], pred.head, criterion)
        and entity_match(gold["tail"], pred.tail, criterion)
    )


def score_pipeline(cases: list[dict], pred_by_case: dict[str, list], criterion: str):
    per_counts = defaultdict(lambda: {"tp":0,"fp":0,"fn":0,"support":0,"predicted":0})
    errors = []
    total_tp = total_fp = total_fn = 0

    for case in cases:
        gold = positive_gold_relations(case)
        pred = [
            r for r in dedupe_highest_per_directed_pair(pred_by_case.get(case["case_id"], []))
            if relation_label(r.relation) in POSITIVE_LABELS
        ]

        for g in gold:
            per_counts[g["label"]]["support"] += 1
        for r in pred:
            per_counts[relation_label(r.relation)]["predicted"] += 1

        candidates = []
        for gi, g in enumerate(gold):
            for pi, r in enumerate(pred):
                if relation_instance_match(g, r, criterion):
                    strength = (
                        10**9 if criterion == "exact"
                        else overlap_len(g["head"]["start"],g["head"]["end"],r.head.start,r.head.end)
                           + overlap_len(g["tail"]["start"],g["tail"]["end"],r.tail.start,r.tail.end)
                    )
                    candidates.append((strength, float(r.confidence), gi, pi))
        candidates.sort(reverse=True)

        ug, up = set(), set()
        for _, _, gi, pi in candidates:
            if gi in ug or pi in up:
                continue
            ug.add(gi); up.add(pi)
            per_counts[gold[gi]["label"]]["tp"] += 1

        for gi, g in enumerate(gold):
            if gi not in ug:
                per_counts[g["label"]]["fn"] += 1
                errors.append({
                    "case_id":case["case_id"],"report_id":case["report_id"],
                    "criterion":criterion,"error_type":"FN",
                    "gold_label":g["label"],"pred_label":"",
                    "head_text":g["head"]["text"],"tail_text":g["tail"]["text"],
                    "text":case["text"],
                })

        for pi, r in enumerate(pred):
            if pi not in up:
                label = relation_label(r.relation)
                per_counts[label]["fp"] += 1
                errors.append({
                    "case_id":case["case_id"],"report_id":case["report_id"],
                    "criterion":criterion,"error_type":"FP",
                    "gold_label":"","pred_label":label,
                    "head_text":r.head.text,"tail_text":r.tail.text,
                    "text":case["text"],
                })

        total_tp += len(ug)
        total_fp += len(pred)-len(up)
        total_fn += len(gold)-len(ug)

    micro = metrics(total_tp,total_fp,total_fn)
    per_rows=[]
    supported=[]
    for label in POSITIVE_LABELS:
        c=per_counts[label]
        m=metrics(c["tp"],c["fp"],c["fn"])
        row={"relation":label,"support":c["support"],"predicted":c["predicted"],**m}
        per_rows.append(row)
        if c["support"]>0:
            supported.append(row)

    macro = {
        "precision": sum(r["precision"] for r in supported)/len(supported) if supported else 0.0,
        "recall": sum(r["recall"] for r in supported)/len(supported) if supported else 0.0,
        "f1": sum(r["f1"] for r in supported)/len(supported) if supported else 0.0,
    }
    return {**micro,"macro_precision":macro["precision"],"macro_recall":macro["recall"],"macro_f1":macro["f1"]}, per_rows, errors


def bootstrap_pipeline(cases,pred_by_case,criterion,n_boot=1000,seed=42):
    rng=random.Random(seed)
    mf=[]; maf=[]
    for _ in range(n_boot):
        sample=[rng.choice(cases) for _ in range(len(cases))]
        overall,_,_=score_pipeline(sample,pred_by_case,criterion)
        mf.append(overall["f1"]); maf.append(overall["macro_f1"])
    def ci(v):
        v=sorted(v)
        return [v[int(.025*(len(v)-1))],v[int(.975*(len(v)-1))]]
    return {
        "criterion":criterion,
        "micro_f1_95ci":ci(mf),
        "macro_f1_95ci":ci(maf),
        "n_bootstrap":n_boot,
        "seed":seed,
    }


def combine_final_ner_ensemble(entities: list, threshold: float = 0.40):
    """
    Mirrors the final NER evaluation: adapted GLiNER + general biomedical
    transformer, threshold 0.40, same-type overlap conflict resolved by higher
    confidence. Repeated mentions at distinct offsets are preserved.
    """
    all_entities=[e for e in entities if float(e.confidence)>=threshold]
    with_offsets=[e for e in all_entities if e.start is not None and e.end is not None]
    without_offsets=[e for e in all_entities if e.start is None or e.end is None]
    with_offsets.sort(key=lambda e:(e.start,-float(e.confidence)))

    resolved=[]
    for ent in with_offsets:
        overlaps=[
            e for e in resolved
            if e.start is not None and e.end is not None
            and ent.start < e.end and ent.end > e.start
            and e.entity_type == ent.entity_type
        ]
        if not overlaps:
            resolved.append(ent); continue
        if float(ent.confidence) > max(float(e.confidence) for e in overlaps):
            for ov in overlaps:
                resolved.remove(ov)
            resolved.append(ent)

    seen_text_type={(e.text.lower().strip(),e.entity_type) for e in resolved}
    for ent in without_offsets:
        k=(ent.text.lower().strip(),ent.entity_type)
        if k not in seen_text_type:
            resolved.append(ent); seen_text_type.add(k)

    unique=[]; seen=set()
    for ent in resolved:
        k=(ent.start,ent.end,ent.entity_type) if ent.start is not None else (None,None,ent.text.lower().strip(),ent.entity_type)
        if k in seen: continue
        seen.add(k); unique.append(ent)
    return unique


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("",encoding="utf-8")
        return
    fields=fields or list(rows[0].keys())
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
