from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def parse_ann(path: Path):
    entities = {}
    relations = []
    events = []

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue

        if line.startswith("T"):
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            ann_id = parts[0]
            meta = parts[1]
            text = parts[2]
            meta_parts = meta.split()
            if len(meta_parts) < 3:
                continue
            label = meta_parts[0]

            # Discontinuous spans can contain ';'. Keep the outer extent for inventory.
            span_str = " ".join(meta_parts[1:])
            first = span_str.split(";")[0].split()
            last = span_str.split(";")[-1].split()
            try:
                start = int(first[0])
                end = int(last[-1])
            except Exception:
                start = end = None

            entities[ann_id] = {
                "id": ann_id,
                "label": label,
                "text": text,
                "start": start,
                "end": end,
            }

        elif line.startswith("R"):
            # BRAT binary relation:
            # R1<TAB>RelationType Arg1:T1 Arg2:T2
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            toks = parts[1].split()
            if len(toks) < 3:
                continue
            rel_type = toks[0]
            args = {}
            for tok in toks[1:]:
                if ":" in tok:
                    k, v = tok.split(":", 1)
                    args[k] = v
            relations.append({
                "id": parts[0],
                "type": rel_type,
                "arg1": args.get("Arg1"),
                "arg2": args.get("Arg2"),
                "raw": line,
            })

        elif line.startswith("E"):
            # BRAT event:
            # E1<TAB>TriggerType:T1 Role:T2 Role:T3 ...
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            toks = parts[1].split()
            if not toks:
                continue
            trigger_role, trigger_id = toks[0].split(":", 1)
            args = []
            for tok in toks[1:]:
                if ":" in tok:
                    role, target = tok.split(":", 1)
                    args.append((role, target))
            events.append({
                "id": parts[0],
                "trigger_type": trigger_role,
                "trigger_id": trigger_id,
                "args": args,
                "raw": line,
            })

    return entities, relations, events


def entity_desc(entity_id, entities):
    e = entities.get(entity_id)
    if not e:
        return {
            "id": entity_id or "",
            "label": "",
            "text": "",
            "start": "",
            "end": "",
        }
    return e


def main():
    ap = argparse.ArgumentParser(
        description="Inventory MACCROBAT relation/event annotations on the frozen NER test split."
    )
    ap.add_argument("--data", default="data/maccrobat")
    ap.add_argument(
        "--split",
        default="chapter4_experiments/ner_final_data/split_docs_final.json",
    )
    ap.add_argument(
        "--output-dir",
        default="chapter4_results/re_maccrobat_inventory",
    )
    args = ap.parse_args()

    root = Path(".").resolve()
    data_dir = (root / args.data).resolve()
    split_path = (root / args.split).resolve()
    out_dir = (root / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    split = json.loads(split_path.read_text(encoding="utf-8"))
    test_ids = split["test_doc_ids"]

    ann_files = sorted(data_dir.glob("*.ann")) or sorted(data_dir.rglob("*.ann"))
    ann_by_id = {p.stem: p for p in ann_files}

    missing = [doc_id for doc_id in test_ids if doc_id not in ann_by_id]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} test annotation files. First missing IDs: {missing[:10]}"
        )

    relation_counts = Counter()
    relation_pair_counts = Counter()
    event_trigger_counts = Counter()
    event_role_counts = Counter()
    relation_rows = []
    event_rows = []

    docs_with_relations = 0
    docs_with_events = 0

    for doc_id in test_ids:
        ann = ann_by_id[doc_id]
        entities, relations, events = parse_ann(ann)

        if relations:
            docs_with_relations += 1
        if events:
            docs_with_events += 1

        for rel in relations:
            h = entity_desc(rel["arg1"], entities)
            t = entity_desc(rel["arg2"], entities)
            relation_counts[rel["type"]] += 1
            relation_pair_counts[(rel["type"], h["label"], t["label"])] += 1

            relation_rows.append({
                "doc_id": doc_id,
                "relation_id": rel["id"],
                "relation_type": rel["type"],
                "arg1_id": h["id"],
                "arg1_label": h["label"],
                "arg1_text": h["text"],
                "arg1_start": h["start"],
                "arg1_end": h["end"],
                "arg2_id": t["id"],
                "arg2_label": t["label"],
                "arg2_text": t["text"],
                "arg2_start": t["start"],
                "arg2_end": t["end"],
                "raw": rel["raw"],
            })

        for event in events:
            event_trigger_counts[event["trigger_type"]] += 1
            trigger = entity_desc(event["trigger_id"], entities)

            if not event["args"]:
                event_rows.append({
                    "doc_id": doc_id,
                    "event_id": event["id"],
                    "trigger_type": event["trigger_type"],
                    "trigger_text": trigger["text"],
                    "role": "",
                    "target_id": "",
                    "target_label": "",
                    "target_text": "",
                    "raw": event["raw"],
                })

            for role, target_id in event["args"]:
                target = entity_desc(target_id, entities)
                event_role_counts[(event["trigger_type"], role)] += 1
                event_rows.append({
                    "doc_id": doc_id,
                    "event_id": event["id"],
                    "trigger_type": event["trigger_type"],
                    "trigger_text": trigger["text"],
                    "role": role,
                    "target_id": target["id"],
                    "target_label": target["label"],
                    "target_text": target["text"],
                    "raw": event["raw"],
                })

    with (out_dir / "maccrobat_test_relations.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        fields = [
            "doc_id","relation_id","relation_type",
            "arg1_id","arg1_label","arg1_text","arg1_start","arg1_end",
            "arg2_id","arg2_label","arg2_text","arg2_start","arg2_end","raw",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(relation_rows)

    with (out_dir / "maccrobat_test_events.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        fields = [
            "doc_id","event_id","trigger_type","trigger_text",
            "role","target_id","target_label","target_text","raw",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(event_rows)

    with (out_dir / "maccrobat_relation_entity_pairs.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        fields = ["relation_type","arg1_label","arg2_label","count"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for (rtype, a1, a2), count in sorted(
            relation_pair_counts.items(),
            key=lambda x: (-x[1], x[0]),
        ):
            w.writerow({
                "relation_type": rtype,
                "arg1_label": a1,
                "arg2_label": a2,
                "count": count,
            })

    lines = [
        "MACCROBAT RELATION INVENTORY — FROZEN TEST SPLIT",
        "",
        f"Test documents: {len(test_ids)}",
        f"Documents with R-relations: {docs_with_relations}",
        f"Documents with events: {docs_with_events}",
        f"Binary R-relations: {len(relation_rows)}",
        f"Event argument rows: {len(event_rows)}",
        "",
        "BINARY RELATION TYPES (R-lines)",
    ]

    if relation_counts:
        for rel_type, count in relation_counts.most_common():
            lines.append(f"{rel_type}: {count}")
    else:
        lines.append("(none)")

    lines += ["", "EVENT TRIGGER TYPES (E-lines)"]
    if event_trigger_counts:
        for trig, count in event_trigger_counts.most_common():
            lines.append(f"{trig}: {count}")
    else:
        lines.append("(none)")

    lines += ["", "EVENT ARGUMENT ROLES"]
    if event_role_counts:
        for (trig, role), count in event_role_counts.most_common():
            lines.append(f"{trig} -> {role}: {count}")
    else:
        lines.append("(none)")

    summary = "\n".join(lines) + "\n"
    (out_dir / "maccrobat_re_inventory.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Detailed files written to: {out_dir}")


if __name__ == "__main__":
    main()
