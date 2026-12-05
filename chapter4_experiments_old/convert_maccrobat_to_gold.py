"""
convert_maccrobat_to_gold.py
-----------------------------
Converts MACCROBAT brat standoff (.txt + .ann) files into the gold standard
JSON format used by evaluate_re.py.

What it does:
  1. Parses entities from .ann files and maps MACCROBAT types → pipeline types
  2. Maps MACCROBAT CAUSE relations → CAUSES in the pipeline schema
  3. Outputs a JSON file with entities pre-populated and CAUSE relations mapped
  4. Prints a summary of entities and relations per document for manual review

After running, you should manually review the output and add any additional
relations (TREATS, REVEALS, INDICATES, etc.) that exist in the text but are
not annotated in MACCROBAT's schema.

Usage:
    # Single file pair:
    python convert_maccrobat_to_gold.py --input data/maccrobat --output gold_standard_maccrobat.json

    The --input folder should contain pairs of files: XXXX.txt and XXXX.ann
"""

import json
import argparse
import re
from pathlib import Path
from collections import defaultdict


# ═══════════════════════════════════════════════════════════════════════════
# MACCROBAT entity type → Pipeline entity type mapping
# ═══════════════════════════════════════════════════════════════════════════

ENTITY_TYPE_MAP = {
    # Direct mappings
    "Disease_disorder":       "DIAGNOSIS",
    "Sign_symptom":           "FINDING",
    "Medication":             "MEDICATION",
    "Therapeutic_procedure":  "PROCEDURE",
    "Diagnostic_procedure":   "EXAM",
    "Lab_value":              "FINDING",
    "Biological_structure":   "FINDING",
    # Contextual (kept for completeness but less useful for RE)
    "Age":                    None,  # skip
    "Sex":                    None,  # skip
    "History":                None,  # skip
    "Date":                   None,  # skip
    "Duration":               None,  # skip
    "Frequency":              None,  # skip
    "Clinical_event":         None,  # skip
    "Coreference":            None,  # skip
    "Detailed_description":   None,  # skip
    "Activity":               None,  # skip
    "Outcome":                "FINDING",
    "Subject":                None,  # skip
    "Family_history":         None,  # skip
    "Severity":               None,  # skip
    "Area":                   None,  # skip
    "Distance":               None,  # skip
    "Volume":                 None,  # skip
    "Mass":                   None,  # skip
    "Dosage":                 None,  # skip
    "Administration":         None,  # skip
    "Color":                  None,  # skip
    "Shape":                  None,  # skip
    "Texture":                None,  # skip
    "Nonbiological_location": None,  # skip
    "Other_entity":           None,  # skip
    "Other_event":            None,  # skip
}

# MACCROBAT relation → Pipeline relation mapping
RELATION_MAP = {
    "CAUSE": "CAUSES",
    # Other MACCROBAT relations don't map directly:
    # MODIFY, IDENTICAL, SUB_PROCEDURE, BEFORE, AFTER → not in pipeline schema
}


# ═══════════════════════════════════════════════════════════════════════════
# BRAT PARSER
# ═══════════════════════════════════════════════════════════════════════════

def parse_ann_file(ann_path: Path, text: str) -> dict:
    """
    Parse a brat .ann file and return entities, events, and relations.
    """
    entities = {}    # T_id → {type, start, end, text}
    events = {}      # E_id → {type, trigger_T_id}
    relations = []   # [{type, arg1_id, arg2_id}]
    attributes = {}  # A_id → {entity_id, attr_type, value}

    with open(ann_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if line.startswith("T"):
                # Entity: T1\tType start end\ttext
                parts = line.split("\t")
                if len(parts) < 3:
                    continue
                t_id = parts[0]
                type_span = parts[1].split()
                entity_type = type_span[0]
                # Handle discontinuous spans (e.g., "10 20;25 30")
                start = int(type_span[1])
                end = int(type_span[-1])
                entity_text = parts[2]
                entities[t_id] = {
                    "id": t_id,
                    "type": entity_type,
                    "start": start,
                    "end": end,
                    "text": entity_text,
                }

            elif line.startswith("E"):
                # Event: E1\tType:T_id Arg1:T_id ...
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                e_id = parts[0]
                event_parts = parts[1].split()
                trigger = event_parts[0]  # e.g., "Sign_symptom:T7"
                event_type, trigger_id = trigger.split(":")
                events[e_id] = {
                    "id": e_id,
                    "type": event_type,
                    "trigger": trigger_id,
                }

            elif line.startswith("R"):
                # Relation: R1\tTYPE Arg1:E1 Arg2:E2
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                r_id = parts[0]
                rel_parts = parts[1].split()
                if len(rel_parts) < 3:
                    continue
                rel_type = rel_parts[0]
                arg1 = rel_parts[1].split(":")[1]  # E_id or T_id
                arg2 = rel_parts[2].split(":")[1]
                relations.append({
                    "id": r_id,
                    "type": rel_type,
                    "arg1": arg1,
                    "arg2": arg2,
                })

            elif line.startswith("A"):
                # Attribute: A1\tPOLARITY E35 NEG
                parts = line.split("\t")
                if len(parts) >= 2:
                    attr_parts = parts[1].split()
                    if len(attr_parts) >= 3:
                        attributes[parts[0]] = {
                            "attr_type": attr_parts[0],
                            "entity_id": attr_parts[1],
                            "value": attr_parts[2],
                        }

    return {
        "entities": entities,
        "events": events,
        "relations": relations,
        "attributes": attributes,
    }


def resolve_event_to_entity(event_or_entity_id: str, events: dict, entities: dict) -> dict | None:
    """Resolve an event ID (E_id) or entity ID (T_id) to the underlying entity."""
    if event_or_entity_id.startswith("E"):
        event = events.get(event_or_entity_id)
        if event and event["trigger"] in entities:
            return entities[event["trigger"]]
    elif event_or_entity_id.startswith("T"):
        return entities.get(event_or_entity_id)
    return None


# ═══════════════════════════════════════════════════════════════════════════
# CONVERTER
# ═══════════════════════════════════════════════════════════════════════════

def convert_document(txt_path: Path, ann_path: Path) -> dict | None:
    """Convert a single MACCROBAT document pair to gold standard format."""
    text = txt_path.read_text(encoding="utf-8").strip()
    parsed = parse_ann_file(ann_path, text)

    doc_id = txt_path.stem
    entities = parsed["entities"]
    events = parsed["events"]
    relations_raw = parsed["relations"]

    # --- Map entities to pipeline types ---
    mapped_entities = {}
    for t_id, ent in entities.items():
        pipeline_type = ENTITY_TYPE_MAP.get(ent["type"])
        if pipeline_type is None:
            continue
        # Validate offset
        actual_text = text[ent["start"]:ent["end"]]
        if actual_text != ent["text"]:
            # Try to handle minor whitespace differences
            if actual_text.strip() == ent["text"].strip():
                pass
            else:
                continue
        mapped_entities[t_id] = {
            "text": ent["text"],
            "type": pipeline_type,
            "start": ent["start"],
            "end": ent["end"],
            "original_type": ent["type"],
        }

    # --- Map relations ---
    gold_relations = []

    for rel in relations_raw:
        pipeline_rel = RELATION_MAP.get(rel["type"])
        if pipeline_rel is None:
            continue

        # Resolve arg1 and arg2 to entities
        head_ent = resolve_event_to_entity(rel["arg1"], events, entities)
        tail_ent = resolve_event_to_entity(rel["arg2"], events, entities)

        if head_ent is None or tail_ent is None:
            continue

        head_type = ENTITY_TYPE_MAP.get(head_ent["type"])
        tail_type = ENTITY_TYPE_MAP.get(tail_ent["type"])

        if head_type is None or tail_type is None:
            continue

        gold_relations.append({
            "head": {
                "text": head_ent["text"],
                "type": head_type,
                "start": head_ent["start"],
                "end": head_ent["end"],
            },
            "tail": {
                "text": tail_ent["text"],
                "type": tail_type,
                "start": tail_ent["start"],
                "end": tail_ent["end"],
            },
            "relation": pipeline_rel,
        })

    # --- Build entity summary for manual annotation help ---
    entity_summary = []
    for t_id, me in sorted(mapped_entities.items(), key=lambda x: x[1]["start"]):
        entity_summary.append({
            "text": me["text"],
            "type": me["type"],
            "start": me["start"],
            "end": me["end"],
        })

    return {
        "doc_id": doc_id,
        "text": text,
        "relations": gold_relations,
        "_entities_for_annotation": entity_summary,
        "_unmapped_relation_count": len([r for r in relations_raw if r["type"] not in RELATION_MAP]),
        "_total_maccrobat_relations": len(relations_raw),
    }


# ═══════════════════════════════════════════════════════════════════════════
# MANUAL ANNOTATION HELPER
# ═══════════════════════════════════════════════════════════════════════════

def print_annotation_guide(doc: dict):
    """Print a guide to help manual annotation of missing relations."""
    print(f"\n{'─'*70}")
    print(f"Document: {doc['doc_id']}")
    print(f"Auto-mapped relations: {len(doc['relations'])} (from MACCROBAT CAUSE)")
    print(f"Skipped MACCROBAT relations: {doc['_unmapped_relation_count']} (MODIFY, BEFORE, etc.)")
    print(f"{'─'*70}")

    # Print text with entity highlights
    print(f"\nTEXT:\n{doc['text']}\n")

    # Print entities grouped by type
    entities_by_type = defaultdict(list)
    for e in doc["_entities_for_annotation"]:
        entities_by_type[e["type"]].append(e)

    print("ENTITIES (mapped to pipeline types):")
    for etype in ["MEDICATION", "DIAGNOSIS", "EXAM", "FINDING", "PROCEDURE", "CARDIOTOXICITY"]:
        ents = entities_by_type.get(etype, [])
        if ents:
            print(f"  {etype}:")
            for e in ents:
                print(f"    - '{e['text']}' [{e['start']}-{e['end']}]")

    # Print auto-mapped relations
    if doc["relations"]:
        print("\nAUTO-MAPPED RELATIONS (from MACCROBAT CAUSE):")
        for r in doc["relations"]:
            print(f"  {r['head']['text']} --[{r['relation']}]--> {r['tail']['text']}")

    # Print suggested relation candidates
    meds = entities_by_type.get("MEDICATION", [])
    diags = entities_by_type.get("DIAGNOSIS", [])
    exams = entities_by_type.get("EXAM", [])
    findings = entities_by_type.get("FINDING", [])

    suggestions = []
    for med in meds:
        for diag in diags:
            suggestions.append(f"  ? {med['text']} --[TREATS/CAUSES]--> {diag['text']}")
    for exam in exams:
        for finding in findings:
            suggestions.append(f"  ? {exam['text']} --[REVEALS/INDICATES]--> {finding['text']}")

    if suggestions:
        print(f"\nSUGGESTED CANDIDATES (review manually):")
        for s in suggestions[:15]:  # Limit to 15
            print(s)
        if len(suggestions) > 15:
            print(f"  ... and {len(suggestions) - 15} more candidates")

    print()


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Convert MACCROBAT to RE gold standard")
    parser.add_argument("--input", required=True, help="Folder with .txt/.ann file pairs")
    parser.add_argument("--output", default="gold_standard_maccrobat.json", help="Output JSON")
    parser.add_argument("--verbose", action="store_true", help="Print annotation guide per document")
    args = parser.parse_args()

    input_dir = Path(args.input)
    if not input_dir.is_dir():
        print(f"Error: {input_dir} is not a directory")
        return

    # Find all .txt files that have matching .ann files
    txt_files = sorted(input_dir.glob("*.txt"))
    pairs = []
    for txt_path in txt_files:
        ann_path = txt_path.with_suffix(".ann")
        if ann_path.exists():
            pairs.append((txt_path, ann_path))

    if not pairs:
        print(f"No .txt/.ann pairs found in {input_dir}")
        return

    print(f"Found {len(pairs)} document pairs in {input_dir}")

    documents = []
    total_auto_relations = 0
    total_entities = 0

    for txt_path, ann_path in pairs:
        doc = convert_document(txt_path, ann_path)
        if doc is None:
            continue

        documents.append(doc)
        total_auto_relations += len(doc["relations"])
        total_entities += len(doc["_entities_for_annotation"])

        if args.verbose:
            print_annotation_guide(doc)

    # Write output
    gold = {
        "metadata": {
            "description": "Gold standard from MACCROBAT clinical reports for RE evaluation",
            "source": "MACCROBAT corpus (brat standoff format)",
            "n_documents": len(documents),
            "n_auto_mapped_relations": total_auto_relations,
            "n_entities": total_entities,
            "note": "Only CAUSE relations were auto-mapped. TREATS, REVEALS, INDICATES, "
                    "ASSOCIATED_WITH, REDUCES, INCREASES must be annotated manually. "
                    "Fields starting with '_' are annotation helpers and can be removed.",
            "relation_types": [
                "CAUSES", "TREATS", "INDICATES", "CONTRAINDICATED",
                "ASSOCIATED_WITH", "REVEALS", "REDUCES", "INCREASES",
            ],
        },
        "documents": documents,
    }

    Path(args.output).write_text(
        json.dumps(gold, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"\n{'='*60}")
    print(f"Converted {len(documents)} documents")
    print(f"Auto-mapped relations (CAUSE→CAUSES): {total_auto_relations}")
    print(f"Total mapped entities: {total_entities}")
    print(f"Written to: {args.output}")
    print(f"\nNEXT STEPS:")
    print(f"  1. Run with --verbose to see annotation candidates")
    print(f"  2. Open {args.output} and add TREATS, REVEALS, INDICATES relations manually")
    print(f"  3. Remove '_entities_for_annotation' and '_unmapped_relation_count' fields")
    print(f"  4. Run evaluate_re.py with the completed gold standard")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
