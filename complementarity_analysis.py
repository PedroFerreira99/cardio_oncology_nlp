"""
complementarity_analysis.py
----------------------------
Quantifica a complementaridade entre o fine-tuned GLiNER e o transformer
biomédico (d4data) sobre os 40 documentos held-out.

Para cada entidade de referência do gold, regista se foi capturada por:
  - só pelo fine-tuned
  - só pelo transformer
  - ambos
  - nenhum

Usa a mesma lógica de matching que evaluation/evaluator.py para garantir
que os TP contados aqui coincidem com os das tabelas 5.1/5.2.

Uso (raiz do projeto):
    python complementarity_analysis.py
    python complementarity_analysis.py --data data/maccrobat_holdout
"""

import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent))

from loguru import logger
from evaluation.brat_reader import load_maccrobat, map_label
from src.adapters.ner.finetuned_gliner import FinetunedGLiNERAdapter
from src.adapters.ner.biomedical_ner   import BiomedicalNERAdapter
from src.domain.entities.pipeline import PipelineState
from src.pipeline.nodes.nodes import preprocess_node


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def match_gold_ids(predictions: list[dict],
                   gold_entities:  list,
                   mode: str = "partial") -> set[int]:
    """
    Devolve o conjunto de índices de entidades gold que foram capturadas
    pelas predições. Replica a lógica de match em evaluation/evaluator.py:
    (a) texto igual OU um contido no outro, com labels iguais;
    (b) ou span sobreposto, com labels iguais;
    matching greedy — cada gold match apenas 1 predição.
    """
    gold_items = []
    for i, ent in enumerate(gold_entities):
        schema_label = map_label(ent.label)
        if schema_label == "outro":
            continue
        gold_items.append({
            "idx":     i,
            "text":    _normalize(ent.text),
            "label":   schema_label,
            "start":   ent.start,
            "end":     ent.end,
            "matched": False,
        })

    # mesmo filtro que evaluator.py
    pred_filtered = [
        p for p in predictions
        if p.get("entity_type", "outro") != "outro"
        and len(p.get("text", "").strip()) >= 2
    ]

    matched = set()
    for pred in pred_filtered:
        pt = _normalize(pred.get("text", ""))
        pl = pred.get("entity_type", "outro")
        ps = pred.get("start", 0)
        pe = pred.get("end", 0)

        for g in gold_items:
            if g["matched"]:
                continue
            label_match = (pl == g["label"])
            if not label_match:
                continue
            text_match = (pt == g["text"] or pt in g["text"] or g["text"] in pt)
            if mode == "exact":
                span_match = (ps == g["start"] and pe == g["end"])
            else:
                span_match = (ps < g["end"] and pe > g["start"])
            if text_match or span_match:
                g["matched"] = True
                matched.add(g["idx"])
                break

    return matched


def run(data_dir: str, output_path: str) -> None:
    documents = load_maccrobat(data_dir)
    logger.info(f"Loaded {len(documents)} held-out documents")

    logger.info("Loading fine-tuned adapter...")
    finetuned = FinetunedGLiNERAdapter()

    logger.info("Loading transformer adapter...")
    transformer = BiomedicalNERAdapter()

    # matched by config: set of (doc_id, gold_idx)
    matched   = {"finetuned": set(), "transformer": set()}
    # matched by config × label
    matched_lbl = {
        "finetuned":   defaultdict(set),
        "transformer": defaultdict(set),
    }
    total_gold_by_label = defaultdict(int)

    for i, doc in enumerate(documents, 1):
        if i % 5 == 0:
            logger.info(f"  {i}/{len(documents)}")

        # mesmo pré-processamento que run_evaluation.py
        state = PipelineState(raw_text=doc["text"], patient_id=doc["doc_id"])
        state = preprocess_node(state)
        state.anonymized_text = state.preprocessed_text

        try:
            fpreds = [e.model_dump() for e in finetuned.extract(state.anonymized_text)]
        except Exception as e:
            logger.warning(f"  finetuned failed on {doc['doc_id']}: {e}")
            fpreds = []
        try:
            tpreds = [e.model_dump() for e in transformer.extract(state.anonymized_text)]
        except Exception as e:
            logger.warning(f"  transformer failed on {doc['doc_id']}: {e}")
            tpreds = []

        f_idx = match_gold_ids(fpreds, doc["entities"])
        t_idx = match_gold_ids(tpreds, doc["entities"])

        # map de gold_idx → label, para agregação por tipo
        gold_lbl = {j: map_label(e.label) for j, e in enumerate(doc["entities"])}

        for j in f_idx:
            key = (doc["doc_id"], j)
            matched["finetuned"].add(key)
            matched_lbl["finetuned"][gold_lbl[j]].add(key)
        for j in t_idx:
            key = (doc["doc_id"], j)
            matched["transformer"].add(key)
            matched_lbl["transformer"][gold_lbl[j]].add(key)

        for j, e in enumerate(doc["entities"]):
            lbl = map_label(e.label)
            if lbl != "outro":
                total_gold_by_label[lbl] += 1

    total_gold = sum(total_gold_by_label.values())

    both      = matched["finetuned"] & matched["transformer"]
    only_f    = matched["finetuned"] - matched["transformer"]
    only_t    = matched["transformer"] - matched["finetuned"]
    union     = matched["finetuned"] | matched["transformer"]

    # ── Impressão ─────────────────────────────────────────────────────────
    hr = "═" * 72
    print()
    print(hr)
    print("  COMPLEMENTARITY ANALYSIS — TP DECOMPOSITION")
    print(hr)
    print(f"  In-schema gold entities:              {total_gold:6d}")
    print()
    print(f"  TP by fine-tuned:                     {len(matched['finetuned']):6d}")
    print(f"  TP by transformer:                    {len(matched['transformer']):6d}")
    print(f"  TP by both (intersection):            {len(both):6d}")
    print(f"  TP by fine-tuned only:                {len(only_f):6d}")
    print(f"  TP by transformer only:               {len(only_t):6d}")
    print(f"  TP by union (upper bound for ensemble):{len(union):6d}")
    print()
    if len(union) > 0:
        print(f"  Jaccard(fine-tuned, transformer):     {len(both)/len(union):6.3f}")
    if total_gold > 0:
        print(f"  Union coverage of gold:               {len(union)/total_gold:6.3f}")
    print()
    print(f"  For reference, ensemble TP (Table 5.1): 2887")

    print()
    print("─" * 72)
    print("  PER LABEL")
    print("─" * 72)
    print(f"  {'Label':18s} {'Gold':>6s} {'F':>6s} {'T':>6s} {'Both':>6s} {'F-only':>7s} {'T-only':>7s} {'Union':>6s}")
    per_label_out = {}
    for lbl in ["diagnóstico", "medicamento", "procedimento", "exame", "achado_clinico"]:
        f = matched_lbl["finetuned"][lbl]
        t = matched_lbl["transformer"][lbl]
        b  = f & t
        of = f - t
        ot = t - f
        u  = f | t
        print(f"  {lbl:18s} {total_gold_by_label[lbl]:6d} {len(f):6d} {len(t):6d} {len(b):6d} {len(of):7d} {len(ot):7d} {len(u):6d}")
        per_label_out[lbl] = {
            "gold": total_gold_by_label[lbl],
            "finetuned":        len(f),
            "transformer":      len(t),
            "both":             len(b),
            "finetuned_only":   len(of),
            "transformer_only": len(ot),
            "union":            len(u),
        }

    # ── Gravar JSON ───────────────────────────────────────────────────────
    output = {
        "total_gold_in_schema":  total_gold,
        "total_gold_by_label":   dict(total_gold_by_label),
        "tp_finetuned":          len(matched["finetuned"]),
        "tp_transformer":        len(matched["transformer"]),
        "tp_both":               len(both),
        "tp_finetuned_only":     len(only_f),
        "tp_transformer_only":   len(only_t),
        "tp_union":              len(union),
        "jaccard":               len(both)/len(union) if len(union) > 0 else 0.0,
        "union_coverage":        len(union)/total_gold if total_gold > 0 else 0.0,
        "per_label":             per_label_out,
        "reference_ensemble_tp": 2887,
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    print(f"  Saved: {output_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data",   default="data/maccrobat_holdout",
                   help="Directório dos documentos held-out (default: data/maccrobat_holdout)")
    p.add_argument("--output", default="evaluation/results_holdout/complementarity.json")
    args = p.parse_args()
    run(args.data, args.output)
