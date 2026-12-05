"""
training/prepare_data.py
-------------------------
Converte MACCROBAT (brat) para formato GLiNER de treino.
Processa ao nível do documento (chunks de 128 tokens).

CORRIGIDO — split ao nível do documento.
A versão anterior baralhava os chunks de todos os documentos juntos antes
de dividir. Chunks do mesmo documento ficavam em treino e em teste, o que
constitui fuga de informação. Esta versão baralha DOCUMENTOS, divide a
lista de documentos, e SÓ DEPOIS converte cada lado em chunks — cada
documento contribui com todos os seus chunks para exactamente um lado.

Grava também `split_docs.json` com os doc_ids de cada lado, para o script
de avaliação saber quais são os documentos de teste.

Uso:
    python -m training.prepare_data --data data/maccrobat --output training/data
"""

import json
import random
import argparse
from pathlib import Path
from loguru import logger

# Labels reais do MACCROBAT (CamelCase com underscore)
MACCROBAT_TO_GLINER = {
    "Disease_disorder":      "disease or disorder",
    "Sign_symptom":          "clinical sign or symptom",
    "Medication":            "medication or drug",
    "Therapeutic_procedure": "therapeutic procedure",
    "Diagnostic_procedure":  "diagnostic procedure",
    "Lab_value":             "laboratory value or biomarker",
    "Biological_attribute":  "biological attribute",
    "Clinical_event":        "clinical event",
    "Severity":              "severity or grade",
    "Detailed_description":  "clinical description",
    "Biological_structure":  "anatomical structure",
    "Nonbiological_location":"location",
    "Personal_background":   "personal background",
    "Family_history":        "family history",
    "Activity":              "activity",
    "Date":                  "date",
    "Age":                   "age",
    "Duration":              "duration",
    "Frequency":             "frequency",
    "Dosage":                "dosage",
    "Outcome":               "clinical outcome",
    "History":               "medical history",
    "Occupation":            "occupation",
    "Sex":                   "sex or gender",
    "Coreference":           "coreference",
    "Area":                  "area or measurement",
    "Volume":                "volume",
    "Mass":                  "mass or weight",
    "Color":                 "color",
    "Shape":                 "shape",
    "Texture":               "texture",
    "Distance":              "distance",
}

FOCUS_LABELS = {
    "Disease_disorder", "Sign_symptom", "Medication",
    "Therapeutic_procedure", "Diagnostic_procedure",
    "Lab_value", "Biological_attribute", "Clinical_event", "Severity",
    "History", "Detailed_description",
}


def read_brat(txt_path: Path, ann_path: Path) -> dict | None:
    try:
        text = txt_path.read_text(encoding="utf-8", errors="replace")
        entities = []
        for line in ann_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.startswith("T"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            span_parts = parts[1].split()
            if len(span_parts) < 3:
                continue
            label = span_parts[0]
            try:
                start = int(span_parts[1])
                end   = int(span_parts[-1])
            except ValueError:
                continue
            if label in FOCUS_LABELS:
                entities.append({
                    "label": label,
                    "start": start,
                    "end":   end,
                    "text":  parts[2]
                })
        return {"text": text, "entities": entities}
    except Exception as e:
        logger.warning(f"Error: {e}")
        return None


def tokenize_with_offsets(text: str) -> list[dict]:
    """
    Tokeniza por espaço e guarda os offsets de cada token.
    Retorna lista de {"text": tok, "start": s, "end": e, "idx": i}
    """
    tokens = []
    i = 0
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        j = i
        while j < len(text) and not text[j].isspace():
            j += 1
        tokens.append({"text": text[i:j], "start": i, "end": j, "idx": len(tokens)})
        i = j
    return tokens


def find_token_span(tokens: list[dict], char_start: int, char_end: int) -> tuple[int, int] | None:
    """Encontra os índices de token para um span de caracteres."""
    start_tok = end_tok = None
    for tok in tokens:
        # Start: token que contém char_start
        if tok["start"] <= char_start < tok["end"]:
            start_tok = tok["idx"]
        # Start com tolerância (char_start pode estar num espaço)
        if start_tok is None and tok["start"] <= char_start + 2 and tok["end"] > char_start:
            start_tok = tok["idx"]
        # End: token que contém ou chega até char_end
        if tok["start"] < char_end <= tok["end"]:
            end_tok = tok["idx"]
        if end_tok is None and tok["end"] >= char_end and tok["start"] < char_end:
            end_tok = tok["idx"]

    if start_tok is not None and end_tok is None:
        end_tok = start_tok  # entidade de um único token

    if start_tok is not None and end_tok is not None and start_tok <= end_tok:
        return start_tok, end_tok
    return None


def document_to_chunks(text: str, entities: list[dict], chunk_size: int = 128) -> list[dict]:
    """
    Divide um documento em chunks de chunk_size tokens com entidades.
    Preserva os offsets correctamente.
    """
    all_tokens = tokenize_with_offsets(text)
    if not all_tokens:
        return []

    chunks = []
    for chunk_start in range(0, len(all_tokens), chunk_size):
        chunk_tokens = all_tokens[chunk_start: chunk_start + chunk_size]
        if not chunk_tokens:
            continue

        char_start = chunk_tokens[0]["start"]
        char_end   = chunk_tokens[-1]["end"]
        token_words = [t["text"] for t in chunk_tokens]

        # Encontra entidades neste chunk
        ner_spans = []
        for ent in entities:
            # Entidade deve estar dentro do chunk
            if ent["start"] >= char_end or ent["end"] <= char_start:
                continue
            # Clip aos limites do chunk
            e_start = max(ent["start"], char_start)
            e_end   = min(ent["end"],   char_end)
            if e_end <= e_start:
                continue

            # Converte para índices de token DENTRO do chunk
            local_tokens = [{"text": t["text"],
                             "start": t["start"],
                             "end": t["end"],
                             "idx": t["idx"] - chunk_start}
                            for t in chunk_tokens]

            span = find_token_span(local_tokens, e_start, e_end)
            if span:
                gliner_label = MACCROBAT_TO_GLINER.get(ent["label"], ent["label"].lower())
                ner_spans.append([span[0], span[1], gliner_label])

        chunks.append({
            "tokenized_text": token_words,
            "ner": ner_spans,
        })

    return chunks


def _balance(chunks: list[dict]) -> tuple[list[dict], int, int]:
    """
    Devolve (chunks_balanceados, n_positivos, n_negativos_originais).
    Mantém todos os positivos + no máximo o mesmo número de negativos.
    """
    positives = [c for c in chunks if c["ner"]]
    negatives = [c for c in chunks if not c["ner"]]
    n_neg = min(len(negatives), len(positives))
    random.shuffle(negatives)
    balanced = positives + negatives[:n_neg]
    random.shuffle(balanced)
    return balanced, len(positives), len(negatives)


def prepare_splits(data_dir: str, output_dir: str, train_ratio: float = 0.8, seed: int = 42):
    """
    Divide DOCUMENTOS antes de os partir em chunks. Cada documento contribui
    com todos os seus chunks para exactamente um dos lados (treino ou teste).

    Grava:
      train.json          — chunks de treino, balanceados
      test.json           — chunks de teste,  balanceados
      split_docs.json     — metadados do split (doc_ids em cada lado)
    """
    data_dir   = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    txt_files = sorted(data_dir.glob("*.txt")) or sorted(data_dir.rglob("*.txt"))
    if not txt_files:
        logger.error(f"Nenhum .txt encontrado em {data_dir}")
        return [], []

    # ── 1. Carregar todos os documentos, guardando doc_id ─────────────────
    documents = []
    total_ents = 0
    for txt_path in txt_files:
        ann_path = txt_path.with_suffix(".ann")
        if not ann_path.exists():
            continue
        doc = read_brat(txt_path, ann_path)
        if not doc:
            continue
        doc["doc_id"] = txt_path.stem
        documents.append(doc)
        total_ents += len(doc["entities"])

    logger.info(f"Loaded {len(documents)} documents, {total_ents} entities (FOCUS_LABELS only)")
    if not documents:
        logger.error("Nenhum documento válido carregado")
        return [], []

    # ── 2. Split ao nível do DOCUMENTO ────────────────────────────────────
    random.seed(seed)
    docs = documents[:]           # cópia para não mutar a original
    random.shuffle(docs)
    n_train_docs = int(len(docs) * train_ratio)
    train_docs   = docs[:n_train_docs]
    test_docs    = docs[n_train_docs:]

    logger.info(f"Document-level split: {len(train_docs)} train docs / {len(test_docs)} test docs")

    # ── 3. Gerar chunks por lado e balancear DENTRO de cada lado ──────────
    def chunks_of(doc_list):
        out = []
        for d in doc_list:
            out.extend(document_to_chunks(d["text"], d["entities"]))
        return out

    train_chunks = chunks_of(train_docs)
    test_chunks  = chunks_of(test_docs)

    train_data, train_pos, train_neg = _balance(train_chunks)
    test_data,  test_pos,  test_neg  = _balance(test_chunks)

    logger.info(
        f"Train chunks: {len(train_data)} balanceados "
        f"(positives={train_pos}, negatives disponíveis={train_neg})"
    )
    logger.info(
        f"Test chunks:  {len(test_data)} balanceados "
        f"(positives={test_pos}, negatives disponíveis={test_neg})"
    )

    if not train_pos or not test_pos:
        logger.error("Um dos lados ficou sem positivos. Verifica os .ann.")
        return [], []

    # ── 4. Gravar train.json e test.json ─────────────────────────────────
    (output_dir / "train.json").write_text(
        json.dumps(train_data, ensure_ascii=True), encoding="utf-8"
    )
    (output_dir / "test.json").write_text(
        json.dumps(test_data, ensure_ascii=True), encoding="utf-8"
    )

    logger.success(f"Train: {len(train_data)} chunks → {output_dir / 'train.json'}")
    logger.success(f"Test:  {len(test_data)}  chunks → {output_dir / 'test.json'}")

    # ── 5. Gravar split_docs.json ────────────────────────────────────────
    split_info = {
        "seed":            seed,
        "train_ratio":     train_ratio,
        "split_level":     "document",
        "n_documents":     len(documents),
        "n_train_docs":    len(train_docs),
        "n_test_docs":     len(test_docs),
        "n_train_chunks":  len(train_data),
        "n_test_chunks":   len(test_data),
        "n_train_positives": train_pos,
        "n_test_positives":  test_pos,
        "chunk_size":      128,
        "focus_labels":    sorted(FOCUS_LABELS),
        "train_doc_ids":   sorted(d["doc_id"] for d in train_docs),
        "test_doc_ids":    sorted(d["doc_id"] for d in test_docs),
    }
    (output_dir / "split_docs.json").write_text(
        json.dumps(split_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.success(f"Split metadata → {output_dir / 'split_docs.json'}")

    # ── 6. Verificação de integridade — não pode haver documento em ambos ─
    train_ids = set(split_info["train_doc_ids"])
    test_ids  = set(split_info["test_doc_ids"])
    overlap   = train_ids & test_ids
    if overlap:
        logger.error(f"FUGA — {len(overlap)} documentos em ambos os lados: {sorted(overlap)[:5]}")
        raise ValueError(f"Document overlap between train and test: {len(overlap)} documents")
    logger.success(f"Integridade OK: nenhum documento em ambos os lados")

    return train_data, test_data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data",        required=True)
    p.add_argument("--output",      default="training/data")
    p.add_argument("--train-ratio", type=float, default=0.8)
    args = p.parse_args()
    prepare_splits(args.data, args.output, args.train_ratio)
