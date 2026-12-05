from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(
        description="Prepare a document-level 140/30/30 MACCROBAT split for the final NER evaluation."
    )
    p.add_argument("--data", default="data/maccrobat", help="Folder containing MACCROBAT .txt/.ann pairs.")
    p.add_argument("--output", default="chapter4_experiments/ner_final_data")
    p.add_argument("--project-root", default=".")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-docs", type=int, default=140)
    p.add_argument("--val-docs", type=int, default=30)
    p.add_argument("--test-docs", type=int, default=30)
    p.add_argument("--force", action="store_true", help="Overwrite an existing final split.")
    args = p.parse_args()

    project_root = Path(args.project_root).resolve()
    sys.path.insert(0, str(project_root))

    from training.prepare_data import read_brat, document_to_chunks

    data_dir = (project_root / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data)
    output_dir = (project_root / args.output).resolve() if not Path(args.output).is_absolute() else Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_path = output_dir / "split_docs_final.json"
    if split_path.exists() and not args.force:
        print(f"Final split already exists: {split_path}")
        print("It was NOT overwritten. Use --force only if you intentionally want a different split.")
        return

    txt_files = sorted(data_dir.glob("*.txt"))
    if not txt_files:
        txt_files = sorted(data_dir.rglob("*.txt"))

    docs = []
    seen_ids = set()
    for txt_path in txt_files:
        ann_path = txt_path.with_suffix(".ann")
        if not ann_path.exists():
            continue

        doc_id = txt_path.stem
        if doc_id in seen_ids:
            raise ValueError(f"Duplicate document id: {doc_id}")
        seen_ids.add(doc_id)

        doc = read_brat(txt_path, ann_path)
        if doc is None:
            continue
        doc["doc_id"] = doc_id
        docs.append(doc)

    expected = args.train_docs + args.val_docs + args.test_docs
    if len(docs) != expected:
        raise ValueError(
            f"Expected {expected} paired documents but found {len(docs)} in {data_dir}. "
            "For MACCROBAT the expected total is 200."
        )

    rng = random.Random(args.seed)
    shuffled = docs[:]
    rng.shuffle(shuffled)

    train_docs = shuffled[:args.train_docs]
    val_docs = shuffled[args.train_docs:args.train_docs + args.val_docs]
    test_docs = shuffled[args.train_docs + args.val_docs:]

    train_ids = {d["doc_id"] for d in train_docs}
    val_ids = {d["doc_id"] for d in val_docs}
    test_ids = {d["doc_id"] for d in test_docs}

    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise RuntimeError("Document leakage detected between train/validation/test.")

    def positive_chunks(doc_list):
        chunks = []
        for d in doc_list:
            for chunk in document_to_chunks(d["text"], d["entities"]):
                # training/finetune_gliner.py already drops negative chunks.
                # Save only the examples that will actually be consumed.
                if chunk.get("ner"):
                    chunks.append(chunk)
        return chunks

    train_chunks = positive_chunks(train_docs)
    val_chunks = positive_chunks(val_docs)

    (output_dir / "train.json").write_text(
        json.dumps(train_chunks, ensure_ascii=True), encoding="utf-8"
    )
    (output_dir / "validation.json").write_text(
        json.dumps(val_chunks, ensure_ascii=True), encoding="utf-8"
    )

    split_info = {
        "seed": args.seed,
        "split_level": "document",
        "n_documents": len(docs),
        "n_train_docs": len(train_docs),
        "n_validation_docs": len(val_docs),
        "n_test_docs": len(test_docs),
        "n_train_chunks_with_entities": len(train_chunks),
        "n_validation_chunks_with_entities": len(val_chunks),
        "train_doc_ids": sorted(train_ids),
        "validation_doc_ids": sorted(val_ids),
        "test_doc_ids": sorted(test_ids),
        "test_policy": (
            "The final test partition is excluded from the final model training and checkpoint "
            "selection. Do not inspect test results before the final configuration is frozen."
        ),
    }
    split_path.write_text(json.dumps(split_info, indent=2), encoding="utf-8")

    print("\n=== Final NER split prepared ===")
    print(f"Documents:  {len(docs)}")
    print(f"Train:      {len(train_docs)}")
    print(f"Validation: {len(val_docs)}")
    print(f"Test:       {len(test_docs)}")
    print(f"Train chunks with entities:      {len(train_chunks)}")
    print(f"Validation chunks with entities: {len(val_chunks)}")
    print(f"Metadata: {split_path}")
    print("\nDo not modify this split after looking at final test results.")


if __name__ == "__main__":
    main()
