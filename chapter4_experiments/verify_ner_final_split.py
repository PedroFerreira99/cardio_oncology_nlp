from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description="Verify the final document-level NER split.")
    p.add_argument("--split", default="chapter4_experiments/ner_final_data/split_docs_final.json")
    p.add_argument("--data", default="data/maccrobat")
    args = p.parse_args()

    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    train = set(split["train_doc_ids"])
    val = set(split["validation_doc_ids"])
    test = set(split["test_doc_ids"])

    assert not (train & val), f"Train/validation overlap: {sorted(train & val)[:5]}"
    assert not (train & test), f"Train/test overlap: {sorted(train & test)[:5]}"
    assert not (val & test), f"Validation/test overlap: {sorted(val & test)[:5]}"

    data_dir = Path(args.data)
    txts = sorted(data_dir.glob("*.txt")) or sorted(data_dir.rglob("*.txt"))
    available = {p.stem for p in txts if p.with_suffix(".ann").exists()}

    missing = (train | val | test) - available
    assert not missing, f"Split contains missing documents: {sorted(missing)[:10]}"

    assert len(train) == split["n_train_docs"]
    assert len(val) == split["n_validation_docs"]
    assert len(test) == split["n_test_docs"]
    assert len(train | val | test) == split["n_documents"]

    print("NER final split integrity: OK")
    print(f"Train={len(train)} | Validation={len(val)} | Test={len(test)}")
    print("No document overlap between partitions.")


if __name__ == "__main__":
    main()
