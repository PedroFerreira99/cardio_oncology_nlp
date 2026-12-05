"""
eval_holdout.py
Corre a avaliação apenas sobre os documentos de teste (os que o modelo
fine-tuned NUNCA viu).

Como funciona:
    1. Lê training/data/split_docs.json para saber quais são os doc_ids de teste
    2. Cria data/maccrobat_holdout/ só com esses documentos (cópia de .txt e .ann)
    3. Corre python -m evaluation.run_evaluation --data data/maccrobat_holdout/

Uso:
    python eval_holdout.py
    python eval_holdout.py --data data/maccrobat --output evaluation/results_holdout
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Avaliação sobre documentos de teste apenas")
    parser.add_argument("--data",   default="data/maccrobat",
                        help="Directório MACCROBAT original (default: data/maccrobat)")
    parser.add_argument("--split",  default="training/data/split_docs.json",
                        help="Ficheiro split_docs.json (default: training/data/split_docs.json)")
    parser.add_argument("--output", default="evaluation/results_holdout",
                        help="Directório de saída (default: evaluation/results_holdout)")
    parser.add_argument("--holdout-dir", default="data/maccrobat_holdout",
                        help="Directório temporário com só os documentos de teste")
    args = parser.parse_args()

    split_path = Path(args.split)
    if not split_path.exists():
        print(f"ERRO: {split_path} não existe.", file=sys.stderr)
        print("Corre primeiro: python -m training.prepare_data --data data/maccrobat --output training/data",
              file=sys.stderr)
        return 1

    split_info = json.loads(split_path.read_text(encoding="utf-8"))
    if split_info.get("split_level") != "document":
        print(f"ERRO: split_level={split_info.get('split_level')!r}, esperado 'document'.", file=sys.stderr)
        print("O patch em training/prepare_data.py não foi aplicado. Aborta.", file=sys.stderr)
        return 1

    test_ids = set(split_info["test_doc_ids"])
    print(f"Documentos de teste: {len(test_ids)}")

    # ── 1. Criar holdout dir com apenas os documentos de teste ─────────────
    data_dir = Path(args.data)
    if not data_dir.exists():
        print(f"ERRO: {data_dir} não existe.", file=sys.stderr)
        return 1

    holdout_dir = Path(args.holdout_dir)
    if holdout_dir.exists():
        shutil.rmtree(holdout_dir)
    holdout_dir.mkdir(parents=True)

    copied = 0
    missing = []
    for doc_id in test_ids:
        txt = data_dir / f"{doc_id}.txt"
        ann = data_dir / f"{doc_id}.ann"
        if not txt.exists():
            # Try recursive search
            candidates = list(data_dir.rglob(f"{doc_id}.txt"))
            if candidates:
                txt = candidates[0]
                ann = txt.with_suffix(".ann")
        if txt.exists() and ann.exists():
            shutil.copy(txt, holdout_dir / f"{doc_id}.txt")
            shutil.copy(ann, holdout_dir / f"{doc_id}.ann")
            copied += 1
        else:
            missing.append(doc_id)

    print(f"Copiados {copied} pares .txt/.ann para {holdout_dir}")
    if missing:
        print(f"AVISO: {len(missing)} documento(s) em falta: {missing[:5]}...")

    if copied == 0:
        print("ERRO: nenhum documento copiado. Verifica o --data.", file=sys.stderr)
        return 1

    # ── 2. Correr a avaliação existente sobre o holdout ─────────────────────
    print()
    print("═" * 66)
    print(f"  Correr avaliação: python -m evaluation.run_evaluation")
    print(f"                       --data {holdout_dir}")
    print(f"                       --output {args.output}")
    print("═" * 66)
    print()

    cmd = [
        sys.executable, "-m", "evaluation.run_evaluation",
        "--data",   str(holdout_dir),
        "--output", args.output,
    ]
    result = subprocess.run(cmd)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
