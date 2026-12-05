"""
verify_split.py
Verifica que o split gerado por training/prepare_data.py não tem fuga entre
treino e teste (ao nível do documento).

Uso:
    python verify_split.py [training/data/split_docs.json]

Sai com código 0 se ok, 1 se detectar problema.
"""

import json
import sys
from pathlib import Path

def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "training/data/split_docs.json")
    if not path.exists():
        print(f"ERRO: {path} não existe.")
        print("Corre primeiro: python -m training.prepare_data --data data/maccrobat --output training/data")
        return 1

    split = json.loads(path.read_text(encoding="utf-8"))

    train_ids = set(split.get("train_doc_ids", []))
    test_ids  = set(split.get("test_doc_ids",  []))
    overlap   = train_ids & test_ids

    print("─" * 60)
    print("  Verificação do split")
    print("─" * 60)
    print(f"  Nível do split       : {split.get('split_level', '(desconhecido)')}")
    print(f"  Seed                 : {split.get('seed', '(desconhecido)')}")
    print(f"  Rácio treino         : {split.get('train_ratio', '(desconhecido)')}")
    print(f"  Documentos treino    : {len(train_ids)}")
    print(f"  Documentos teste     : {len(test_ids)}")
    print(f"  Frases treino        : {split.get('n_train_chunks', 'N/A')}")
    print(f"  Frases teste         : {split.get('n_test_chunks', 'N/A')}")
    print(f"  Sobreposição de docs : {len(overlap)}")
    print("─" * 60)

    if split.get("split_level") != "document":
        print()
        print(f"  AVISO: split_level={split.get('split_level')!r}, esperado 'document'.")
        print(f"  Isto sugere que o patch NÃO foi aplicado ao prepare_data.py.")
        print(f"  Verifica que a função prepare_splits foi substituída.")
        return 1

    if overlap:
        print()
        print(f"  FALHOU: {len(overlap)} documento(s) em ambos os lados:")
        for did in sorted(overlap)[:5]:
            print(f"          {did}")
        return 1

    print()
    print("  PASSOU: sem sobreposição de documentos entre treino e teste.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
