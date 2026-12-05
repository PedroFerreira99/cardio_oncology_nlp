$ErrorActionPreference = "Stop"

python chapter4_experiments/chapter4_maccrobat_re_validation_semantic.py `
  --data data/maccrobat `
  --split chapter4_experiments/ner_final_data/split_docs_final.json `
  --output-dir chapter4_results/re_maccrobat_validation_semantic `
  --threshold 0.4 `
  --top-k 1
