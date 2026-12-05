$ErrorActionPreference = "Stop"

python chapter4_experiments/prepare_ner_final_split.py `
  --data data/maccrobat `
  --output chapter4_experiments/ner_final_data

python chapter4_experiments/verify_ner_final_split.py `
  --split chapter4_experiments/ner_final_data/split_docs_final.json `
  --data data/maccrobat
