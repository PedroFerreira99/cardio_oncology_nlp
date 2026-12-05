$ErrorActionPreference = "Stop"

python chapter4_experiments/chapter4_ner_final_evaluation.py `
  --data data/maccrobat `
  --split chapter4_experiments/ner_final_data/split_docs_final.json `
  --model-path models/gliner-cardio-oncology-final/final `
  --output-dir chapter4_results/ner_final/heldout
