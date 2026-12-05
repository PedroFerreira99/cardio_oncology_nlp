$ErrorActionPreference = "Stop"

python -m training.finetune_gliner `
  --data data/maccrobat `
  --output models/gliner-cardio-oncology-final `
  --epochs 5 `
  --batch-size 4 `
  --lr 5e-6 `
  --train-data chapter4_experiments/ner_final_data/train.json `
  --test-data chapter4_experiments/ner_final_data/validation.json
