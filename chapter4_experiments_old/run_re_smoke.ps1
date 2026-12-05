$ErrorActionPreference = "Stop"

python chapter4_experiments/chapter4_re_evaluation.py `
  --reference chapter4_experiments/re_smoke_reference.jsonl `
  --output-dir chapter4_results/re_smoke `
  --entity-condition oracle
