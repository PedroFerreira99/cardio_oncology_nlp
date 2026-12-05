$ErrorActionPreference = "Stop"

python chapter4_experiments/chapter4_normalisation_evaluation.py `
  --reference chapter4_experiments/semantic_normalisation_reference.csv `
  --output-dir chapter4_results/normalisation_final
