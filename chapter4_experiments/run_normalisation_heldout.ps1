$ErrorActionPreference = "Stop"

python chapter4_experiments/chapter4_normalisation_heldout_evaluation.py `
  --reference chapter4_experiments/semantic_normalisation_heldout_reference.csv `
  --output-dir chapter4_results/normalisation_heldout
