# Final Semantic Normalisation Evaluation

This package evaluates the current local curated cardio-oncology normaliser without changing its implementation.

## Files

- `semantic_normalisation_reference.csv`: 100 controlled evaluation cases.
- `chapter4_normalisation_evaluation.py`: evaluation script.
- `run_normalisation_final.ps1`: PowerShell runner.

## Reference set

The 100 cases contain:
- exact dictionary forms;
- longer clinical phrases designed to exercise the current partial-matching rule;
- expected-unmapped cases, including deliberate substring traps.

The gold mappings use the identifiers already encoded in the project's `CARDIO_ONCOLOGY_ONTOLOGY`. The purpose is to evaluate the implemented normalisation behaviour, not to externally validate the ontology identifiers themselves.

## Metrics

The script reports:
- positive concept coverage;
- mapping accuracy among mapped positive concepts;
- end-to-end positive accuracy;
- exact-form coverage/accuracy;
- partial-form coverage/accuracy;
- correct-rejection rate for expected-unmapped cases;
- false-mapping rate;
- category-level results;
- detailed errors.

## Run

From the project root:

```powershell
.\chapter4_experiments\run_normalisation_final.ps1
```

or:

```powershell
python chapter4_experiments/chapter4_normalisation_evaluation.py `
  --reference chapter4_experiments/semantic_normalisation_reference.csv `
  --output-dir chapter4_results/normalisation_final
```

## Expected outputs

`chapter4_results/normalisation_final/`

- `normalisation_summary.txt`
- `normalisation_summary.json`
- `normalisation_detailed_results.csv`
- `normalisation_by_category.csv`
- `normalisation_errors.csv`
- `normalisation_final.tex`

Do not change the reference set after inspecting the final results unless correcting a demonstrable annotation error. If the implementation is changed after this evaluation, rerun the complete fixed reference set and document the change.
