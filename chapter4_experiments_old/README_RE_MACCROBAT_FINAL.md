# Final MACCROBAT Relation Extraction Evaluation

This evaluator uses the same frozen 30-document MACCROBAT test split used by
the final NER evaluation.

It does **not** modify the production relation taxonomy in `glirel_re.py`.
For benchmarking only, it supplies GLiREL with the native relation labels found
in the MACCROBAT gold annotations.

## Important design choices

- Gold/reference entities are supplied to GLiREL (oracle-entity condition).
- BRAT relation arguments are resolved both as `R -> T` and `R -> E -> T`.
- Discontinuous endpoints are reported and excluded from the primary score.
- GLiREL is run sentence by sentence, matching the production RE design.
- `threshold=0.4` and `top_k=1` are fixed before inspecting the final scores.
- No lexical rules, medication lists, relation-specific patterns, or type
  constraints are used.
- The primary score is directional and uses same-sentence gold relations.
- A secondary diagnostic score treats `IDENTICAL` as symmetric.
- An additional effective score counts resolved cross-sentence gold relations as
  false negatives, quantifying the limitation introduced by sentence-level RE.

## Run

From the project root:

```powershell
.\chapter4_experiments\run_maccrobat_re_final_oracle.ps1
```

## Outputs

`chapter4_results/re_maccrobat_final_oracle/`

- `re_coverage_summary.txt`
- `re_coverage_by_relation.csv`
- `re_overall.csv`
- `re_per_relation.csv`
- `re_predictions.csv`
- `re_errors.csv`
- `re_final_summary.txt`

After the run, send back `re_final_summary.txt`, `re_coverage_by_relation.csv`,
`re_per_relation.csv`, and `re_errors.csv`.

Do not tune the threshold or relation labels after inspecting the held-out test
results.
