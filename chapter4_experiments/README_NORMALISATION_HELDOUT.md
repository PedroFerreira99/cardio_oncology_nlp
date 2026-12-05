# Held-out Semantic Normalisation Evaluation

This is a second, independent controlled test set created after the substring-matching defect was corrected.

## Important
Freeze `clinical_normalizer.py` before running this test. Do not change the dictionary or matching rule after inspecting these results if the goal is to report this set as held-out evaluation.

## Test set
50 cases:
- 25 new supported variants containing a known ontology term;
- 10 clinically equivalent unseen lexical forms/abbreviations, testing generalisation beyond literal substring matching;
- 15 new negative/out-of-scope concepts expected to remain unmapped.

No input phrase is copied from the first 100-case diagnostic/regression set.

## Run
```powershell
.\chapter4_experiments\run_normalisation_heldout.ps1
```

## Outputs
`chapter4_results/normalisation_heldout/`
- `normalisation_heldout_summary.txt`
- `normalisation_heldout_summary.json`
- `normalisation_heldout_detailed.csv`
- `normalisation_heldout_errors.csv`

The distinction between supported variants and unseen aliases is important: a dictionary-based normaliser can be precise within its curated vocabulary while still having limited lexical generalisation.
