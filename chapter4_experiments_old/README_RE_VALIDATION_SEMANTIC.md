# MACCROBAT RE validation with semantic prompts

This run is deliberately performed on the fixed 30-document VALIDATION split,
not on the final test split.

The production adapter is not modified.

The native MACCROBAT labels are presented to GLiREL as semantic descriptions:

- MODIFY -> modifies or describes
- BEFORE -> occurs before
- AFTER -> occurs after
- CAUSE -> causes
- IDENTICAL -> refers to the same entity or event as
- SUB_PROCEDURE -> is a subprocedure of

No medication lists, disease lists, lexical cue rules, type constraints, or
relation-specific training examples are used.

Threshold and top_k remain fixed at 0.4 and 1.

Run from the project root:

```powershell
.\chapter4_experiments\run_maccrobat_re_validation_semantic.ps1
```

Send back:

- `re_validation_summary.txt`
- `re_validation_per_relation.csv`
- `re_validation_raw_label_counts.csv`
- optionally `re_validation_errors.csv`

Do not rerun the final test set until the validation output has been inspected
and the benchmark interface has been frozen.
