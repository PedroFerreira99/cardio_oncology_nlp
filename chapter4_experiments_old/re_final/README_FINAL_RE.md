# Final Relation Extraction experiment

## Decision

Do **not** use the 60 MACCROBAT validation/test reports as the final RE gold
standard.

MACCROBAT remains the NER benchmark. Its relation taxonomy and broad clinical
scope are not sufficiently aligned with the cardio-oncology relation schema.

The final RE evaluation uses three fixed resources:

### 1. Development challenge set

`re_development_challenge.jsonl`

- 48 controlled clinical sentences;
- 4 positive examples for each of the eight relations;
- 16 hard negative sentences;
- 96 reviewed directed entity pairs in total;
- used **only** for confidence-threshold selection.

### 2. Final controlled challenge set

`re_final_challenge.jsonl`

- 96 controlled clinical sentences;
- 8 positive examples for each relation;
- 32 hard negative sentences;
- 192 reviewed directed pairs;
- independent of threshold selection.

This set measures relation-schema coverage. It is deliberately controlled and
balanced; it must **not** be presented as an estimate of natural relation
prevalence.

### 3. Final target-domain report set

`re_final_cardio_oncology_reports.jsonl`

- 20 source cardio-oncology reports were inspected;
- 19 contribute evaluable sentence-level cases;
- 33 evaluation sentences;
- 94 reviewed directed pairs;
- 17 `treats`, 13 `reveals`, 2 `associated with`, and 62 `NONE`;
- no threshold tuning is performed on these reports.

This set provides a more natural target-domain check, but relations absent from
the reports are not assigned per-class performance claims.

## Before running

Your local `src/adapters/re/glirel_re.py` should be the final GLiREL-only
version: sentence-level candidates, `top_k=1`, no medication/disease word lists,
and no rule fallback.

A copy of that final adapter is included under:

`PATCH_IF_NEEDED/glirel_re.py`

Only replace your local file if it is still the older rule-based version.

## Run

Extract this package into the project root. Then:

```powershell
.\chapter4_experimentse_final\RUN_RE_COMPLETE.ps1
```

The script:

1. validates all reference files;
2. selects the threshold on DEVELOPMENT only;
3. freezes it;
4. runs the final challenge set with gold entities;
5. runs the challenge set with predicted NER entities;
6. runs the cardio-oncology report set with gold entities;
7. runs the report set with predicted NER entities;
8. creates one final summary.

The final summary is:

`chapter4_results/re_final/FINAL_RE_SUMMARY.txt`

## Important thesis-integrity point

The reference annotations in this package have been prepared according to the
included annotation guide. Before describing them in the dissertation as
“manually verified reference annotations”, the researcher should inspect the
three `REVIEW_*.csv` files and confirm/correct the labels. This is a validation
step, not model tuning. Any correction must be made **before** running
`01_select_threshold.ps1`.

After the threshold-selection step, the final challenge/report labels must not
be changed because of model output.
