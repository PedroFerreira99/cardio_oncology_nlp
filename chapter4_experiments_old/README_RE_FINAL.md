# Chapter 4 — Relation Extraction Evaluation

## Important adapter correction before evaluation

The existing adapter resolves GLiREL endpoints using:

`entity.text == raw["head_text"]`

Current GLiREL public examples return `head_text` and `tail_text` as token lists and also return
`head_pos`/`tail_pos`. The corrected adapter therefore resolves endpoints by token positions,
with a unique-text fallback only for compatibility.

The corrected file also exposes:
- `extract_relations_glirel_only`
- `extract_relations_rules_only`
- `extract_relations` (combined; production default)

The default production behaviour remains GLiREL + rule complement.

## Installation

Copy:

`chapter4_experiments/glirel_re_corrected.py`

over:

`src/adapters/re/glirel_re.py`

Keep a backup of the original if desired.

## Step 1 — Smoke test

Run only the 8-case oracle-entity smoke test first:

```powershell
.\chapter4_experiments\run_re_smoke.ps1
```

This checks that GLiREL loads, token spans resolve, all eight relation labels can be passed to
the model, and the evaluator works. Do not use the smoke-set numbers as final thesis results.

Send the console output before running the held-out set if anything fails or looks structurally wrong.

## Step 2 — Final oracle-entity evaluation

Once the smoke test runs correctly:

```powershell
.\chapter4_experiments\run_re_final_oracle.ps1
```

The held-out controlled set contains:
- 56 short clinical statements;
- 48 explicit gold relations;
- 6 gold examples for each of the 8 relation labels;
- 8 no-relation controls, including negated/co-occurring concepts.

This isolates Relation Extraction from NER.

## Step 3 — Pipeline condition

After the oracle run is frozen:

```powershell
.\chapter4_experiments\run_re_final_both.ps1
```

This evaluates the same frozen relation set with both reference entities and the final ensemble
NER entities, allowing NER error propagation to be measured.

## Scoring

For oracle entities:
- exact endpoint matching is the primary strict score;
- overlap is also reported for consistency.

For predicted NER:
- exact and overlap endpoint matching are both reported;
- overlap is useful when the NER identifies the correct mention with slightly different boundaries.

All relations are directional.

## Output

Each result directory contains:
- `re_overall.csv`
- per-relation CSVs
- predictions
- false-positive / false-negative error files

The GLiREL threshold remains fixed at 0.40. Do not tune it on the held-out set.
