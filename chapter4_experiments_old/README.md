# GLiREL-only smoke test

The old evaluator expected three modes: GLiREL, rules, and combined.
The production adapter is now intentionally GLiREL-only, so that evaluator is obsolete.

Run:

```powershell
.\chapter4_experiments\run_re_smoke_glirel_only.ps1
```

This smoke test is only a technical check. Do not report its score as the final Relation Extraction result.
