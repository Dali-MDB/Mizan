# Eval harness (minimal)

Structural/offline checks (no LLM):

```powershell
cd legal-workbench
python eval/run_eval.py ..\Melio_team.json --tasks ..\grading\tasks.json -o runs\eval_report.json
```

This reports coverage, refusals, citation/passage presence, duplicates, and empty non-refusals.
It is intentionally small and safe: it does not call models or mutate answer files.
