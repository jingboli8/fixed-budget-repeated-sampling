# Final sanity validation note

This validation re-computed the final 10-group summary values from the actual experiment outputs where possible.

Validated values:
- 32B average cosine from `prediction_cosine_scores.jsonl`
- 7B logP-selected average cosine from `best_logp_candidate_cosine` in `candidate_cosine_summary.jsonl`
- 7B oracle average cosine from `best_cosine_similarity` in `candidate_cosine_summary.jsonl`
- generation-only timing from `run.log`/`.log`/`.out` where available, with fallback to the corresponding thesis result note for early runs where no output log was stored

Total rows checked: 20
PASS: 20
FAIL: 0
Rows using thesis-note fallback for timing: 1

All checked values matched the final summary CSV within tolerance.
This supports that the final statistics are consistent with the actual experiment output files and recorded timing notes.

Generated files:
- `results/final_sanity_validation.csv`
- `thesis_notes/final_sanity_validation_note.md`
