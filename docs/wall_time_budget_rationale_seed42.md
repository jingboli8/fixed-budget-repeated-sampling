# Wall-time budget rationale — Python sample150 seed42

Date: 2026-05-10

## Purpose

This note records how the fixed generation-only wall-time budget is operationalized for the Python sample150 seed42 experiment.

## Observed generation-only runtimes

For Python sample150 seed42:

- 32B single generation: `GENERATION_ONLY_SECONDS=219.197526`
- 7B repeated sampling with k=7: `GENERATION_ONLY_SECONDS=204.582914`

The 7B repeated-sampling run therefore used:

- `204.582914 / 219.197526 = 0.9333`

or about 93.3% of the 32B single-generation runtime.

The remaining budget is:

- `219.197526 - 204.582914 = 14.614612` seconds

## Why k=7 is kept

Repeated sampling requires an integer number of candidates. Therefore, the wall-time budget cannot be matched continuously.

For k=7, the estimated cost of one full additional candidate round is:

- `204.582914 / 7 = 29.226131` seconds

The remaining budget after k=7 is only 14.614612 seconds, which is not enough to generate an additional full candidate round.

Therefore:

- k=7 is the largest integer repeated-sampling setting that remains under the 32B single-generation time budget.
- k=8 would be expected to exceed the 32B single-generation budget.

## Thesis framing

This experiment should not be described as an exact second-by-second wall-time match.

A more accurate framing is:

"Under a fixed generation-only time budget, repeated sampling uses the largest integer k that does not exceed the larger model's single-generation runtime. Because k is discrete, some unused time budget can remain. In the Python sample150 seed42 group, k=7 is the largest under-budget setting; the remaining time is insufficient for an additional sampling round."

This makes the comparison conservative for the 7B model, because the smaller model is not given more generation time than the 32B baseline.
