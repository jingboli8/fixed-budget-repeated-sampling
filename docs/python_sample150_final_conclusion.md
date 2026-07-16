# Python sample150 final conclusion note

Date: 2026-05-10

## Scope

This note summarizes the Python part of the formal experiment.

The experiment compares:

- `Qwen/Qwen2.5-Coder-7B` with repeated sampling, k = 7
- `Qwen/Qwen2.5-Coder-32B` with single-generation inference

on Python CrossCodeEval `line_completion_rg1_unixcoder_cosine_sim.jsonl` tasks.

Three random sample150 groups were used:

- `data/python/random_sample150_seed42_rg1_unixcoder.jsonl`
- `data/python/random_sample150_seed123_rg1_unixcoder.jsonl`
- `data/python/random_sample150_seed999_rg1_unixcoder.jsonl`

Each group contains 150 tasks sampled without replacement within the group. Different seed groups may overlap.

## Evaluation setup

### 32B single generation

For 32B, each task produces one prediction.

The prediction is evaluated against the ground truth using character n-gram cosine similarity.

Main field:

- `cosine_similarity` in `prediction_cosine_scores.jsonl`

### 7B repeated sampling

For 7B, each task produces 7 candidates.

Two candidate-selection views are recorded:

1. `best_logp_candidate_cosine`

This is the realistic inference-time result.

It means:

- choose the candidate with the highest mean log probability
- then evaluate that selected candidate against the ground truth using cosine similarity

This is the main 7B result used for comparison with 32B.

2. `best_cosine_similarity`

This is the offline oracle upper bound.

It means:

- choose the candidate with the highest cosine similarity to the ground truth

This uses the ground truth for selection, so it is not a deployable inference-time method. It is reported only to estimate the potential quality inside the candidate set.

## Per-seed group-level comparison

| Seed | 32B single time | 32B single cosine | 7B time | 7B logP-selected candidate cosine | 7B oracle-selected candidate cosine | Result |
|---:|---:|---:|---:|---:|---:|---|
| 42 | 219.197526 | 0.284121 | 204.582914 | 0.343263 | 0.394527 | 7B logP-selected wins |
| 123 | 215.554556 | 0.299964 | 205.474008 | 0.361953 | 0.417678 | 7B logP-selected wins |
| 999 | 217.320586 | 0.311815 | 204.390915 | 0.341114 | 0.400018 | 7B logP-selected wins |

At the group-average level, 7B repeated sampling with logP-based candidate selection outperformed 32B single generation in all three Python sample150 groups.

In all three groups, 7B also used less generation-only wall-clock time than 32B.

## Aggregate group-level result

Across the three Python sample150 groups:

- Number of groups: 3
- Total task rows across groups: 450

Timing:

- Mean 32B generation-only time: 217.357556 seconds
- Mean 7B generation-only time: 204.815946 seconds
- Mean 7B/32B time ratio: 0.942355

Cosine similarity:

- Mean 32B single-output cosine: 0.298633
- Mean 7B logP-selected candidate cosine: 0.348777
- Mean 7B oracle-selected candidate cosine: 0.404074

Differences:

- Mean difference, 7B logP-selected minus 32B: +0.050143
- Mean difference, 7B oracle-selected minus 32B: +0.105441
- Mean oracle gain over logP-selected candidate: +0.055298

## Paired task-level comparison

A paired task-level comparison was also performed.

This compares, for each task row:

- 7B logP-selected candidate cosine
- 32B single-output cosine

Aggregate over 450 task rows:

- 7B logP-selected wins over 32B: 193/450
- 7B logP-selected losses against 32B: 169/450
- Ties: 88/450
- 7B logP-selected win rate: 0.428889
- Mean logP-selected minus 32B cosine difference: +0.050143
- Median logP-selected minus 32B cosine difference: 0.000000

This means the group-level average advantage is not uniform across all individual tasks.

7B does not win most individual tasks. Instead, it wins slightly more tasks than it loses, has many ties, and its average advantage is driven by the fact that its positive win margins are larger than its negative loss margins.

Margin analysis:

- Wins: 193
- Losses: 169
- Ties: 88
- Average positive win margin: +0.243756
- Average negative loss margin: -0.144854
- Total positive margin: +47.044867
- Total negative margin: -24.480397
- Net margin: +22.564470
- Mean margin over all tasks: +0.050143
- Max win margin: +0.964912
- Max loss margin: -0.835437

Therefore, the correct interpretation is:

7B repeated sampling outperforms 32B single generation at the group-average level across all three Python groups, but this advantage is not uniformly distributed across every task.

## Oracle candidate-set analysis

The oracle-selected candidate result is higher than the logP-selected result:

- Mean 7B logP-selected candidate cosine: 0.348777
- Mean 7B oracle-selected candidate cosine: 0.404074
- Mean oracle gain: +0.055298

At the task level:

- 7B oracle wins over 32B: 246/450
- 7B oracle losses against 32B: 117/450
- 7B oracle ties with 32B: 87/450
- Oracle win rate: 0.546667
- Mean oracle-minus-32B cosine difference: +0.105441
- Median oracle-minus-32B cosine difference: +0.016455

This indicates that the 7B candidate set often contains better candidates than the one selected by mean log probability. Candidate selection is therefore a limitation and a possible future improvement direction.

## Answer to the research question for Python

For the Python CrossCodeEval sample150 experiments, the answer is yes under the current experimental definition.

Qwen2.5-Coder-7B with repeated sampling k=7 and logP-based candidate selection outperformed Qwen2.5-Coder-32B single generation in mean character n-gram cosine similarity across all three random Python task groups, while using less generation-only wall-clock time.

However, the advantage should be stated carefully:

- The result is positive at the group-average level.
- The result is not a uniform per-task dominance.
- The 7B logP-selected result is the deployable repeated-sampling result.
- The 7B oracle-selected result is only an offline upper bound.
- The wall-time budget is calibrated and conservative: 7B used less generation-only time than 32B on average, not exactly the same time.

## Recommended thesis wording

A careful wording is:

"On Python CrossCodeEval samples, Qwen2.5-Coder-7B with repeated sampling k=7 and logP-based candidate selection achieved higher mean character n-gram cosine similarity than Qwen2.5-Coder-32B single generation across three random sample150 groups, while using less generation-only wall-clock time. However, paired task-level analysis shows that this advantage is not uniform across individual tasks; the median task-level difference is zero, and the mean advantage is driven by a subset of tasks where repeated sampling provides larger gains."

## Remaining work after Python

The Python model-running part is complete.

Remaining work for Python:

- Use the generated summary tables in the thesis Results section.
- Select qualitative examples for analysis.
- Mention the official tree-sitter metric issue as a limitation.
- Clearly distinguish logP-based candidate selection from cosine-based offline evaluation.

The next experimental step is C# sample150 seed42 as a second-language robustness check.
