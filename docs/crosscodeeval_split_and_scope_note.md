# CrossCodeEval split and scope note

Date: 2026-05-06

## Local data structure

The local CrossCodeEval release contains four language folders:

- data/python
- data/java
- data/typescript
- data/csharp

There is no data/cpp folder. Therefore, CrossCodeEval does not provide C++ in the local release; the relevant language is C#.

## Official README observation

The data README states that each language folder contains files corresponding to the setups in the paper. The repository README demonstrates evaluation using line_completion_rg1_unixcoder_cosine_sim.jsonl.

No explicit train / validation / test split is described in the local README files.

## Implication for thesis protocol

The released CrossCodeEval files should be treated as the official benchmark/evaluation files.

Since no explicit validation/test split is provided in the local release, small preliminary subsets such as sample50 should be framed only as pilot/development subsets for:

- pipeline validation
- wall-time calibration
- checking candidate saving
- checking cosine evaluation

Final results should be reported over multiple random task groups sampled from the released benchmark/evaluation file, rather than relying on a single random subset.

## Current planned protocol

Use multiple random groups of 100 tasks from the released benchmark file.

Potential setup:

- Python as the main language
- One additional official CrossCodeEval language, likely C# / Java / TypeScript depending on supervisor feedback
- 7B repeated sampling with realistic best_by_logp selection
- best_by_cosine only as offline oracle upper bound for candidate-set analysis
- Larger model baseline still to be confirmed, because Qwen2.5-Coder-32B may be considered medium-sized
