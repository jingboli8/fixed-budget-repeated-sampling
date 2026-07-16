# Random sample150 sampling protocol

## Purpose

These files are used as the formal evaluation task groups for the bachelor thesis experiments.

The goal is to compare:

- Qwen/Qwen2.5-Coder-7B with repeated sampling, k=7, generation length 10
- Qwen/Qwen2.5-Coder-32B with single-generation inference, generation length 10

under approximately matched generation-only wall-clock time.

## Source benchmark files

The samples were drawn from the released CrossCodeEval benchmark files:

- Python: `data/python/line_completion_rg1_unixcoder_cosine_sim.jsonl`
- C#: `data/csharp/line_completion_rg1_unixcoder_cosine_sim.jsonl`

The local release does not provide an explicit train/validation/test split. Therefore, these released files are treated as official benchmark/evaluation files. Small preliminary subsets are used only for pipeline validation and timing calibration, while final results are reported over multiple random task groups sampled from the released benchmark files.

## Source file sizes

Checked with `wc -l`:

- Python: 2665 tasks
- C#: 1768 tasks
- Java: 2139 tasks

C# was selected as the second language because it has more than 150 tasks in the released benchmark file and is one of the official CrossCodeEval languages available in the local release.

## Sampling method

The samples were created using:

`scripts/create_random_samples.py`

Sampling logic:

1. Read all lines from the source `.jsonl` file.
2. Use `random.Random(seed)` for reproducible sampling.
3. Sample 150 task indices without replacement within each group:
   `random.sample(range(n), 150)`
4. Sort sampled indices before writing, so each sample file preserves the original benchmark order.
5. Different seed groups are allowed to overlap, because each group is an independently drawn random task group.

## Formal sample files

Python formal groups:

- `data/python/random_sample150_seed42_rg1_unixcoder.jsonl`
- `data/python/random_sample150_seed123_rg1_unixcoder.jsonl`
- `data/python/random_sample150_seed999_rg1_unixcoder.jsonl`

C# formal group:

- `data/csharp/random_sample150_seed42_rg1_unixcoder.jsonl`

Optional C# group, if time allows:

- `data/csharp/random_sample150_seed123_rg1_unixcoder.jsonl`

## Intended formal runs

For each task group:

1. 7B repeated sampling:
   - model: `Qwen/Qwen2.5-Coder-7B`
   - k = 7
   - `gen_length = 10`
   - `do_sample`
   - `num_return_sequences = 7`
   - script: `scripts/eval_save_candidates_timed.py`

2. 32B single generation:
   - model: `Qwen/Qwen2.5-Coder-32B`
   - single generation
   - `gen_length = 10`
   - script: `scripts/eval_32b_multigpu_timed.py`
   - multi-GPU loading with `device_map="auto"`

## Notes on interpretation

The repeated-sampling setting reports two candidate-selection views:

- `best_by_logp`: candidate with the highest mean log probability. This is the realistic inference-time selection method.
- `best_by_cosine`: candidate with the highest cosine similarity to the ground truth. This uses the ground truth and is therefore an offline oracle upper bound, not a deployable inference-time method.

The main quality metric is character n-gram cosine similarity.

The main cost metric is generation-only wall-clock time.
