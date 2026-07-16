# Reproducing the Experiments

This document explains which parts of the thesis can be reproduced directly from this repository and which parts require external model, dataset, and HPC resources.

## 1. Scope

The repository supports two levels of reproduction:

1. **Analysis reproduction** from the included sampled task groups and aggregated result files.
2. **Full experiment reruns** using CrossCodeEval, Qwen2.5-Coder model weights, and suitable NVIDIA GPU resources.

The complete raw generation-output directories are not included because of their size. Therefore, the included sanity-validation script cannot be rerun exactly without restoring those raw outputs.

## 2. Experimental configuration

- Benchmark: CrossCodeEval cross-file code completion
- Setting: `rg1_unixcoder` with retrieved cross-file context
- Languages: Python and C#
- Models:
  - `Qwen/Qwen2.5-Coder-7B`
  - `Qwen/Qwen2.5-Coder-32B`
- Generation length: 10 tokens
- Maximum sequence length: 2048
- Cross-file context length: 512
- Batch size: 1
- Sample size: 150 tasks per group
- Seeds: 42, 123, 999, 1001, 1002, 1003, 1004, 1005, 1006, 1007
- Repeated samples:
  - Python: `k = 7`
  - C#: `k = 6`
- Hardware used in the thesis:
  - 7B: one NVIDIA A100 GPU
  - 32B: four NVIDIA A100 GPUs
- Quality metric: character 3-gram cosine similarity
- Cost metric: generation-only wall-clock time
- Candidate selection: highest mean generation log-probability
- Additional analysis: best-cosine upper bound

## 3. Installation

Create and activate a Python environment, then install the listed dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows Git Bash:

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
```

Exact package versions from the original HPC environment were not preserved. The compatibility modifications made during the experiments are documented in `docs/PATCH_NOTES.txt`.

The official CrossCodeEval parser-based metric depends on tree-sitter. It was not used as the final thesis metric because the experiment environment produced this compatibility error:

```text
ValueError: Incompatible Language version 15. Must be between 13 and 14.
```

Character n-gram cosine similarity was used for the reported thesis results.

## 4. Python path

The public repository groups scripts by purpose, while the original scripts use local imports. From the repository root, set:

```bash
export PYTHONPATH="$PWD/scripts/generation:$PWD/scripts/evaluation:$PYTHONPATH"
```

On Windows PowerShell:

```powershell
$env:PYTHONPATH="$PWD\scripts\generation;$PWD\scripts\evaluation"
```

## 5. Reproducing the included analysis

The included `results/` files already contain the final seed-level and aggregated values used in the thesis.

Regenerate the thesis comparison plots:

```bash
python scripts/visualization/make_thesis_figures.py
```

Regenerate the seed-level CSV files and figures:

```bash
python scripts/visualization/make_seed_level_figures.py
```

Recompute the final ten-group statistics from the values recorded in the analysis script:

```bash
python scripts/analysis/summarize_10group_results.py
```

This script writes summary files to `results/`. It also writes a Markdown note to a local `thesis_notes/` directory.

The script `validate_10group_results_from_outputs.py` expects the original raw output directories and per-seed thesis notes. Those large raw directories are not included in this repository, so the exact sanity-validation pass cannot be rerun from the public repository alone. Its final checked output is preserved in:

- `results/final_sanity_validation.csv`
- `docs/final_sanity_validation_note.md`

## 6. Recreating sampled task groups

The final sampled task groups are already included under:

```text
data/python/
data/csharp/
```

To recreate them from the complete CrossCodeEval language files, place the corresponding source file at:

```text
data/<language>/line_completion_rg1_unixcoder_cosine_sim.jsonl
```

Then run, for example:

```bash
python scripts/analysis/create_random_samples.py \
  --language python \
  --seed 42 \
  --sample_size 150
```

Repeat for all ten seeds and for both languages.

## 7. Running the 32B single-generation baseline

The formal 32B runs used:

```text
scripts/generation/eval_32b_multigpu_timed.py
```

Template command:

```bash
python scripts/generation/eval_32b_multigpu_timed.py \
  --language python \
  --model_name_or_path Qwen/Qwen2.5-Coder-32B \
  --model_type codelm_cfc \
  --prompt_file data/python/random_sample150_seed42_rg1_unixcoder.jsonl \
  --gen_length 10 \
  --max_seq_length 2048 \
  --cfc_seq_length 512 \
  --batch_size 1 \
  --num_return_sequences 1 \
  --seed 42 \
  --dtype bf16 \
  --output_dir output_qwen32b_python_random_sample150_seed42_single_len10_timed
```

The thesis used four NVIDIA A100 GPUs for the 32B model. GPU allocation and multi-GPU launching depend on the local HPC scheduler and environment.

## 8. Running 7B repeated sampling

The formal repeated-sampling runs used:

```text
scripts/generation/eval_save_candidates_timed.py
```

Python template with `k = 7`:

```bash
python scripts/generation/eval_save_candidates_timed.py \
  --language python \
  --model_name_or_path Qwen/Qwen2.5-Coder-7B \
  --model_type codelm_cfc \
  --prompt_file data/python/random_sample150_seed42_rg1_unixcoder.jsonl \
  --gen_length 10 \
  --max_seq_length 2048 \
  --cfc_seq_length 512 \
  --batch_size 1 \
  --temperature 0.2 \
  --top_p 0.95 \
  --do_sample \
  --num_return_sequences 7 \
  --seed 42 \
  --dtype bf16 \
  --output_dir output_qwen7b_python_random_sample150_seed42_sampling7_len10_save_candidates_timed
```

For C#, use the C# prompt file and set:

```text
--language csharp
--num_return_sequences 6
```

The thesis used one NVIDIA A100 GPU for the 7B runs.

## 9. Cosine evaluation

Compute cosine similarity for a 32B prediction file:

```bash
python scripts/evaluation/compute_prediction_cosine.py \
  --prompt_file data/python/random_sample150_seed42_rg1_unixcoder.jsonl \
  --prediction_file <32B-output-directory>/prediction.jsonl \
  --output_file <32B-output-directory>/prediction_cosine.jsonl \
  --ngram 3
```

Compute cosine similarity for all saved 7B candidates:

```bash
python scripts/evaluation/compute_candidate_cosine.py \
  --prompt_file data/python/random_sample150_seed42_rg1_unixcoder.jsonl \
  --candidates_file <7B-output-directory>/candidates.jsonl \
  --output_file <7B-output-directory>/candidate_cosine.jsonl \
  --ngram 3
```

Candidate summaries and logP-based selection can then be produced with:

```bash
python scripts/evaluation/summarize_candidate_cosine.py --help
```

Use the output paths generated by the repeated-sampling run.

## 10. Important limitations

- Model weights and the full original CrossCodeEval release are not distributed here.
- Full raw model outputs are omitted because of storage size.
- Exact original dependency versions were not preserved.
- Runtime values depend on GPU type, allocation, software stack, and HPC load.
- The official parser-based CrossCodeEval metric was not used in the reported analysis.
- Character n-gram cosine similarity is a textual similarity proxy, not a direct measure of functional correctness.

For the experiment history, calibration rationale, compatibility changes, and final checks, see `docs/`.

## Public-release redaction

One embedded Hugging Face access token found in a sampled upstream repository snippet was replaced with `hf_REDACTED` before public release. This redaction does not affect the task ground truth, metadata, sampling protocol, or reported experimental results.
