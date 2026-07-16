# Experiment Log

## [DATE TIME]
### Goal
-

### Code / file state
- Repo: `~/sandbox/cceval`
- Venv: `~/experiments/cceval_env`
- HF cache: `~/sandbox/hf_cache`
- Eval script state:
-

### Command
```bash
...
Output directory
...
Result
Inference status:
prediction.jsonl written:
Number of predictions:
Metric status:
Error message (if any):
Qualitative observation
Interpretation
Next step

## 1）7B single, len10

```md
## [2026-04-22 13:03]
### Goal
- Test whether `Qwen/Qwen2.5-Coder-7B` can be integrated into the existing CrossCodeEval inference pipeline.
- Run a minimal benchmark single-generation test on sample5.

### Code / file state
- Repo: `~/sandbox/cceval`
- Venv: `~/experiments/cceval_env`
- Eval script state: patched `eval.py` already supports `max_new_tokens=args.gen_length`

### Command
```bash
python scripts/eval.py \
  --language python \
  --model_name_or_path Qwen/Qwen2.5-Coder-7B \
  --model_type codelm_cfc \
  --prompt_file data/python/sample5_rg1_unixcoder.jsonl \
  --gen_length 10 \
  --max_seq_length 2048 \
  --cfc_seq_length 512 \
  --batch_size 1 \
  --output_dir output_qwen7b_base_sample5_single_len10 \
  --dtype bf16

Output directory
output_qwen7b_base_sample5_single_len10
Result
Inference status: success
prediction.jsonl written: yes
Number of predictions: 5
Metric status: failed at official metric stage
Error message: ValueError: Incompatible Language version 15. Must be between 13 and 14
Qualitative observation
Output style is short and continuation-like.
The 7B base model behaves like code completion rather than explanatory text.
Interpretation
Qwen/Qwen2.5-Coder-7B can be integrated into the current CrossCodeEval pipeline.
The remaining blocker is evaluation, not inference.
Next step
Run repeated sampling on the same sample5 setting.

---

## 2）7B repeated, len10

```md
## [2026-04-22 13:18]
### Goal
- Test repeated sampling on `Qwen/Qwen2.5-Coder-7B` under the same sample5 setting.
- Compare final outputs with single-generation.

### Code / file state
- Eval script state: repeated sampling support enabled with `--do_sample` and `--num_return_sequences`

### Command
```bash
python scripts/eval.py \
  --language python \
  --model_name_or_path Qwen/Qwen2.5-Coder-7B \
  --model_type codelm_cfc \
  --prompt_file data/python/sample5_rg1_unixcoder.jsonl \
  --gen_length 10 \
  --max_seq_length 2048 \
  --cfc_seq_length 512 \
  --batch_size 1 \
  --output_dir output_qwen7b_base_sample5_sampling5_len10 \
  --dtype bf16 \
  --do_sample \
  --num_return_sequences 5

Output directory
output_qwen7b_base_sample5_sampling5_len10
Result
Inference status: success
prediction.jsonl written: yes
Number of predictions: 5
Metric status: failed at official metric stage
Error message: ValueError: Incompatible Language version 15. Must be between 13 and 14
Qualitative observation
Final prediction.jsonl is identical to the 7B single-generation output at gen_length=10.
Interpretation
Repeated sampling does not produce different final selected predictions on the current tiny prototype.
Next step
Verify whether repeated sampling is actually generating multiple distinct candidates internally.


---

## 3）debug 版 repeated candidate 检查

```md
## [2026-04-22 13:38]
### Goal
- Check whether repeated sampling actually generates multiple distinct candidates internally.

### Code / file state
- Added temporary debug print inside `eval.py` repeated-sampling branch.
- Saved debug version later as `scripts/eval_debug_repeated_candidates.py`.

### Command
- Re-ran the same 7B repeated command with temporary debug printing enabled.

### Output directory
- `output_qwen7b_base_sample5_sampling5_len10`

### Result
- Debug output showed that, for some tasks, multiple distinct candidates were generated.
- For some other tasks, all 5 candidates were identical.
- Final selected prediction was chosen by highest `mean_logp`.

### Qualitative observation
- Example: some tasks had 2–3 distinct continuations among the 5 samples.
- Example: other tasks had all candidates identical with score 0.0.

### Interpretation
- Repeated sampling is functioning correctly at the candidate-generation level.
- Identical final outputs do not mean sampling failed.
- Under the current setting, final mean-log-probability selection often collapses back to the same output as single generation.

### Next step
- Restore `eval.py` to a clean version.
- Test whether a longer generation length makes repeated outputs more informative.

## [2026-04-22 14:09]
### Goal
- Perform a minimal sensitivity check by increasing generation length from 10 to 20.
- Test whether longer continuation length gives repeated sampling more room to diverge.

### Code / file state
- Saved debug version as `scripts/eval_debug_repeated_candidates.py`
- Restored clean version of `eval.py`
- Saved restored version as `scripts/eval_clean_after_debug.py`

### Command
```bash
python scripts/eval.py \
  --language python \
  --model_name_or_path Qwen/Qwen2.5-Coder-7B \
  --model_type codelm_cfc \
  --prompt_file data/python/sample5_rg1_unixcoder.jsonl \
  --gen_length 20 \
  --max_seq_length 2048 \
  --cfc_seq_length 512 \
  --batch_size 1 \
  --output_dir output_qwen7b_base_sample5_sampling5_len20 \
  --dtype bf16 \
  --do_sample \
  --num_return_sequences 5

Output directory
output_qwen7b_base_sample5_sampling5_len20
Result
Inference status: success
prediction.jsonl written: yes
Number of predictions: 5
Metric status: failed at official metric stage
Error message: ValueError: Incompatible Language version 15. Must be between 13 and 14
Qualitative observation
Outputs are noticeably longer and more elaborated than in gen_length=10.
Examples include continued code statements such as next_token = ..., generator.end_beam_search(), config.alpha, config.theta, temperature = 0.0, and top_p.
Interpretation
Very short generation length may suppress visible differences in repeated sampling.
A longer generation length appears to give the model more room to produce extended continuations.
A direct comparison with 7B single, gen_length=20 is still needed.
Next step
Run Qwen/Qwen2.5-Coder-7B single-generation with gen_length=20 for direct comparison.


# 4) New experiment result: 7B single vs repeated at gen_length=20
Setup
Model: Qwen/Qwen2.5-Coder-7B
Benchmark: CrossCodeEval
Task file: data/python/sample5_rg1_unixcoder.jsonl
Mode A: single-generation
Mode B: repeated sampling (num_return_sequences=5)
Generation length: 20
Result
Both runs successfully completed inference and wrote prediction.jsonl
Official metric still failed because of the same tree-sitter incompatibility
Unlike the gen_length=10 case, the final outputs for single and repeated are not fully identical
diff shows at least one task (project_cc_python/74) where repeated sampling produced a different final prediction from single-generation
Interpretation
This suggests that generation length affects whether repeated sampling differences become visible at the final-output level
Under very short generation settings (gen_length=10), repeated sampling may collapse back to the same final output as single-generation
With a longer generation window (gen_length=20), repeated sampling begins to produce diverging final outputs, at least for some tasks
Caution
The current sample size is still only 5
Therefore this is a sensitivity observation, not yet a strong thesis conclusion


## [2026-04-22 14:31]
### Goal
- Check whether increasing generation length from 10 to 20 also makes repeated-sampling outputs more informative for the 1.5B base model.

### Code / file state
- Eval script: clean restored version
- Model: `Qwen/Qwen2.5-Coder-1.5B`

### Command
```bash
python scripts/eval.py \
  --language python \
  --model_name_or_path Qwen/Qwen2.5-Coder-1.5B \
  --model_type codelm_cfc \
  --prompt_file data/python/sample5_rg1_unixcoder.jsonl \
  --gen_length 20 \
  --max_seq_length 2048 \
  --cfc_seq_length 512 \
  --batch_size 1 \
  --output_dir output_qwen15b_base_sample5_sampling5_len20 \
  --dtype bf16 \
  --do_sample \
  --num_return_sequences 5

Output directory
output_qwen15b_base_sample5_sampling5_len20
Result
Inference status: success
prediction.jsonl written: yes
Number of predictions: 5
Metric status: failed at official metric stage
Error message: ValueError: Incompatible Language version 15. Must be between 13 and 14
Qualitative observation
Outputs are longer and more elaborated than in the gen_length=10 setting.
Interpretation
Increasing generation length also changes repeated-sampling behavior for the 1.5B base model.
Next step
Run the matching 1.5B single-generation setting with gen_length=20 and compare.


---

## 6）1.5B single, len20 + diff

```md
## [2026-04-22 14:32]
### Goal
- Directly compare 1.5B single-generation and repeated sampling under the same `gen_length=20` setting.

### Code / file state
- Eval script: clean restored version
- Model: `Qwen/Qwen2.5-Coder-1.5B`

### Command
```bash
python scripts/eval.py \
  --language python \
  --model_name_or_path Qwen/Qwen2.5-Coder-1.5B \
  --model_type codelm_cfc \
  --prompt_file data/python/sample5_rg1_unixcoder.jsonl \
  --gen_length 20 \
  --max_seq_length 2048 \
  --cfc_seq_length 512 \
  --batch_size 1 \
  --output_dir output_qwen15b_base_sample5_single_len20 \
  --dtype bf16

Output directory
output_qwen15b_base_sample5_single_len20
Result
Inference status: success
prediction.jsonl written: yes
Number of predictions: 5
Metric status: failed at official metric stage
Error message: ValueError: Incompatible Language version 15. Must be between 13 and 14
Comparison with repeated sampling
diff shows that final outputs are no longer identical between single-generation and repeated sampling at gen_length=20
At least task 74 and task 56 differ
Interpretation
For the 1.5B base model, repeated sampling begins to diverge from single-generation when generation length is increased from 10 to 20.
Next step
Update global conclusion: generation length is an important sensitivity factor for both 1.5B and 7B.


## [2026-04-22 14:40–14:43]
### Goal
- Test whether the divergence between single-generation and repeated sampling persists when scaling from sample5 to sample20 for Qwen2.5-Coder-7B.

### Code / file state
- Eval script: clean restored version
- Language: Python
- Model: `Qwen/Qwen2.5-Coder-7B`
- Prompt file: `data/python/sample20_rg1_unixcoder.jsonl`
- Generation length: `20`

### Commands
```bash
python scripts/eval.py \
  --language python \
  --model_name_or_path Qwen/Qwen2.5-Coder-7B \
  --model_type codelm_cfc \
  --prompt_file data/python/sample20_rg1_unixcoder.jsonl \
  --gen_length 20 \
  --max_seq_length 2048 \
  --cfc_seq_length 512 \
  --batch_size 1 \
  --output_dir output_qwen7b_base_sample20_single_len20 \
  --dtype bf16

python scripts/eval.py \
  --language python \
  --model_name_or_path Qwen/Qwen2.5-Coder-7B \
  --model_type codelm_cfc \
  --prompt_file data/python/sample20_rg1_unixcoder.jsonl \
  --gen_length 20 \
  --max_seq_length 2048 \
  --cfc_seq_length 512 \
  --batch_size 1 \
  --output_dir output_qwen7b_base_sample20_sampling5_len20 \
  --dtype bf16 \
  --do_sample \
  --num_return_sequences 5

Output directories
output_qwen7b_base_sample20_single_len20
output_qwen7b_base_sample20_sampling5_len20
Result
Inference status: success for both runs
prediction.jsonl written: yes
Number of predictions: 20 in both runs
Metric status: failed at official metric stage
Error message: ValueError: Incompatible Language version 15. Must be between 13 and 14
Comparison
diff shows 3 differing predictions out of 20 between single-generation and repeated sampling
Interpretation
The divergence observed at gen_length=20 is not limited to sample5
It persists when scaling to sample20 for Qwen2.5-Coder-7B
This supports the interpretation that generation length is an important sensitivity factor
Next step
Save diff results and back up sample20 outputs
Optionally test whether the same pattern appears for 1.5B on sample20

## [2026-04-22 14:51–14:56]
### Goal
- Test whether the divergence between single-generation and repeated sampling persists when scaling from sample20 to sample50 for Qwen2.5-Coder-7B.

### Code / file state
- Eval script: clean restored version
- Language: Python
- Model: `Qwen/Qwen2.5-Coder-7B`
- Prompt file: `data/python/sample50_rg1_unixcoder.jsonl`
- Generation length: `20`

### Commands
```bash
python scripts/eval.py \
  --language python \
  --model_name_or_path Qwen/Qwen2.5-Coder-7B \
  --model_type codelm_cfc \
  --prompt_file data/python/sample50_rg1_unixcoder.jsonl \
  --gen_length 20 \
  --max_seq_length 2048 \
  --cfc_seq_length 512 \
  --batch_size 1 \
  --output_dir output_qwen7b_base_sample50_single_len20 \
  --dtype bf16

python scripts/eval.py \
  --language python \
  --model_name_or_path Qwen/Qwen2.5-Coder-7B \
  --model_type codelm_cfc \
  --prompt_file data/python/sample50_rg1_unixcoder.jsonl \
  --gen_length 20 \
  --max_seq_length 2048 \
  --cfc_seq_length 512 \
  --batch_size 1 \
  --output_dir output_qwen7b_base_sample50_sampling5_len20 \
  --dtype bf16 \
  --do_sample \
  --num_return_sequences 5

Output directories
output_qwen7b_base_sample50_single_len20
output_qwen7b_base_sample50_sampling5_len20
Result
Inference status: success for both runs
prediction.jsonl written: yes
Number of predictions: 50 in both runs
Metric status: failed at official metric stage
Error message: ValueError: Incompatible Language version 15. Must be between 13 and 14
Comparison
diff shows 11 differing predictions out of 50 between single-generation and repeated sampling
Interpretation
The divergence between single-generation and repeated sampling persists at sample50
Therefore, the effect is not limited to the tiny sample5 or the intermediate sample20 subset
Current strongest interpretation: generation length is an important sensitivity factor for whether repeated-sampling differences become visible
Next step
Save sample50 outputs and diff files
Summarize these preliminary findings for meeting/slides














```md
# Current global findings

- CrossCodeEval inference pipeline works for Qwen2.5-Coder 1.5B and 7B base models.
- Instruct-style outputs are less suitable for precise completion than base-model outputs.
- Repeated sampling has been verified to generate multiple candidates internally.
- Identical final outputs do not imply that sampling failed.
- Under sample5 and gen_length=10, final selected predictions for single and repeated sampling are identical for both 1.5B and 7B.
- The main current blocker is the official metric pipeline (tree-sitter version mismatch).
- Raw exact match should only be treated as a strict sanity check.
- Similarity-based metrics (e.g. cosine-style semantic similarity) remain a promising fallback/complementary direction.

## 2026-04-28 - Save all repeated-sampling candidates

Goal:
Modify the CrossCodeEval inference pipeline so that repeated sampling no longer only keeps the final mean-logp-selected prediction, but also saves all generated candidates for each task.

Script:
scripts/eval_save_candidates.py

Test setting:
- Model: Qwen/Qwen2.5-Coder-7B
- Task file: data/python/sample5_rg1_unixcoder.jsonl
- gen_length: 10
- num_return_sequences: 5
- output_dir: output_qwen7b_sample5_sampling5_len10_save_candidates_test

Result:
- prediction.jsonl was generated as before.
- all_candidates.jsonl was successfully generated.
- Each task stores 5 sampled candidates with candidate_id, pred, and mean_logp.
- The official tree-sitter metric still fails with:
  ValueError: Incompatible Language version 15. Must be between 13 and 14

Interpretation:
This is a successful transition from final-prediction-only evaluation to candidate-level repeated-sampling analysis. It enables the next thesis step: computing cosine similarity between each candidate and the groundtruth completion, and defining best-of-k as an offline oracle-style evaluation.


## 2026-04-28 - Candidate-level cosine similarity test

Goal:
Compute cosine similarity between every repeated-sampling candidate and the groundtruth completion.

Script:
scripts/compute_candidate_cosine.py

Input:
- Prompt file: data/python/sample5_rg1_unixcoder.jsonl
- Candidates file: output_qwen7b_sample5_sampling5_len10_save_candidates_test/all_candidates.jsonl

Output:
- output_qwen7b_sample5_sampling5_len10_save_candidates_test/candidate_cosine_scores.jsonl

Result:
- 25 candidate-level rows were generated.
- This matches 5 tasks × 5 candidates.
- Each row includes task_id, candidate_id, prediction, groundtruth, mean_logp, cosine_similarity, and is_best_by_cosine.

Important observation:
For at least one task, the candidate with the best cosine similarity was not the same as the candidate with the highest mean_logp. This suggests that model-internal likelihood selection and groundtruth-based similarity selection may prefer different candidates.

Interpretation:
This supports the thesis direction of analyzing repeated-sampling candidates at the candidate level, instead of only evaluating the final mean-logp-selected prediction.
The cosine-based best-of-k result should be interpreted as offline oracle-style evaluation, not as a realistic inference-time selection method, because groundtruth is unavailable during real inference.


## 2026-04-28 - Candidate-level cosine summary

Goal:
Summarize candidate-level cosine results at the task level.

Script:
scripts/summarize_candidate_cosine.py

Input:
output_qwen7b_sample5_sampling5_len10_save_candidates_test/candidate_cosine_scores.jsonl

Output:
output_qwen7b_sample5_sampling5_len10_save_candidates_test/candidate_cosine_summary.jsonl

Result:
- 5 task-level rows were generated.
- Same best candidate by mean_logp and cosine: 3/5.
- Different best candidate by mean_logp and cosine: 2/5.
- Average cosine gain of best-of-k over mean-logp-selected candidate: 0.026505.

Interpretation:
This provides preliminary evidence that the model-internal mean_logp selection does not always select the candidate closest to the groundtruth under cosine similarity. Therefore, repeated sampling should be analyzed at the candidate level. The cosine best-of-k result should be treated as an offline oracle-style upper-bound evaluation, not as a deployable inference-time selection strategy.


## 2026-04-28 - Candidate-level cosine summary (sample20)

Goal:
Evaluate whether the discrepancy between mean_logp-based selection and cosine-based best-of-k persists on a larger subset (sample20).

Setting:
- Model: Qwen/Qwen2.5-Coder-7B
- num_return_sequences: 5
- gen_length: 10
- Task file: data/python/sample20_rg1_unixcoder.jsonl

Results:
- Same best candidate: 11/20
- Different best candidate: 9/20
- Average cosine gain (best-of-k vs logp-selected): 0.081979

Interpretation:
The discrepancy between model-internal likelihood-based selection and cosine similarity-based selection persists at a larger scale. Approximately 45% of tasks exhibit different best candidates. The observed average cosine gain is substantially higher than in the sample5 setting, suggesting that the benefit of repeated sampling becomes more evident when evaluated over a larger task set.

This further supports the use of candidate-level analysis and best-of-k as an offline oracle-style evaluation for repeated sampling.


## 2026-04-28 - Candidate-level cosine summary (sample50, gen_length=10)

Goal:
Evaluate candidate-level repeated-sampling behavior on a larger subset using Qwen2.5-Coder-7B.

Setting:
- Model: Qwen/Qwen2.5-Coder-7B
- Task file: data/python/sample50_rg1_unixcoder.jsonl
- num_return_sequences: 5
- gen_length: 10

Output directory:
output_qwen7b_sample50_sampling5_len10_save_candidates

Results:
- Same best candidate: 30/50
- Different best candidate: 20/50
- Average cosine gain (best-of-k vs logp-selected): 0.062153

Interpretation:
The discrepancy between model-internal mean_logp selection and cosine-based oracle selection remains stable at sample50. Around 40% of tasks have different best candidates, suggesting that likelihood-based selection often fails to identify the candidate closest to the groundtruth.

## 2026-04-28 - Candidate-level cosine summary (sample50, gen_length=20)

Goal:
Evaluate whether longer generation length changes the discrepancy between mean_logp-based selection and cosine-based best-of-k selection.

Setting:
- Model: Qwen/Qwen2.5-Coder-7B
- Task file: data/python/sample50_rg1_unixcoder.jsonl
- num_return_sequences: 5
- gen_length: 20

Output directory:
output_qwen7b_sample50_sampling5_len20_save_candidates

Results:
- Same best candidate: 20/50
- Different best candidate: 30/50
- Average cosine gain (best-of-k vs logp-selected): 0.038379

Interpretation:
With gen_length=20, the disagreement rate increases to 60%, compared with 40% for gen_length=10 on sample50. This suggests that longer generations create a larger or more divergent candidate space. However, the average cosine gain does not increase, which indicates that more diversity does not necessarily translate into proportionally better candidates.

Overall interpretation:
Small-model repeated sampling often creates a candidate set where the oracle-best candidate differs from the model-selected candidate. This supports analyzing repeated sampling at the candidate level and reporting both realistic mean_logp-selected performance and offline oracle best-of-k performance in the later fixed wall-time comparison with a larger model.


## 2026-05-04 - Created clean small-model candidate-level summary

Created a clean thesis note summarizing the current small-model repeated sampling candidate-level results.

File:
- thesis_notes/small_repeated_candidate_summary.md

Purpose:
- summarize candidate-level repeated sampling analysis
- define mean_logp, best_by_logp, cosine similarity, best_by_cosine, different best candidate, and average cosine gain
- record small-model Qwen2.5-Coder-7B candidate-level results
- clarify how these results connect to the later fixed wall-time comparison with a large model

Key conclusion:
Repeated sampling often creates a candidate set where better outputs exist, but likelihood-based mean_logp selection does not reliably identify them. Therefore, later thesis comparison should report both realistic small repeated best_by_logp performance and offline oracle best_by_cosine upper-bound performance.

## 2026-05-04 - Created fixed wall-time comparison plan

Created a clean thesis planning note for the next experimental phase.

File:
- thesis_notes/fixed_walltime_comparison_plan.md

Purpose:
- define how large-model single generation should be compared with small-model repeated sampling
- clarify fixed wall-time measurement
- separate realistic best_by_logp selection from offline oracle best_by_cosine evaluation
- identify Qwen/Qwen2.5-Coder-14B as the recommended first large-model candidate
- postpone Qwen/Qwen2.5-Coder-32B until the 14B pipeline and runtime measurement are validated

Key decision:
The next large-model experiment should start with Qwen/Qwen2.5-Coder-14B base on sample50 single generation, rather than jumping directly to 32B. The comparison should include wall-clock generation time and quality for large single, small repeated best_by_logp, and small repeated best_by_cosine.

## 2026-05-04 - Qwen2.5-Coder-32B sample5 single-generation smoke test

Goal:
Test whether the intended large model, Qwen/Qwen2.5-Coder-32B, can be loaded and run on Snellius using multiple A100 GPUs.

Setting:
- Model: Qwen/Qwen2.5-Coder-32B
- Script: scripts/eval_32b_multigpu.py
- Modification: copied from scripts/eval.py and added device_map="auto" to AutoModelForCausalLM.from_pretrained for multi-GPU loading
- GPU allocation: 4 x NVIDIA A100-SXM4-40GB
- Task file: data/python/sample5_rg1_unixcoder.jsonl
- Number of tasks: 5
- Generation mode: single generation
- num_return_sequences: 1
- do_sample: false / not enabled
- gen_length: 10
- max_seq_length: 2048
- cfc_seq_length: 512
- batch_size: 1
- dtype: bf16
- Output directory: output_qwen32b_sample5_single_len10_runtime_test

Runtime:
- Start time: 2026-05-04 14:04:11 CEST
- End time: 2026-05-04 14:06:17 CEST
- /usr/bin/time real: 125.80 seconds
- Elapsed seconds: 126

Result:
- Model download completed successfully.
- Model checkpoint shards loaded successfully.
- Inference completed successfully for 5/5 tasks.
- prediction.jsonl was generated with 5 rows.
- Official metric failed due to the known tree-sitter version issue:
  ValueError: Incompatible Language version 15. Must be between 13 and 14

Interpretation:
This confirms that Qwen2.5-Coder-32B can be used as the intended large-model baseline on Snellius when loaded across 4 A100 40GB GPUs using device_map="auto". The metric failure is unrelated to model inference and matches the previously observed official metric blocker.

Important runtime note:
The recorded 126 seconds include first-time model download, checkpoint loading, and inference. Therefore, this smoke-test runtime should not be used as the final generation-only wall-time comparison. A later run should record generation-only or at least cached-run wall-clock time.

## 2026-05-04 - Created fixed random sample50 task subset

Goal:
Create a fixed random subset of Python CrossCodeEval tasks for the main model comparison.

Source file:
- data/python/line_completion_rg1_unixcoder_cosine_sim.jsonl

Source task count:
- 2665 Python line-completion tasks

Output file:
- data/python/random_sample50_seed42_rg1_unixcoder.jsonl

Sampling method:
- Randomly sampled 50 task indices using seed 42
- Saved the selected tasks in sorted original-file order for reproducibility and readability
- This subset is not the first 50 tasks of the full file

Purpose:
Use the same fixed random task subset for both:
- Qwen2.5-Coder-32B single generation
- Qwen2.5-Coder-7B repeated sampling

This avoids relying on prefix subsets for the main comparison.

## 2026-05-04 - Qwen2.5-Coder-32B random_sample50 single-generation timed run

Goal:
Run the intended large-model baseline on the fixed random sample50 task subset and record generation-only wall-clock time.

Setting:
- Model: Qwen/Qwen2.5-Coder-32B
- Script: scripts/eval_32b_multigpu_timed.py
- Model loading: device_map="auto"
- GPU allocation: 4 x NVIDIA A100-SXM4-40GB
- Task file: data/python/random_sample50_seed42_rg1_unixcoder.jsonl
- Number of tasks: 50
- Generation mode: single generation
- num_return_sequences: 1
- do_sample: false / not enabled
- gen_length: 10
- max_seq_length: 2048
- cfc_seq_length: 512
- batch_size: 1
- dtype: bf16
- Output directory: output_qwen32b_random_sample50_seed42_single_len10_timed

Runtime:
- Start time: 2026-05-04 14:37:03 CEST
- End time: 2026-05-04 14:38:56 CEST
- /usr/bin/time real: 112.81 seconds
- Elapsed seconds: 113
- Generation-only seconds: 69.515207
- Generation seconds per task: 1.390304
- Generation seconds per candidate: 1.390304

Result:
- Inference completed successfully for 50/50 tasks.
- prediction.jsonl was generated with 50 rows.
- Official metric failed due to the known tree-sitter version issue:
  ValueError: Incompatible Language version 15. Must be between 13 and 14

Interpretation:
This provides the first large-model single-generation baseline on the fixed random sample50 subset. The generation-only wall-clock time is 69.515207 seconds for 50 tasks, or approximately 1.390304 seconds per task. This timing will be used as the initial wall-time reference when comparing against Qwen2.5-Coder-7B repeated sampling on the same fixed random subset.

## 2026-05-04 - Qwen2.5-Coder-32B random_sample50 len10 cosine distribution check

Goal:
Inspect the low cosine scores from the 32B single-generation len10 run and verify whether the minimum score of 0.0 is explainable.

Files:
- Cosine score file: output_qwen32b_random_sample50_seed42_single_len10_timed/prediction_cosine_scores.jsonl

Summary:
- Total rows: 50
- Empty predictions: 7
- Zero cosine rows: 16
- Average prediction length in characters: 35.48
- Average groundtruth length in characters: 37.02

Score distribution:
- == 0.0: 16
- (0.0, 0.1]: 8
- (0.1, 0.3]: 12
- (0.3, 0.5]: 8
- (0.5, 0.7]: 5
- (0.7, 1.0]: 1

Interpretation:
The minimum cosine similarity of 0.0 is explainable because several predictions are empty and several others have no overlapping character 3-grams with the groundtruth. The alignment between predictions and groundtruth was already verified as correct. Therefore, the low minimum score does not indicate a task-id alignment bug. However, the len10 setting may be too restrictive for some completions, so a gen_length=20 run should be tested.

## 2026-05-04 - Qwen2.5-Coder-32B random_sample50 single-generation len20 timed run and cosine check

Goal:
Test whether increasing generation length from 10 to 20 improves the large-model single-generation baseline on the fixed random sample50 subset.

Setting:
- Model: Qwen/Qwen2.5-Coder-32B
- Script: scripts/eval_32b_multigpu_timed.py
- Model loading: device_map="auto"
- GPU allocation: 4 x NVIDIA A100-SXM4-40GB
- Task file: data/python/random_sample50_seed42_rg1_unixcoder.jsonl
- Number of tasks: 50
- Generation mode: single generation
- num_return_sequences: 1
- do_sample: false / not enabled
- gen_length: 20
- max_seq_length: 2048
- cfc_seq_length: 512
- batch_size: 1
- dtype: bf16
- Output directory: output_qwen32b_random_sample50_seed42_single_len20_timed

Runtime:
- Generation-only seconds: approximately 111.6 seconds
- Generation seconds per task: approximately 2.23 seconds
- /usr/bin/time real: approximately 154 seconds for the cached run

Cosine evaluation:
- Matched predictions: 50
- Average cosine similarity: 0.197257
- Min cosine similarity: 0.000000
- Max cosine similarity: 0.662589
- Empty predictions: 7
- Zero cosine rows: 12
- Average prediction length in characters: 69.64
- Average groundtruth length in characters: 37.02

Score distribution:
- == 0.0: 12
- (0.0, 0.1]: 9
- (0.1, 0.3]: 15
- (0.3, 0.5]: 10
- (0.5, 0.7]: 4
- (0.7, 1.0]: 0

Comparison with len10:
- len10 average cosine similarity: 0.205380
- len10 generation-only seconds: 69.515207
- len20 average cosine similarity: 0.197257
- len20 generation-only seconds: approximately 111.6

Interpretation:
Increasing gen_length from 10 to 20 did not improve the 32B single-generation baseline under the current character n-gram cosine evaluation. The len20 outputs were substantially longer on average than the groundtruth completions, suggesting that longer generation can introduce extra text/noise rather than more accurate completions. For the current fixed random sample50 comparison, gen_length=10 is the stronger and more efficient large-model baseline.

## 2026-05-04 - Qwen2.5-Coder-32B random_sample50 len10 runtime repeat check

Goal:
Repeat the 32B single-generation len10 timed run to verify that the generation-only runtime measurement is stable.

Setting:
- Model: Qwen/Qwen2.5-Coder-32B
- Task file: data/python/random_sample50_seed42_rg1_unixcoder.jsonl
- Number of tasks: 50
- Generation mode: single generation
- gen_length: 10
- Output directory: output_qwen32b_random_sample50_seed42_single_len10_timed_repeat

Runtime repeat result:
- /usr/bin/time real: 112.84 seconds
- Outer elapsed seconds: 112
- Generation-only seconds: 69.450934
- Generation seconds per task: 1.389019
- Generation seconds per candidate: 1.389019

Comparison with previous len10 timed run:
- Previous generation-only seconds: 69.515207
- Repeat generation-only seconds: 69.450934
- Difference: approximately 0.064 seconds

Interpretation:
The 32B len10 generation-only runtime is stable across repeated cached runs. For the fixed wall-time comparison, the 32B single-generation len10 baseline can be treated as approximately 69.5 seconds for 50 tasks, or approximately 1.39 seconds per task.

## 2026-05-04 - GPU allocation ended due to Slurm time limit

Event:
The interactive GPU allocation on gcn17 ended automatically due to the requested Slurm time limit.

Slurm message:
- STEP 22454991.0 ON gcn17 CANCELLED AT 2026-05-04T15:20:33 DUE TO TIME LIMIT
- srun: Job step aborted
- srun: task 0: Killed

Context:
The allocation was requested with:
- srun --partition=gpu_a100 --gpus=4 --time=02:00:00 --pty bash

Status:
The completed 32B experiments before the time limit were saved to disk, including:
- output_qwen32b_random_sample50_seed42_single_len10_timed
- output_qwen32b_random_sample50_seed42_single_len10_timed_repeat
- output_qwen32b_random_sample50_seed42_single_len20_timed
- data/python/random_sample50_seed42_rg1_unixcoder.jsonl
- scripts/eval_32b_multigpu.py
- scripts/eval_32b_multigpu_timed.py
- scripts/compute_prediction_cosine.py

Next step:
Re-request GPU resources later to run the 7B repeated sampling experiments on the same fixed random_sample50 subset.

## 2026-05-04 - Qwen2.5-Coder-7B repeated sampling on random_sample50 with k=5, k=6, and k=7

Goal:
Run the small-model repeated-sampling conditions on the same fixed random sample50 subset used by the 32B large-model baseline, and identify a repeated-sampling setting with approximately matched generation-only wall-time.

Shared setting:
- Model: Qwen/Qwen2.5-Coder-7B
- Script: scripts/eval_save_candidates_timed.py
- Task file: data/python/random_sample50_seed42_rg1_unixcoder.jsonl
- Number of tasks: 50
- Generation mode: repeated sampling
- do_sample: true
- gen_length: 10
- max_seq_length: 2048
- cfc_seq_length: 512
- batch_size: 1
- dtype: bf16
- GPU allocation: 1 x NVIDIA A100-SXM4-40GB

Large-model reference:
- Model: Qwen/Qwen2.5-Coder-32B
- Setting: single generation, gen_length=10
- Task file: data/python/random_sample50_seed42_rg1_unixcoder.jsonl
- Generation-only time: approximately 69.5 seconds
- Average character n-gram cosine similarity: 0.205380

Small-model repeated results:

k=5:
- Output directory: output_qwen7b_random_sample50_seed42_sampling5_len10_save_candidates_timed
- Generation-only seconds: 53.751217
- Generation seconds per task: 1.075024
- Generation seconds per candidate: 0.215005
- Same best candidate: 28/50
- Different best candidate: 22/50
- Average best_by_logp cosine: 0.310383
- Average best_by_cosine oracle cosine: 0.341199
- Average cosine gain: 0.030816

k=6:
- Output directory: output_qwen7b_random_sample50_seed42_sampling6_len10_save_candidates_timed
- Generation-only seconds: 60.483781
- Generation seconds per task: 1.209676
- Generation seconds per candidate: 0.201613
- Same best candidate: 29/50
- Different best candidate: 21/50
- Average best_by_logp cosine: 0.307591
- Average best_by_cosine oracle cosine: 0.340058
- Average cosine gain: 0.032467

k=7:
- Output directory: output_qwen7b_random_sample50_seed42_sampling7_len10_save_candidates_timed
- Generation-only seconds: 68.898796
- Generation seconds per task: 1.377976
- Generation seconds per candidate: 0.196854
- Same best candidate: 27/50
- Different best candidate: 23/50
- Average best_by_logp cosine: 0.307591
- Average best_by_cosine oracle cosine: 0.341694
- Average cosine gain: 0.034103

Main preliminary comparison:
- 32B single generation: ~69.5s, average cosine 0.205380
- 7B repeated k=7 best_by_logp: 68.898796s, average cosine 0.307591
- 7B repeated k=7 best_by_cosine oracle: 68.898796s, average cosine 0.341694

Interpretation:
The k=7 repeated-sampling setting closely matches the 32B single-generation baseline in generation-only wall-clock time. Under this approximately matched wall-time budget, the 7B repeated-sampling setting outperforms the 32B single-generation baseline under the current character n-gram cosine metric, even using the realistic mean_logp-selected output. The oracle best-by-cosine result is higher still, indicating additional candidate-set potential.

This provides the first complete preliminary result for the thesis research question: under approximately matched generation-only wall-time on a fixed random sample50 subset, small-model repeated sampling can outperform large-model single generation in average character n-gram cosine similarity.

## 2026-05-23 - Final 10-group statistics summary

Created final 10-group summary/statistics files for the thesis experiments after completing all Python and C# inference runs.

Scope:
- Languages: Python and C#
- Seeds: 42, 123, 999, 1001, 1002, 1003, 1004, 1005, 1006, 1007
- Tasks per group: 150
- Larger baseline: Qwen/Qwen2.5-Coder-32B single generation, len10
- Smaller model: Qwen/Qwen2.5-Coder-7B repeated sampling, len10
- Python repeated sampling k: 7
- C# repeated sampling k: 6
- Primary quality metric: character n-gram cosine similarity
- Primary cost metric: generation-only wall-clock time
- Unit of statistical analysis: seed-level group average

Generated files:
- scripts/summarize_10group_results.py
- results/python_10group_summary.csv
- results/csharp_10group_summary.csv
- results/all_10group_summary.csv
- results/all_10group_statistics.csv
- results/errorbar_plot_data.csv
- thesis_notes/final_10group_statistics_summary.md

Main results:

Python:
- n = 10 groups
- 7B wins/losses/ties vs 32B: 10/0/0
- Mean 32B cosine: 0.313586
- Mean 7B logP-selected cosine: 0.357906
- Mean 7B oracle cosine: 0.412592
- Mean diff, 7B logP-selected minus 32B: +0.044321
- 95% CI for mean diff: [0.033649, 0.054992]
- Paired t-test: t = 9.395350, p = 0.000006
- Mean 32B generation-only time: 219.460038s
- Mean 7B generation-only time: 206.298613s
- Mean time saving: 13.161424s
- Mean time ratio, 7B/32B: 0.940059

Interpretation:
Python provides strong evidence that 7B repeated sampling with logP-based candidate selection outperforms the 32B single-generation baseline under the calibrated generation-only time budget.

C#:
- n = 10 groups
- 7B wins/losses/ties vs 32B: 7/3/0
- Mean 32B cosine: 0.487399
- Mean 7B logP-selected cosine: 0.495104
- Mean 7B oracle cosine: 0.547149
- Mean diff, 7B logP-selected minus 32B: +0.007704
- 95% CI for mean diff: [-0.004436, 0.019845]
- Paired t-test: t = 1.435615, p = 0.184941
- Mean 32B generation-only time: 228.456424s
- Mean 7B generation-only time: 182.321964s
- Mean time saving: 46.134460s
- Mean time ratio, 7B/32B: 0.798098

Interpretation:
C# provides weaker robustness evidence. The 7B repeated-sampling system is slightly better on average and wins 7 out of 10 groups, but the difference is not statistically significant at the 0.05 level. However, it uses substantially less generation-only time.

Oracle interpretation:
For both languages, the 7B oracle cosine is clearly higher than the logP-selected cosine. This indicates that repeated sampling creates useful candidate-set potential, but realistic candidate selection remains a bottleneck.

Backups:
- The final statistics script, results directory, and final statistics note were backed up to the local Windows D: thesis backup folder.


## 2026-05-23 - Final sanity validation from output files

Ran a final sanity validation script to verify that the final 10-group summary values were consistent with the actual experiment output files and recorded timing notes.

Script:
- scripts/validate_10group_results_from_outputs.py

Inputs checked:
- results/all_10group_summary.csv
- 32B prediction_cosine_scores.jsonl files
- 32B run.log files where available
- 7B candidate_cosine_summary.jsonl files
- 7B run.log files
- thesis result notes as fallback for early runs where no output run.log was stored

Validation logic:
- Recomputed 32B average cosine from prediction_cosine_scores.jsonl.
- Recomputed 7B logP-selected average cosine from best_logp_candidate_cosine in candidate_cosine_summary.jsonl.
- Recomputed 7B oracle average cosine from best_cosine_similarity in candidate_cosine_summary.jsonl.
- Parsed GENERATION_ONLY_SECONDS from run.log where available.
- Used corresponding thesis result note as timing fallback for early run(s) where run.log was not stored.
- Compared recomputed values against results/all_10group_summary.csv.

Result:
- Total rows checked: 20
- PASS: 20
- FAIL: 0
- Rows using thesis-note fallback for timing: 1

Generated files:
- results/final_sanity_validation.csv
- thesis_notes/final_sanity_validation_note.md

Interpretation:
The final 10-group summary values were validated against the actual output files and recorded timing notes. This reduces the risk of manual transcription errors in the final statistics used for thesis writing.

