# Final 10-group statistics summary

This summary compares Qwen2.5-Coder-32B single generation with Qwen2.5-Coder-7B repeated sampling under a calibrated generation-only wall-time budget.

The unit of analysis for the paired t-test is the seed-level group average. Each language has 10 random sample groups of 150 CrossCodeEval tasks.

## Per-language statistics

| Language | n | 7B wins/losses/ties | Mean 32B cosine | Mean 7B logP-selected cosine | Mean 7B oracle cosine | Mean diff | 95% CI diff | paired t | p-value | Mean 32B time | Mean 7B time | Mean time saving | Mean time ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| python | 10 | 10/0/0 | 0.313586 ± 0.020504 | 0.357906 ± 0.022134 | 0.412592 ± 0.018257 | 0.044321 ± 0.014917 | [0.033649, 0.054992] | 9.395350 | 0.000006 | 219.460038s | 206.298613s | 13.161424s | 0.940059 |
| csharp | 10 | 7/3/0 | 0.487399 ± 0.022927 | 0.495104 ± 0.025707 | 0.547149 ± 0.029296 | 0.007704 ± 0.016971 | [-0.004436, 0.019845] | 1.435615 | 0.184941 | 228.456424s | 182.321964s | 46.134460s | 0.798098 |

## Interpretation notes

- Python shows a stable positive result: the 7B repeated-sampling system outperforms the 32B single-generation baseline in all 10 sampled groups while using less generation-only time.
- C# shows a weaker but still positive average result: the 7B repeated-sampling system wins 7 groups and loses 3 groups. However, the paired t-test should be interpreted carefully because the mean quality difference is small and not statistically significant at the 0.05 level.
- For both languages, the oracle score is clearly higher than the logP-selected score. This indicates that repeated sampling creates useful candidate-set potential, but the realistic logP-based selection strategy does not fully exploit that potential.
- The primary comparison remains 7B logP-selected cosine versus 32B single-output cosine. The oracle result is only an offline upper bound, not a deployable inference-time selection method.

## Files generated

- `results/python_10group_summary.csv`
- `results/csharp_10group_summary.csv`
- `results/all_10group_summary.csv`
- `results/all_10group_statistics.csv`
- `results/errorbar_plot_data.csv`
- `thesis_notes/final_10group_statistics_summary.md`
