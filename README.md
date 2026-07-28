# Fixed-Budget Repeated Sampling for Cross-File Code Completion
> Bachelor Thesis (2026)
>
> BSc Data Science and Artificial Intelligence
>
> Leiden University

This repository accompanies my Bachelor thesis submitted to Leiden University for the BSc programme in Data Science and Artificial Intelligence.

It contains the experimental implementation, sampled benchmark subsets, aggregated results, figures, and supporting documentation used throughout the thesis.

## Research Question

Can a smaller language model with repeated sampling match or outperform a larger language model with single generation under the same generation-time budget?

## Experimental Setting

The experiments compare:

- **Smaller model:** Qwen2.5-Coder-7B with repeated sampling
- **Larger model:** Qwen2.5-Coder-32B with single generation
- **Benchmark:** CrossCodeEval, using the `rg1 unixcoder` setting with retrieved cross-file context
- **Languages:** Python and C#
- **Generation length:** 10 tokens
- **Sample size:** 150 tasks per seed
- **Seeds:** 42, 123, 999, and 1001–1007
- **Primary quality metric:** character n-gram cosine similarity
- **Primary cost metric:** generation-only wall-clock time

For Python, the 7B model generated seven candidates within the reference time budget. For C#, it generated six candidates. The practical candidate-selection method used mean generation log-probability, referred to as **logP-selected**. The repository also includes results for the **best-cosine upper bound**, which shows the best candidate quality available among the repeated samples.

The 7B experiments used one NVIDIA A100 GPU, while the 32B experiments used four NVIDIA A100 GPUs. Therefore, the smaller-model setting used substantially fewer GPU resources in addition to operating within the same generation-time budget.

Both models were evaluated under identical generation settings except for the calibrated number of repeated samples permitted by the generation-time budget.

## Main Results

![Main Results](results/quality_cosine_comparison_errorbar.png)

Across ten Python groups, repeated sampling with the 7B model consistently outperformed single generation with the 32B model using the logP-selected candidate.

- 32B mean cosine similarity: approximately `0.3136`
- 7B logP-selected mean cosine similarity: approximately `0.3579`
- Mean difference: approximately `+0.0443`

For C#, the repeated-sampling setting achieved a smaller positive average difference.

- 32B mean cosine similarity: approximately `0.4874`
- 7B logP-selected mean cosine similarity: approximately `0.4951`
- Mean difference: approximately `+0.0077`

The Python results provide strong evidence that repeated sampling with a smaller model can outperform a larger model under the same generation-time budget. The C# results show a smaller and less consistent improvement.

These findings suggest that repeated sampling can effectively trade additional candidate diversity for model size under a fixed generation-time budget.

## Repository Structure

```text
.
├── data/
│   ├── python/              # Ten sampled Python task groups
│   └── csharp/              # Ten sampled C# task groups
├── docs/                    # Experiment logs, protocols, validation notes, and compatibility notes
├── figures/                 # Final seed-level figures
├── results/                 # Aggregated statistics, comparisons, and thesis plots
├── scripts/
│   ├── analysis/            # Sampling, aggregation, paired comparison, and validation
│   ├── evaluation/          # Cosine evaluation and evaluation utilities
│   ├── generation/          # Model inference and candidate-generation scripts
│   └── visualization/       # Figure-generation scripts
├── .gitignore
├── CITATION.cff
├── LICENSE
├── REPRODUCIBILITY.md
├── requirements.txt
└── README.md
```

## Experimental Pipeline

1. Create fixed sampled task groups from CrossCodeEval.
2. Run one generation per task with Qwen2.5-Coder-32B.
3. Run repeated sampling per task with Qwen2.5-Coder-7B under the calibrated generation-time budget.
4. Select one practical candidate using mean generation log-probability.
5. Compute character n-gram cosine similarity against the reference completion.
6. Aggregate results over ten sampled groups.
7. Produce statistical summaries and error-bar figures.

## Code Organization

### Generation

The `scripts/generation/` directory contains scripts for single and repeated generation, saving repeated candidates, generation-only wall-clock timing, multi-GPU inference for the 32B model, and model inference through Hugging Face, vLLM, and OpenAI-compatible interfaces.

### Evaluation

The `scripts/evaluation/` directory contains scripts for candidate-level cosine similarity, selected-prediction cosine similarity, evaluation utilities, programming-language keyword handling, and candidate summary generation.

The main evaluation scripts are:

- `scripts/evaluation/compute_prediction_cosine.py` computes character n-gram cosine similarity between single-generation predictions and ground-truth completions.
- `scripts/evaluation/compute_candidate_cosine.py` computes cosine similarity for every repeated-sampling candidate and identifies the best-cosine candidate for each task.
- `scripts/evaluation/summarize_candidate_cosine.py` compares the logP-selected candidate with the best-cosine candidate and produces task-level summaries.

The final results across the ten seed groups are aggregated by:

- `scripts/analysis/summarize_10group_results.py`, which produces the group-level statistical summary, including mean differences, confidence intervals, paired tests, and wins, losses, and ties.

### Analysis

The `scripts/analysis/` directory contains scripts for creating random sampled groups, aggregating ten-group results, paired Python comparisons, validation against raw experiment outputs, and final summary generation.

### Visualization

The `scripts/visualization/` directory contains scripts used to generate the thesis figures.

## Data and Raw Outputs

The `data/` directory contains the sampled CrossCodeEval task groups used in the final experiments.

The complete raw generation-output directories are not included because of their size. The aggregated result files used for the thesis analysis are included in `results/`, together with validation summaries and generated figures.

The original full CrossCodeEval dataset and model weights are not included. They should be obtained from their official sources.

## Environment and Reproducibility

The experiments were executed on NVIDIA A100 GPUs in a high-performance computing environment.

Some scripts originate from the CrossCodeEval evaluation pipeline and include small compatibility modifications for newer versions of Transformers. These changes are documented in:

- `docs/PATCH_NOTES.txt`
- `docs/EXPERIMENT_LOG.md`

The repository preserves the experiment scripts, sampled task groups, analysis pipeline, aggregated results, and validation notes. Exact full reruns require access to the model weights, the original CrossCodeEval environment, compatible Python dependencies, and suitable GPU resources. The repository is intended to document the complete experimental pipeline and reproduce the reported analyses rather than provide a one-click execution environment.

## Metric Limitation

Character n-gram cosine similarity measures textual similarity between a generated completion and its reference completion. It should not be interpreted as a direct measure of functional correctness.

The official CrossCodeEval parser-based evaluation could not be applied because of a tree-sitter version compatibility issue between the available language grammars and the installed Python bindings during the experiments.

## Documentation

Additional experimental details are available in `docs/`, including the experiment log, benchmark split and scope notes, sampling protocol, wall-time budget rationale, final ten-group statistics, sanity validation notes, and runtime compatibility patches.

## License

This repository is released under the MIT License.

## Author

**Jingbo Li**

BSc Data Science and Artificial Intelligence  
Leiden University

## Citation

If you find this repository useful, please cite:

```bibtex
@bachelorsthesis{li2026fixedbudget,
  author = {Jingbo Li},
  title = {Fixed-Budget Repeated Sampling for Cross-File Code Completion},
  school = {Leiden University},
  year = {2026}
}
```

## Acknowledgements

This work builds upon CrossCodeEval and Qwen2.5-Coder.
