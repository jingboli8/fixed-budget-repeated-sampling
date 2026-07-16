#!/usr/bin/env python3
from pathlib import Path
import csv
import math
from statistics import mean, stdev

from scipy import stats


SEEDS = [42, 123, 999, 1001, 1002, 1003, 1004, 1005, 1006, 1007]

DATA = {
    "python": {
        "k": 7,
        "rows": [
            {"seed": 42, "time_32b": 219.197526, "cos_32b": 0.284121, "time_7b": 204.582914, "cos_7b_logp": 0.343263, "cos_7b_oracle": 0.394527},
            {"seed": 123, "time_32b": 215.554556, "cos_32b": 0.299964, "time_7b": 205.474008, "cos_7b_logp": 0.361953, "cos_7b_oracle": 0.417678},
            {"seed": 999, "time_32b": 217.320586, "cos_32b": 0.311815, "time_7b": 204.390915, "cos_7b_logp": 0.341114, "cos_7b_oracle": 0.400018},
            {"seed": 1001, "time_32b": 221.449303, "cos_32b": 0.326630, "time_7b": 207.918549, "cos_7b_logp": 0.356381, "cos_7b_oracle": 0.403969},
            {"seed": 1002, "time_32b": 219.194142, "cos_32b": 0.336217, "time_7b": 207.269395, "cos_7b_logp": 0.369828, "cos_7b_oracle": 0.410568},
            {"seed": 1003, "time_32b": 220.437296, "cos_32b": 0.315920, "time_7b": 205.851752, "cos_7b_logp": 0.386478, "cos_7b_oracle": 0.437607},
            {"seed": 1004, "time_32b": 220.484789, "cos_32b": 0.283746, "time_7b": 206.158956, "cos_7b_logp": 0.320219, "cos_7b_oracle": 0.393940},
            {"seed": 1005, "time_32b": 220.561954, "cos_32b": 0.343294, "time_7b": 207.977674, "cos_7b_logp": 0.386188, "cos_7b_oracle": 0.439970},
            {"seed": 1006, "time_32b": 219.743673, "cos_32b": 0.328071, "time_7b": 206.881124, "cos_7b_logp": 0.375704, "cos_7b_oracle": 0.432323},
            {"seed": 1007, "time_32b": 220.656554, "cos_32b": 0.306078, "time_7b": 206.480847, "cos_7b_logp": 0.337936, "cos_7b_oracle": 0.395317},
        ],
    },
    "csharp": {
        "k": 6,
        "rows": [
            {"seed": 42, "time_32b": 226.579786, "cos_32b": 0.445215, "time_7b": 183.102563, "cos_7b_logp": 0.457146, "cos_7b_oracle": 0.512280},
            {"seed": 123, "time_32b": 227.433141, "cos_32b": 0.451100, "time_7b": 182.671431, "cos_7b_logp": 0.452318, "cos_7b_oracle": 0.498392},
            {"seed": 999, "time_32b": 225.669678, "cos_32b": 0.498330, "time_7b": 181.522494, "cos_7b_logp": 0.516774, "cos_7b_oracle": 0.577298},
            {"seed": 1001, "time_32b": 226.378917, "cos_32b": 0.496175, "time_7b": 181.068953, "cos_7b_logp": 0.517553, "cos_7b_oracle": 0.558827},
            {"seed": 1002, "time_32b": 230.899479, "cos_32b": 0.506245, "time_7b": 182.829329, "cos_7b_logp": 0.521098, "cos_7b_oracle": 0.583857},
            {"seed": 1003, "time_32b": 228.444240, "cos_32b": 0.482362, "time_7b": 182.088722, "cos_7b_logp": 0.482239, "cos_7b_oracle": 0.526794},
            {"seed": 1004, "time_32b": 230.628899, "cos_32b": 0.496348, "time_7b": 182.512199, "cos_7b_logp": 0.516690, "cos_7b_oracle": 0.574738},
            {"seed": 1005, "time_32b": 229.109207, "cos_32b": 0.512114, "time_7b": 182.568367, "cos_7b_logp": 0.497201, "cos_7b_oracle": 0.538493},
            {"seed": 1006, "time_32b": 230.315836, "cos_32b": 0.505337, "time_7b": 182.856189, "cos_7b_logp": 0.481025, "cos_7b_oracle": 0.535127},
            {"seed": 1007, "time_32b": 229.105053, "cos_32b": 0.480767, "time_7b": 181.999392, "cos_7b_logp": 0.508993, "cos_7b_oracle": 0.565688},
        ],
    },
}


def fmt(x, digits=6):
    return f"{x:.{digits}f}"


def ci95(values):
    n = len(values)
    m = mean(values)
    sd = stdev(values)
    se = sd / math.sqrt(n)
    tcrit = stats.t.ppf(0.975, df=n - 1)
    return m - tcrit * se, m + tcrit * se


def summarize_language(language, rows):
    diffs = [r["cos_7b_logp"] - r["cos_32b"] for r in rows]
    oracle_gains = [r["cos_7b_oracle"] - r["cos_7b_logp"] for r in rows]
    time_savings = [r["time_32b"] - r["time_7b"] for r in rows]
    time_ratios = [r["time_7b"] / r["time_32b"] for r in rows]

    t_stat, p_value = stats.ttest_rel(
        [r["cos_7b_logp"] for r in rows],
        [r["cos_32b"] for r in rows],
    )

    ci_low, ci_high = ci95(diffs)
    wins = sum(1 for d in diffs if d > 0)
    losses = sum(1 for d in diffs if d < 0)
    ties = sum(1 for d in diffs if d == 0)

    return {
        "language": language,
        "n_groups": len(rows),
        "wins_7b": wins,
        "losses_7b": losses,
        "ties": ties,
        "mean_32b_cosine": mean([r["cos_32b"] for r in rows]),
        "std_32b_cosine": stdev([r["cos_32b"] for r in rows]),
        "mean_7b_logp_cosine": mean([r["cos_7b_logp"] for r in rows]),
        "std_7b_logp_cosine": stdev([r["cos_7b_logp"] for r in rows]),
        "mean_7b_oracle_cosine": mean([r["cos_7b_oracle"] for r in rows]),
        "std_7b_oracle_cosine": stdev([r["cos_7b_oracle"] for r in rows]),
        "mean_diff_7b_minus_32b": mean(diffs),
        "std_diff": stdev(diffs),
        "se_diff": stdev(diffs) / math.sqrt(len(diffs)),
        "ci95_low_diff": ci_low,
        "ci95_high_diff": ci_high,
        "paired_t_statistic": t_stat,
        "paired_t_p_value": p_value,
        "mean_32b_time": mean([r["time_32b"] for r in rows]),
        "std_32b_time": stdev([r["time_32b"] for r in rows]),
        "mean_7b_time": mean([r["time_7b"] for r in rows]),
        "std_7b_time": stdev([r["time_7b"] for r in rows]),
        "mean_time_saving": mean(time_savings),
        "std_time_saving": stdev(time_savings),
        "mean_time_ratio_7b_over_32b": mean(time_ratios),
        "mean_oracle_gain": mean(oracle_gains),
        "std_oracle_gain": stdev(oracle_gains),
    }


def add_derived_fields(language, k, rows):
    out = []
    for r in rows:
        row = dict(r)
        row["language"] = language
        row["k"] = k
        row["diff_7b_logp_minus_32b"] = row["cos_7b_logp"] - row["cos_32b"]
        row["oracle_gain"] = row["cos_7b_oracle"] - row["cos_7b_logp"]
        row["time_saving"] = row["time_32b"] - row["time_7b"]
        row["time_ratio_7b_over_32b"] = row["time_7b"] / row["time_32b"]
        out.append(row)
    return out


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    results_dir = Path("results")
    notes_dir = Path("thesis_notes")
    results_dir.mkdir(exist_ok=True)
    notes_dir.mkdir(exist_ok=True)

    all_rows = []
    stats_rows = []

    summary_fields = [
        "language", "seed", "k",
        "time_32b", "cos_32b",
        "time_7b", "cos_7b_logp", "cos_7b_oracle",
        "diff_7b_logp_minus_32b", "oracle_gain",
        "time_saving", "time_ratio_7b_over_32b",
    ]

    for language, obj in DATA.items():
        rows = add_derived_fields(language, obj["k"], obj["rows"])
        all_rows.extend(rows)
        write_csv(results_dir / f"{language}_10group_summary.csv", rows, summary_fields)
        stats_rows.append(summarize_language(language, rows))

    write_csv(results_dir / "all_10group_summary.csv", all_rows, summary_fields)

    stats_fields = list(stats_rows[0].keys())
    write_csv(results_dir / "all_10group_statistics.csv", stats_rows, stats_fields)

    errorbar_rows = []
    for s in stats_rows:
        errorbar_rows.append({
            "language": s["language"],
            "metric": "32B_single",
            "mean_cosine": s["mean_32b_cosine"],
            "std_cosine": s["std_32b_cosine"],
            "n_groups": s["n_groups"],
        })
        errorbar_rows.append({
            "language": s["language"],
            "metric": "7B_logp_selected",
            "mean_cosine": s["mean_7b_logp_cosine"],
            "std_cosine": s["std_7b_logp_cosine"],
            "n_groups": s["n_groups"],
        })
        errorbar_rows.append({
            "language": s["language"],
            "metric": "7B_oracle",
            "mean_cosine": s["mean_7b_oracle_cosine"],
            "std_cosine": s["std_7b_oracle_cosine"],
            "n_groups": s["n_groups"],
        })

    write_csv(
        results_dir / "errorbar_plot_data.csv",
        errorbar_rows,
        ["language", "metric", "mean_cosine", "std_cosine", "n_groups"],
    )

    md_lines = []
    md_lines.append("# Final 10-group statistics summary")
    md_lines.append("")
    md_lines.append("This summary compares Qwen2.5-Coder-32B single generation with Qwen2.5-Coder-7B repeated sampling under a calibrated generation-only wall-time budget.")
    md_lines.append("")
    md_lines.append("The unit of analysis for the paired t-test is the seed-level group average. Each language has 10 random sample groups of 150 CrossCodeEval tasks.")
    md_lines.append("")
    md_lines.append("## Per-language statistics")
    md_lines.append("")
    md_lines.append("| Language | n | 7B wins/losses/ties | Mean 32B cosine | Mean 7B logP-selected cosine | Mean 7B oracle cosine | Mean diff | 95% CI diff | paired t | p-value | Mean 32B time | Mean 7B time | Mean time saving | Mean time ratio |")
    md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for s in stats_rows:
        md_lines.append(
            f"| {s['language']} | {s['n_groups']} | "
            f"{s['wins_7b']}/{s['losses_7b']}/{s['ties']} | "
            f"{fmt(s['mean_32b_cosine'])} ± {fmt(s['std_32b_cosine'])} | "
            f"{fmt(s['mean_7b_logp_cosine'])} ± {fmt(s['std_7b_logp_cosine'])} | "
            f"{fmt(s['mean_7b_oracle_cosine'])} ± {fmt(s['std_7b_oracle_cosine'])} | "
            f"{fmt(s['mean_diff_7b_minus_32b'])} ± {fmt(s['std_diff'])} | "
            f"[{fmt(s['ci95_low_diff'])}, {fmt(s['ci95_high_diff'])}] | "
            f"{fmt(s['paired_t_statistic'])} | "
            f"{fmt(s['paired_t_p_value'])} | "
            f"{fmt(s['mean_32b_time'])}s | "
            f"{fmt(s['mean_7b_time'])}s | "
            f"{fmt(s['mean_time_saving'])}s | "
            f"{fmt(s['mean_time_ratio_7b_over_32b'])} |"
        )

    md_lines.append("")
    md_lines.append("## Interpretation notes")
    md_lines.append("")
    md_lines.append("- Python shows a stable positive result: the 7B repeated-sampling system outperforms the 32B single-generation baseline in all 10 sampled groups while using less generation-only time.")
    md_lines.append("- C# shows a weaker but still positive average result: the 7B repeated-sampling system wins 7 groups and loses 3 groups. However, the paired t-test should be interpreted carefully because the mean quality difference is small and not statistically significant at the 0.05 level.")
    md_lines.append("- For both languages, the oracle score is clearly higher than the logP-selected score. This indicates that repeated sampling creates useful candidate-set potential, but the realistic logP-based selection strategy does not fully exploit that potential.")
    md_lines.append("- The primary comparison remains 7B logP-selected cosine versus 32B single-output cosine. The oracle result is only an offline upper bound, not a deployable inference-time selection method.")
    md_lines.append("")
    md_lines.append("## Files generated")
    md_lines.append("")
    md_lines.append("- `results/python_10group_summary.csv`")
    md_lines.append("- `results/csharp_10group_summary.csv`")
    md_lines.append("- `results/all_10group_summary.csv`")
    md_lines.append("- `results/all_10group_statistics.csv`")
    md_lines.append("- `results/errorbar_plot_data.csv`")
    md_lines.append("- `thesis_notes/final_10group_statistics_summary.md`")
    md_lines.append("")

    out_note = notes_dir / "final_10group_statistics_summary.md"
    out_note.write_text("\n".join(md_lines))

    print("Wrote:")
    print("  results/python_10group_summary.csv")
    print("  results/csharp_10group_summary.csv")
    print("  results/all_10group_summary.csv")
    print("  results/all_10group_statistics.csv")
    print("  results/errorbar_plot_data.csv")
    print("  thesis_notes/final_10group_statistics_summary.md")


if __name__ == "__main__":
    main()
