import csv
import json
from pathlib import Path
from statistics import median


SEEDS = [42, 123, 999]
BASE = Path(".")
RESULTS_DIR = BASE / "results"
NOTES_DIR = BASE / "thesis_notes"

RESULTS_DIR.mkdir(exist_ok=True)
NOTES_DIR.mkdir(exist_ok=True)


def read_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_first_existing(row, keys, default=None):
    for k in keys:
        if k in row:
            return row[k]
    return default


def get_32b_cosine(row):
    return float(get_first_existing(row, ["cosine_similarity", "cosine", "similarity"], 0.0))


def compare_values(a, b, eps=1e-12):
    if a > b + eps:
        return "win"
    if a < b - eps:
        return "loss"
    return "tie"


def main():
    all_task_rows = []
    group_rows = []

    for seed in SEEDS:
        file_32b = BASE / f"output_qwen32b_python_random_sample150_seed{seed}_single_len10_timed" / "prediction_cosine_scores.jsonl"
        file_7b = BASE / f"output_qwen7b_python_random_sample150_seed{seed}_sampling7_len10_save_candidates_timed" / "candidate_cosine_summary.jsonl"

        rows_32b = read_jsonl(file_32b)
        rows_7b = read_jsonl(file_7b)

        if len(rows_32b) != len(rows_7b):
            raise ValueError(f"Seed {seed}: length mismatch: 32B={len(rows_32b)}, 7B={len(rows_7b)}")

        logp_diffs = []
        oracle_diffs = []

        logp_wins = logp_losses = logp_ties = 0
        oracle_wins = oracle_losses = oracle_ties = 0

        for i, (r32, r7) in enumerate(zip(rows_32b, rows_7b)):
            cosine_32b = get_32b_cosine(r32)
            cosine_7b_logp = float(r7["best_logp_candidate_cosine"])
            cosine_7b_oracle = float(r7["best_cosine_similarity"])

            logp_diff = cosine_7b_logp - cosine_32b
            oracle_diff = cosine_7b_oracle - cosine_32b

            logp_result = compare_values(cosine_7b_logp, cosine_32b)
            oracle_result = compare_values(cosine_7b_oracle, cosine_32b)

            if logp_result == "win":
                logp_wins += 1
            elif logp_result == "loss":
                logp_losses += 1
            else:
                logp_ties += 1

            if oracle_result == "win":
                oracle_wins += 1
            elif oracle_result == "loss":
                oracle_losses += 1
            else:
                oracle_ties += 1

            logp_diffs.append(logp_diff)
            oracle_diffs.append(oracle_diff)

            task_id_32b = get_first_existing(r32, ["task_id", "id", "idx", "index"], i)
            task_id_7b = get_first_existing(r7, ["task_id", "id", "idx", "index"], i)

            all_task_rows.append({
                "language": "python",
                "seed": seed,
                "row_index": i,
                "task_id_32b": task_id_32b,
                "task_id_7b": task_id_7b,
                "cosine_32b_single": cosine_32b,
                "cosine_7b_best_by_logp": cosine_7b_logp,
                "cosine_7b_oracle": cosine_7b_oracle,
                "logp_minus_32b": logp_diff,
                "oracle_minus_32b": oracle_diff,
                "logp_vs_32b": logp_result,
                "oracle_vs_32b": oracle_result,
                "same_logp_and_oracle_candidate": bool(r7["same_candidate"]),
            })

        n = len(rows_32b)

        group_rows.append({
            "language": "python",
            "seed": seed,
            "num_tasks": n,
            "logp_wins_over_32b": logp_wins,
            "logp_losses_against_32b": logp_losses,
            "logp_ties_with_32b": logp_ties,
            "logp_win_rate": logp_wins / n,
            "oracle_wins_over_32b": oracle_wins,
            "oracle_losses_against_32b": oracle_losses,
            "oracle_ties_with_32b": oracle_ties,
            "oracle_win_rate": oracle_wins / n,
            "mean_logp_minus_32b": sum(logp_diffs) / n,
            "median_logp_minus_32b": median(logp_diffs),
            "mean_oracle_minus_32b": sum(oracle_diffs) / n,
            "median_oracle_minus_32b": median(oracle_diffs),
        })

    task_csv = RESULTS_DIR / "python_sample150_paired_task_comparison.csv"
    group_csv = RESULTS_DIR / "python_sample150_paired_group_summary.csv"
    md_path = NOTES_DIR / "python_sample150_paired_comparison.md"

    with task_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_task_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_task_rows)

    with group_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(group_rows[0].keys()))
        writer.writeheader()
        writer.writerows(group_rows)

    total_tasks = sum(r["num_tasks"] for r in group_rows)
    total_logp_wins = sum(r["logp_wins_over_32b"] for r in group_rows)
    total_logp_losses = sum(r["logp_losses_against_32b"] for r in group_rows)
    total_logp_ties = sum(r["logp_ties_with_32b"] for r in group_rows)

    total_oracle_wins = sum(r["oracle_wins_over_32b"] for r in group_rows)
    total_oracle_losses = sum(r["oracle_losses_against_32b"] for r in group_rows)
    total_oracle_ties = sum(r["oracle_ties_with_32b"] for r in group_rows)

    all_logp_diffs = [r["logp_minus_32b"] for r in all_task_rows]
    all_oracle_diffs = [r["oracle_minus_32b"] for r in all_task_rows]

    with md_path.open("w", encoding="utf-8") as f:
        f.write("# Python sample150 paired comparison\n\n")
        f.write("This file compares 7B repeated sampling and 32B single generation on the same task rows within each random seed group.\n\n")

        f.write("## Per-seed paired comparison\n\n")
        f.write("| Seed | Tasks | 7B logp wins | 7B logp losses | Ties | Logp win rate | Oracle wins | Oracle losses | Oracle ties | Oracle win rate | Mean logp-32B | Median logp-32B |\n")
        f.write("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for r in group_rows:
            f.write(
                f"| {r['seed']} | {r['num_tasks']} "
                f"| {r['logp_wins_over_32b']} | {r['logp_losses_against_32b']} | {r['logp_ties_with_32b']} | {r['logp_win_rate']:.4f} "
                f"| {r['oracle_wins_over_32b']} | {r['oracle_losses_against_32b']} | {r['oracle_ties_with_32b']} | {r['oracle_win_rate']:.4f} "
                f"| {r['mean_logp_minus_32b']:.6f} | {r['median_logp_minus_32b']:.6f} |\n"
            )

        f.write("\n## Aggregate paired comparison\n\n")
        f.write(f"- Total tasks across groups: {total_tasks}\n")
        f.write(f"- 7B best_by_logp wins over 32B: {total_logp_wins}/{total_tasks}\n")
        f.write(f"- 7B best_by_logp losses against 32B: {total_logp_losses}/{total_tasks}\n")
        f.write(f"- 7B best_by_logp ties with 32B: {total_logp_ties}/{total_tasks}\n")
        f.write(f"- 7B best_by_logp win rate: {total_logp_wins / total_tasks:.6f}\n")
        f.write(f"- Mean logp-minus-32B cosine difference: {sum(all_logp_diffs) / len(all_logp_diffs):.6f}\n")
        f.write(f"- Median logp-minus-32B cosine difference: {median(all_logp_diffs):.6f}\n")
        f.write(f"- 7B oracle wins over 32B: {total_oracle_wins}/{total_tasks}\n")
        f.write(f"- 7B oracle losses against 32B: {total_oracle_losses}/{total_tasks}\n")
        f.write(f"- 7B oracle ties with 32B: {total_oracle_ties}/{total_tasks}\n")
        f.write(f"- 7B oracle win rate: {total_oracle_wins / total_tasks:.6f}\n")
        f.write(f"- Mean oracle-minus-32B cosine difference: {sum(all_oracle_diffs) / len(all_oracle_diffs):.6f}\n")
        f.write(f"- Median oracle-minus-32B cosine difference: {median(all_oracle_diffs):.6f}\n")

        f.write("\n## Interpretation\n\n")
        f.write("- `7B best_by_logp` is the realistic repeated-sampling result.\n")
        f.write("- `7B oracle` is the offline upper bound because it uses the ground truth to select the best candidate.\n")
        f.write("- This paired comparison checks whether the average advantage is broad across tasks or mainly driven by a small number of examples.\n")

    print(f"Wrote task-level paired comparison to: {task_csv}")
    print(f"Wrote group-level paired summary to: {group_csv}")
    print(f"Wrote markdown note to: {md_path}")
    print()
    print("Aggregate paired comparison:")
    print(f"Total tasks: {total_tasks}")
    print(f"7B best_by_logp wins over 32B: {total_logp_wins}/{total_tasks}")
    print(f"7B best_by_logp losses against 32B: {total_logp_losses}/{total_tasks}")
    print(f"7B best_by_logp ties with 32B: {total_logp_ties}/{total_tasks}")
    print(f"7B best_by_logp win rate: {total_logp_wins / total_tasks:.6f}")
    print(f"Mean logp-minus-32B cosine difference: {sum(all_logp_diffs) / len(all_logp_diffs):.6f}")
    print(f"Median logp-minus-32B cosine difference: {median(all_logp_diffs):.6f}")
    print(f"7B oracle wins over 32B: {total_oracle_wins}/{total_tasks}")
    print(f"7B oracle losses against 32B: {total_oracle_losses}/{total_tasks}")
    print(f"7B oracle ties with 32B: {total_oracle_ties}/{total_tasks}")
    print(f"7B oracle win rate: {total_oracle_wins / total_tasks:.6f}")
    print(f"Mean oracle-minus-32B cosine difference: {sum(all_oracle_diffs) / len(all_oracle_diffs):.6f}")
    print(f"Median oracle-minus-32B cosine difference: {median(all_oracle_diffs):.6f}")


if __name__ == "__main__":
    main()
