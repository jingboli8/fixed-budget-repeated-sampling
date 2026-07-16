import csv
import json
import re
from pathlib import Path


SEEDS = [42, 123, 999]

BASE = Path(".")
RESULTS_DIR = BASE / "results"
NOTES_DIR = BASE / "thesis_notes"

RESULTS_DIR.mkdir(exist_ok=True)
NOTES_DIR.mkdir(exist_ok=True)


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_generation_seconds_from_log(path: Path) -> float:
    text = path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"GENERATION_ONLY_SECONDS=([0-9.]+)", text)
    if not match:
        raise ValueError(f"Could not find GENERATION_ONLY_SECONDS in {path}")
    return float(match.group(1))


def get_first_existing(row, keys, default=None):
    for key in keys:
        if key in row:
            return row[key]
    return default


def summarize_32b(seed: int):
    out_dir = BASE / f"output_qwen32b_python_random_sample150_seed{seed}_single_len10_timed"
    score_file = out_dir / "prediction_cosine_scores.jsonl"
    log_file = out_dir / "run.log"

    rows = read_jsonl(score_file)
    cosines = [
        float(get_first_existing(r, ["cosine_similarity", "cosine", "similarity"], 0.0))
        for r in rows
    ]
    preds = [
        str(get_first_existing(r, ["prediction", "pred", "completion"], ""))
        for r in rows
    ]

    if log_file.exists():
        generation_seconds = extract_generation_seconds_from_log(log_file)
    else:
        # seed42 was originally run before tee logging; use recorded value
        fallback = {
            42: 219.197526,
            123: 215.554556,
            999: 217.320586,
        }
        generation_seconds = fallback[seed]

    return {
        "32b_time": generation_seconds,
        "32b_avg_cosine": sum(cosines) / len(cosines),
        "32b_min_cosine": min(cosines),
        "32b_max_cosine": max(cosines),
        "32b_empty_predictions": sum(1 for p in preds if not p.strip()),
        "32b_zero_cosine_rows": sum(1 for c in cosines if c == 0.0),
        "32b_num_tasks": len(rows),
    }


def summarize_7b(seed: int):
    out_dir = BASE / f"output_qwen7b_python_random_sample150_seed{seed}_sampling7_len10_save_candidates_timed"
    summary_file = out_dir / "candidate_cosine_summary.jsonl"
    log_file = out_dir / "run.log"

    rows = read_jsonl(summary_file)

    avg_logp = sum(r["best_logp_candidate_cosine"] for r in rows) / len(rows)
    avg_oracle = sum(r["best_cosine_similarity"] for r in rows) / len(rows)
    avg_gain = sum(r["cosine_gain_best_of_k_over_logp"] for r in rows) / len(rows)

    same = sum(1 for r in rows if r["same_candidate"])
    diff = len(rows) - same

    generation_seconds = extract_generation_seconds_from_log(log_file)

    return {
        "7b_time": generation_seconds,
        "7b_best_by_logp_avg_cosine": avg_logp,
        "7b_oracle_avg_cosine": avg_oracle,
        "7b_oracle_gain": avg_gain,
        "7b_same_best_candidate": same,
        "7b_different_best_candidate": diff,
        "7b_min_best_by_logp": min(r["best_logp_candidate_cosine"] for r in rows),
        "7b_max_best_by_logp": max(r["best_logp_candidate_cosine"] for r in rows),
        "7b_min_oracle": min(r["best_cosine_similarity"] for r in rows),
        "7b_max_oracle": max(r["best_cosine_similarity"] for r in rows),
        "7b_num_tasks": len(rows),
    }


def mean(values):
    return sum(values) / len(values)


def main():
    rows = []

    for seed in SEEDS:
        r32 = summarize_32b(seed)
        r7 = summarize_7b(seed)

        row = {
            "language": "python",
            "seed": seed,
            "num_tasks": r32["32b_num_tasks"],
            **r32,
            **r7,
        }

        row["time_ratio_7b_over_32b"] = row["7b_time"] / row["32b_time"]
        row["cosine_difference_7b_logp_minus_32b"] = (
            row["7b_best_by_logp_avg_cosine"] - row["32b_avg_cosine"]
        )
        row["cosine_difference_7b_oracle_minus_32b"] = (
            row["7b_oracle_avg_cosine"] - row["32b_avg_cosine"]
        )

        rows.append(row)

    csv_path = RESULTS_DIR / "python_sample150_summary.csv"
    fieldnames = list(rows[0].keys())

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    aggregate = {
        "num_groups": len(rows),
        "total_tasks_across_groups": sum(r["num_tasks"] for r in rows),
        "mean_32b_time": mean([r["32b_time"] for r in rows]),
        "mean_7b_time": mean([r["7b_time"] for r in rows]),
        "mean_time_ratio_7b_over_32b": mean([r["time_ratio_7b_over_32b"] for r in rows]),
        "mean_32b_avg_cosine": mean([r["32b_avg_cosine"] for r in rows]),
        "mean_7b_best_by_logp_avg_cosine": mean([r["7b_best_by_logp_avg_cosine"] for r in rows]),
        "mean_7b_oracle_avg_cosine": mean([r["7b_oracle_avg_cosine"] for r in rows]),
        "mean_7b_oracle_gain": mean([r["7b_oracle_gain"] for r in rows]),
        "mean_cosine_difference_7b_logp_minus_32b": mean([r["cosine_difference_7b_logp_minus_32b"] for r in rows]),
        "mean_cosine_difference_7b_oracle_minus_32b": mean([r["cosine_difference_7b_oracle_minus_32b"] for r in rows]),
        "total_same_best_candidate": sum(r["7b_same_best_candidate"] for r in rows),
        "total_different_best_candidate": sum(r["7b_different_best_candidate"] for r in rows),
    }

    md_path = NOTES_DIR / "python_sample150_summary.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("# Python sample150 summary\n\n")
        f.write("Date: 2026-05-10\n\n")
        f.write("## Per-seed results\n\n")
        f.write(
            "| Seed | 32B time | 32B cosine | 7B time | 7B best_by_logp cosine | "
            "7B oracle cosine | Oracle gain | Time ratio 7B/32B | Logp-7B minus 32B |\n"
        )
        f.write(
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        )

        for r in rows:
            f.write(
                f"| {r['seed']} "
                f"| {r['32b_time']:.6f} "
                f"| {r['32b_avg_cosine']:.6f} "
                f"| {r['7b_time']:.6f} "
                f"| {r['7b_best_by_logp_avg_cosine']:.6f} "
                f"| {r['7b_oracle_avg_cosine']:.6f} "
                f"| {r['7b_oracle_gain']:.6f} "
                f"| {r['time_ratio_7b_over_32b']:.4f} "
                f"| {r['cosine_difference_7b_logp_minus_32b']:.6f} |\n"
            )

        f.write("\n## Aggregate results across three Python groups\n\n")
        for key, value in aggregate.items():
            if isinstance(value, float):
                f.write(f"- {key}: {value:.6f}\n")
            else:
                f.write(f"- {key}: {value}\n")

        f.write("\n## Interpretation notes\n\n")
        f.write(
            "- 32B is evaluated by character n-gram cosine similarity between its single prediction and the ground truth.\n"
        )
        f.write(
            "- 7B best_by_logp is the realistic repeated-sampling selection result: the candidate with the highest mean log probability is selected, and then evaluated by cosine similarity against the ground truth.\n"
        )
        f.write(
            "- 7B best_by_cosine is an offline oracle upper bound because it selects the candidate with the highest cosine similarity to the ground truth.\n"
        )
        f.write(
            "- Across these Python groups, 7B repeated sampling with best_by_logp is compared against 32B single generation as the main deployable comparison.\n"
        )

    print(f"Wrote CSV summary to: {csv_path}")
    print(f"Wrote Markdown summary to: {md_path}")
    print()
    print("Aggregate summary:")
    for key, value in aggregate.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
