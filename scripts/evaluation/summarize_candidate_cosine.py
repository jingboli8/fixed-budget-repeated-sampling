import argparse
import json
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores_file", required=True)
    parser.add_argument("--output_file", required=True)
    args = parser.parse_args()

    by_task = defaultdict(list)

    with open(args.scores_file, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            by_task[row["task_id"]].append(row)

    summaries = []

    for task_id, rows in by_task.items():
        best_by_cosine = max(rows, key=lambda x: x["cosine_similarity"])
        best_by_logp = max(rows, key=lambda x: x["mean_logp"] if x["mean_logp"] is not None else float("-inf"))

        cosine_gain = best_by_cosine["cosine_similarity"] - best_by_logp["cosine_similarity"]

        summaries.append({
            "task_id": task_id,
            "num_candidates": len(rows),
            "best_cosine_candidate_id": best_by_cosine["candidate_id"],
            "best_cosine_similarity": best_by_cosine["cosine_similarity"],
            "best_logp_candidate_id": best_by_logp["candidate_id"],
            "best_logp": best_by_logp["mean_logp"],
            "best_logp_candidate_cosine": best_by_logp["cosine_similarity"],
            "same_candidate": best_by_cosine["candidate_id"] == best_by_logp["candidate_id"],
            "cosine_gain_best_of_k_over_logp": cosine_gain,
        })

    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)

    with open(args.output_file, "w", encoding="utf-8") as f:
        for row in summaries:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    same_count = sum(1 for x in summaries if x["same_candidate"])
    diff_count = len(summaries) - same_count
    avg_gain = sum(x["cosine_gain_best_of_k_over_logp"] for x in summaries) / len(summaries)

    print(f"Wrote {len(summaries)} task-level rows to {args.output_file}")
    print(f"Same best candidate: {same_count}/{len(summaries)}")
    print(f"Different best candidate: {diff_count}/{len(summaries)}")
    print(f"Average cosine gain best-of-k over logp-selected: {avg_gain:.6f}")


if __name__ == "__main__":
    main()
