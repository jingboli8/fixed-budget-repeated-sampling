import argparse
import json
import math
from collections import Counter
from pathlib import Path


def char_ngram_counts(text, n=3):
    text = text or ""
    if len(text) < n:
        return Counter([text]) if text else Counter()
    return Counter(text[i:i+n] for i in range(len(text) - n + 1))


def cosine(counter_a, counter_b):
    if not counter_a or not counter_b:
        return 0.0

    dot = sum(counter_a[k] * counter_b.get(k, 0) for k in counter_a)
    norm_a = math.sqrt(sum(v * v for v in counter_a.values()))
    norm_b = math.sqrt(sum(v * v for v in counter_b.values()))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot / (norm_a * norm_b)


def load_groundtruths(prompt_file):
    groundtruths = {}
    with open(prompt_file, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            task_id = obj.get("metadata", {}).get("task_id") or obj.get("task_id")
            groundtruths[task_id] = obj["groundtruth"]
    return groundtruths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt_file", required=True)
    parser.add_argument("--candidates_file", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--ngram", type=int, default=3)
    args = parser.parse_args()

    groundtruths = load_groundtruths(args.prompt_file)

    output_rows = []

    with open(args.candidates_file, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            task_id = record["task_id"]
            gt = groundtruths.get(task_id)

            if gt is None:
                raise ValueError(f"Missing groundtruth for task_id: {task_id}")

            gt_vec = char_ngram_counts(gt, args.ngram)

            scored_candidates = []
            for cand in record["candidates"]:
                pred = cand["pred"]
                pred_vec = char_ngram_counts(pred, args.ngram)
                score = cosine(pred_vec, gt_vec)

                scored_candidates.append({
                    "task_id": task_id,
                    "candidate_id": cand["candidate_id"],
                    "pred": pred,
                    "groundtruth": gt,
                    "mean_logp": cand.get("mean_logp"),
                    "cosine_similarity": score,
                })

            best = max(scored_candidates, key=lambda x: x["cosine_similarity"])

            for row in scored_candidates:
                row["is_best_by_cosine"] = row["candidate_id"] == best["candidate_id"]
                output_rows.append(row)

    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)

    with open(args.output_file, "w", encoding="utf-8") as f:
        for row in output_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(output_rows)} candidate-level rows to {args.output_file}")


if __name__ == "__main__":
    main()
