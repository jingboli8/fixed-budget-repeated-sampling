import argparse
import json
import math
from collections import Counter
from pathlib import Path


def char_ngrams(text, n=3):
    if text is None:
        text = ""
    text = str(text)
    if len(text) < n:
        return [text] if text else []
    return [text[i:i+n] for i in range(len(text) - n + 1)]


def cosine_similarity(a, b, n=3):
    a_counts = Counter(char_ngrams(a, n))
    b_counts = Counter(char_ngrams(b, n))

    if not a_counts or not b_counts:
        return 0.0

    common = set(a_counts) & set(b_counts)
    dot = sum(a_counts[x] * b_counts[x] for x in common)

    norm_a = math.sqrt(sum(v * v for v in a_counts.values()))
    norm_b = math.sqrt(sum(v * v for v in b_counts.values()))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot / (norm_a * norm_b)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt_file", required=True)
    parser.add_argument("--prediction_file", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--ngram", type=int, default=3)
    args = parser.parse_args()

    prompt_path = Path(args.prompt_file)
    pred_path = Path(args.prediction_file)
    out_path = Path(args.output_file)

    truth = {}
    for line in prompt_path.read_text(encoding="utf-8").splitlines():
        obj = json.loads(line)
        task_id = obj.get("metadata", {}).get("task_id")
        truth[task_id] = obj

    scores = []
    missing = []

    with pred_path.open(encoding="utf-8") as f_pred, out_path.open("w", encoding="utf-8") as f_out:
        for line in f_pred:
            pred_obj = json.loads(line)
            task_id = pred_obj["task_id"]
            pred = pred_obj.get("pred", "")

            if task_id not in truth:
                missing.append(task_id)
                continue

            groundtruth = truth[task_id].get("groundtruth", "")
            score = cosine_similarity(pred, groundtruth, n=args.ngram)
            scores.append(score)

            f_out.write(json.dumps({
                "task_id": task_id,
                "pred": pred,
                "groundtruth": groundtruth,
                "cosine_similarity": score
            }, ensure_ascii=False) + "\n")

    avg = sum(scores) / len(scores) if scores else 0.0

    print(f"Prompt file: {prompt_path}")
    print(f"Prediction file: {pred_path}")
    print(f"Output file: {out_path}")
    print(f"Matched predictions: {len(scores)}")
    print(f"Missing predictions not found in prompt file: {len(missing)}")
    print(f"Average cosine similarity: {avg:.6f}")

    if scores:
        print(f"Min cosine similarity: {min(scores):.6f}")
        print(f"Max cosine similarity: {max(scores):.6f}")


if __name__ == "__main__":
    main()
