import argparse
import random
from pathlib import Path


def create_sample(input_file: Path, output_file: Path, sample_size: int, seed: int):
    lines = input_file.read_text(encoding="utf-8").splitlines()

    if sample_size > len(lines):
        raise ValueError(
            f"sample_size={sample_size} is larger than number of lines={len(lines)} "
            f"for {input_file}"
        )

    rng = random.Random(seed)
    sampled_indices = sorted(rng.sample(range(len(lines)), sample_size))

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as f:
        for idx in sampled_indices:
            f.write(lines[idx] + "\n")

    print(f"Created: {output_file}")
    print(f"  source: {input_file}")
    print(f"  total source tasks: {len(lines)}")
    print(f"  sample size: {sample_size}")
    print(f"  seed: {seed}")
    print(f"  first sampled original index: {sampled_indices[0]}")
    print(f"  last sampled original index: {sampled_indices[-1]}")
    print(f"  first 10 sampled indices: {sampled_indices[:10]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--language", required=True, choices=["python", "csharp", "java", "typescript"])
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--sample_size", required=True, type=int)
    args = parser.parse_args()

    input_file = Path(
        f"data/{args.language}/line_completion_rg1_unixcoder_cosine_sim.jsonl"
    )
    output_file = Path(
        f"data/{args.language}/random_sample{args.sample_size}_seed{args.seed}_rg1_unixcoder.jsonl"
    )

    create_sample(input_file, output_file, args.sample_size, args.seed)


if __name__ == "__main__":
    main()
