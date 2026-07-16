#!/usr/bin/env python3
from pathlib import Path
import csv
import json
import re
from statistics import mean


ROOT = Path(".")
RESULTS_CSV = ROOT / "results" / "all_10group_summary.csv"
OUT_CSV = ROOT / "results" / "final_sanity_validation.csv"
OUT_NOTE = ROOT / "thesis_notes" / "final_sanity_validation_note.md"

TOL = 1e-5


def read_jsonl(path):
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def get_first_existing_field(row, field_candidates, path):
    for field in field_candidates:
        if field in row:
            return field
    raise KeyError(
        f"None of the expected fields {field_candidates} found in {path}. "
        f"Available fields: {list(row.keys())}"
    )


def mean_field_jsonl(path, field_candidates):
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"Empty JSONL file: {path}")
    field = get_first_existing_field(rows[0], field_candidates, path)
    values = [float(r[field]) for r in rows]
    return mean(values), len(values), field


def parse_generation_time_from_text(path):
    text = path.read_text(errors="ignore")
    patterns = [
        r"GENERATION_ONLY_SECONDS\s*[:=]\s*([0-9.]+)",
        r"GENERATION_ONLY_SECONDS\s+([0-9.]+)",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            return float(m.group(1))
    raise ValueError(f"Could not find GENERATION_ONLY_SECONDS in {path}")


def note_path_for(language, seed, kind):
    if kind == "32b":
        return ROOT / "thesis_notes" / f"{language}_sample150_seed{seed}_32b_result.md"
    if kind == "7b":
        return ROOT / "thesis_notes" / f"{language}_sample150_seed{seed}_7b_result.md"
    raise ValueError(kind)


def parse_generation_time(output_dir, language, seed, kind):
    """
    Priority:
    1. output_dir/run.log if present
    2. any .log/.out file inside output_dir
    3. corresponding thesis_notes/*_result.md
    """
    run_log = output_dir / "run.log"
    if run_log.exists():
        return parse_generation_time_from_text(run_log), str(run_log), "output_run_log"

    for candidate in sorted(list(output_dir.glob("*.log")) + list(output_dir.glob("*.out"))):
        try:
            return parse_generation_time_from_text(candidate), str(candidate), "output_log_or_out"
        except ValueError:
            pass

    note = note_path_for(language, seed, kind)
    if note.exists():
        return parse_generation_time_from_text(note), str(note), "thesis_note"

    raise FileNotFoundError(
        f"Could not find generation timing for {language} seed{seed} {kind}. "
        f"Checked run.log, *.log/*.out in {output_dir}, and note {note}"
    )


def find_one_file(language, seed, kind, k=None):
    seed_str = f"seed{seed}"

    if kind == "32b":
        target_name = "prediction_cosine_scores.jsonl"
        candidates = []
        for p in ROOT.glob(f"output*{language}*{seed_str}*/{target_name}"):
            s = str(p).lower()
            if "sample150" in s and "qwen7b" not in s:
                candidates.append(p)

    elif kind == "7b":
        target_name = "candidate_cosine_summary.jsonl"
        candidates = []
        for p in ROOT.glob(f"output*qwen7b*{language}*{seed_str}*/{target_name}"):
            s = str(p).lower()
            if "sample150" in s and f"sampling{k}" in s:
                candidates.append(p)
    else:
        raise ValueError(kind)

    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {kind} file for language={language}, seed={seed}, k={k}. "
            f"Found {len(candidates)}:\n" + "\n".join(str(c) for c in candidates)
        )

    return candidates[0]


def close_enough(a, b, tol=TOL):
    return abs(float(a) - float(b)) <= tol


def main():
    expected_rows = []
    with RESULTS_CSV.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            expected_rows.append(row)

    validation_rows = []
    failures = []

    for row in expected_rows:
        language = row["language"]
        seed = int(row["seed"])
        k = int(row["k"])

        pred_scores = find_one_file(language, seed, kind="32b")
        pred_dir = pred_scores.parent

        cand_summary = find_one_file(language, seed, kind="7b", k=k)
        cand_dir = cand_summary.parent

        cos32, n32, field32 = mean_field_jsonl(
            pred_scores,
            ["cosine_similarity", "prediction_cosine", "cosine"],
        )
        cos7_logp, n7_summary, field7_logp = mean_field_jsonl(
            cand_summary,
            ["best_logp_candidate_cosine"],
        )
        cos7_oracle, n7_summary_2, field7_oracle = mean_field_jsonl(
            cand_summary,
            ["best_cosine_similarity"],
        )

        time32, time32_source, time32_source_type = parse_generation_time(
            pred_dir, language, seed, "32b"
        )
        time7, time7_source, time7_source_type = parse_generation_time(
            cand_dir, language, seed, "7b"
        )

        checks = {
            "time_32b_match": close_enough(time32, row["time_32b"]),
            "cos_32b_match": close_enough(cos32, row["cos_32b"]),
            "time_7b_match": close_enough(time7, row["time_7b"]),
            "cos_7b_logp_match": close_enough(cos7_logp, row["cos_7b_logp"]),
            "cos_7b_oracle_match": close_enough(cos7_oracle, row["cos_7b_oracle"]),
            "n32_is_150": n32 == 150,
            "n7_is_150": n7_summary == 150 and n7_summary_2 == 150,
        }

        status = "PASS" if all(checks.values()) else "FAIL"

        if status == "FAIL":
            failures.append((language, seed, checks, pred_scores, cand_summary))

        validation_rows.append({
            "language": language,
            "seed": seed,
            "k": k,
            "status": status,
            "n_32b_scores": n32,
            "n_7b_summary": n7_summary,
            "expected_time_32b": row["time_32b"],
            "actual_time_32b": f"{time32:.6f}",
            "time_32b_source_type": time32_source_type,
            "time_32b_source": time32_source,
            "expected_cos_32b": row["cos_32b"],
            "actual_cos_32b": f"{cos32:.6f}",
            "expected_time_7b": row["time_7b"],
            "actual_time_7b": f"{time7:.6f}",
            "time_7b_source_type": time7_source_type,
            "time_7b_source": time7_source,
            "expected_cos_7b_logp": row["cos_7b_logp"],
            "actual_cos_7b_logp": f"{cos7_logp:.6f}",
            "expected_cos_7b_oracle": row["cos_7b_oracle"],
            "actual_cos_7b_oracle": f"{cos7_oracle:.6f}",
            "prediction_scores_file": str(pred_scores),
            "candidate_summary_file": str(cand_summary),
            "field_32b_cosine": field32,
            "field_7b_logp": field7_logp,
            "field_7b_oracle": field7_oracle,
        })

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(validation_rows[0].keys())
    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(validation_rows)

    n_pass = sum(1 for r in validation_rows if r["status"] == "PASS")
    n_fail = sum(1 for r in validation_rows if r["status"] == "FAIL")
    timing_from_notes = sum(
        1 for r in validation_rows
        if r["time_32b_source_type"] == "thesis_note"
        or r["time_7b_source_type"] == "thesis_note"
    )

    note_lines = []
    note_lines.append("# Final sanity validation note")
    note_lines.append("")
    note_lines.append("This validation re-computed the final 10-group summary values from the actual experiment outputs where possible.")
    note_lines.append("")
    note_lines.append("Validated values:")
    note_lines.append("- 32B average cosine from `prediction_cosine_scores.jsonl`")
    note_lines.append("- 7B logP-selected average cosine from `best_logp_candidate_cosine` in `candidate_cosine_summary.jsonl`")
    note_lines.append("- 7B oracle average cosine from `best_cosine_similarity` in `candidate_cosine_summary.jsonl`")
    note_lines.append("- generation-only timing from `run.log`/`.log`/`.out` where available, with fallback to the corresponding thesis result note for early runs where no output log was stored")
    note_lines.append("")
    note_lines.append(f"Total rows checked: {len(validation_rows)}")
    note_lines.append(f"PASS: {n_pass}")
    note_lines.append(f"FAIL: {n_fail}")
    note_lines.append(f"Rows using thesis-note fallback for timing: {timing_from_notes}")
    note_lines.append("")
    if n_fail == 0:
        note_lines.append("All checked values matched the final summary CSV within tolerance.")
        note_lines.append("This supports that the final statistics are consistent with the actual experiment output files and recorded timing notes.")
    else:
        note_lines.append("Some rows failed validation. See `results/final_sanity_validation.csv` for details.")
    note_lines.append("")
    note_lines.append("Generated files:")
    note_lines.append("- `results/final_sanity_validation.csv`")
    note_lines.append("- `thesis_notes/final_sanity_validation_note.md`")
    note_lines.append("")

    OUT_NOTE.write_text("\n".join(note_lines))

    print("Validation complete.")
    print(f"PASS: {n_pass}")
    print(f"FAIL: {n_fail}")
    print(f"Rows using thesis-note fallback for timing: {timing_from_notes}")
    print(f"Wrote: {OUT_CSV}")
    print(f"Wrote: {OUT_NOTE}")

    if failures:
        print("")
        print("Failures:")
        for language, seed, checks, pred_scores, cand_summary in failures:
            print(f"- {language} seed{seed}")
            print(f"  32B file: {pred_scores}")
            print(f"  7B file: {cand_summary}")
            print(f"  checks: {checks}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
