from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


RESULTS_DIR = Path("results")
FIGURE_DIR = Path("Figure")

SUMMARY_CSV = RESULTS_DIR / "all_10group_summary.csv"

REQUIRED_COLUMNS = {
    "language",
    "seed",
    "time_32b",
    "cos_32b",
    "time_7b",
    "cos_7b_logp",
    "cos_7b_oracle",
}


def language_display(lang):
    return {"python": "Python", "csharp": "C#"}.get(lang, lang)


def load_summary():
    if not SUMMARY_CSV.exists():
        raise FileNotFoundError(f"Missing required CSV: {SUMMARY_CSV}")

    df = pd.read_csv(SUMMARY_CSV)

    print("\n=== CSV used for seed-level figures ===")
    print(SUMMARY_CSV)

    print("\n=== Columns ===")
    for col in df.columns:
        print(f"- {col}")

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            "The summary CSV is missing required columns:\n"
            + "\n".join(sorted(missing))
            + "\nPlease check the printed columns and adapt the script."
        )

    df["language"] = df["language"].astype(str).str.lower()
    df = df[df["language"].isin(["python", "csharp"])].copy()

    if df.empty:
        raise ValueError("No rows found for language values 'python' or 'csharp'.")

    df["diff_7b_minus_32b"] = df["cos_7b_logp"] - df["cos_32b"]
    df["runtime_ratio_7b_over_32b_recomputed"] = df["time_7b"] / df["time_32b"]

    return df


def print_sanity_summary(df):
    print("\n=== Seed rows per language ===")
    print(df.groupby("language")["seed"].nunique())

    print("\n=== Sanity check against thesis results ===")
    for lang in ["python", "csharp"]:
        sub = df[df["language"] == lang].sort_values("seed")
        if sub.empty:
            continue

        diffs = sub["diff_7b_minus_32b"]
        wins = int((diffs > 0).sum())
        losses = int((diffs < 0).sum())
        ties = int((diffs == 0).sum())
        mean_diff = diffs.mean()
        mean_ratio = sub["runtime_ratio_7b_over_32b_recomputed"].mean()

        print(f"{lang}:")
        print(f"  n seed groups: {sub['seed'].nunique()}")
        print(f"  mean diff, 7B logP-selected minus 32B: {mean_diff:.6f}")
        print(f"  wins/losses/ties: {wins}/{losses}/{ties}")
        print(f"  mean runtime ratio, 7B/32B: {mean_ratio:.6f}")


def make_paired_difference_plot(df):
    plot_df = df[[
        "language",
        "seed",
        "cos_32b",
        "cos_7b_logp",
        "diff_7b_minus_32b",
    ]].copy()
    plot_df = plot_df.sort_values(["language", "seed"])

    out_csv = RESULTS_DIR / "paired_difference_by_seed.csv"
    plot_df.to_csv(out_csv, index=False)

    fig, ax = plt.subplots(figsize=(8.0, 4.8))

    x_positions = []
    x_labels = []
    y_values = []

    current_x = 0
    group_centers = []
    group_labels = []

    for lang in ["python", "csharp"]:
        sub = plot_df[plot_df["language"] == lang].sort_values("seed")
        if sub.empty:
            continue

        start_x = current_x

        for _, row in sub.iterrows():
            x_positions.append(current_x)
            x_labels.append(str(int(row["seed"])))
            y_values.append(row["diff_7b_minus_32b"])
            current_x += 1

        end_x = current_x - 1
        group_centers.append((start_x + end_x) / 2)
        group_labels.append(language_display(lang))
        current_x += 2

    ax.scatter(x_positions, y_values, s=45)
    ax.axhline(0, linewidth=1, linestyle="--")

    ax.set_ylabel("Mean cosine difference\n7B logP-selected − 32B")
    ax.set_xlabel("Seed group")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    ymin, ymax = ax.get_ylim()
    y_text = ymin - 0.12 * (ymax - ymin)

    for center, label in zip(group_centers, group_labels):
        ax.text(center, y_text, label, ha="center", va="top", fontsize=11)

    fig.subplots_adjust(bottom=0.24)

    out_png = FIGURE_DIR / "paired_difference_by_seed.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote: {out_csv}")
    print(f"Wrote: {out_png}")


def make_group_level_quality_plot(df):
    rows = []

    label_map = {
        "cos_32b": "32B single generation",
        "cos_7b_logp": "7B logP-selected",
        "cos_7b_oracle": "7B best-cosine upper bound",
    }

    for _, row in df.iterrows():
        for source_col, label in label_map.items():
            rows.append({
                "language": row["language"],
                "seed": int(row["seed"]),
                "series": label,
                "mean_cosine": row[source_col],
            })

    plot_df = pd.DataFrame(rows).sort_values(["language", "seed", "series"])

    out_csv = RESULTS_DIR / "group_level_quality_by_seed.csv"
    plot_df.to_csv(out_csv, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8), sharey=True)

    series_order = [
        "32B single generation",
        "7B logP-selected",
        "7B best-cosine upper bound",
    ]

    for ax, lang in zip(axes, ["python", "csharp"]):
        sub = plot_df[plot_df["language"] == lang].copy()
        seeds = sorted(sub["seed"].unique())
        x = np.arange(len(seeds))

        for series in series_order:
            s = sub[sub["series"] == series].sort_values("seed")
            ax.plot(
                x,
                s["mean_cosine"].to_numpy(),
                marker="o",
                linewidth=1.5,
                label=series,
            )

        ax.set_title(language_display(lang), fontsize=12)
        ax.set_xlabel("Seed group")
        ax.set_xticks(x)
        ax.set_xticklabels([str(s) for s in seeds], rotation=45, ha="right", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    axes[0].set_ylabel("Group-level mean cosine similarity")
    axes[1].legend(fontsize=9, frameon=False, loc="best")

    fig.tight_layout()

    out_png = FIGURE_DIR / "group_level_quality_by_seed.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote: {out_csv}")
    print(f"Wrote: {out_png}")


def make_runtime_ratio_plot(df):
    plot_df = df[[
        "language",
        "seed",
        "time_32b",
        "time_7b",
        "runtime_ratio_7b_over_32b_recomputed",
    ]].copy()
    plot_df = plot_df.sort_values(["language", "seed"])

    out_csv = RESULTS_DIR / "runtime_ratio_by_seed.csv"
    plot_df.to_csv(out_csv, index=False)

    fig, ax = plt.subplots(figsize=(8.0, 4.8))

    x_positions = []
    x_labels = []
    y_values = []

    current_x = 0
    group_centers = []
    group_labels = []

    for lang in ["python", "csharp"]:
        sub = plot_df[plot_df["language"] == lang].sort_values("seed")
        if sub.empty:
            continue

        start_x = current_x

        for _, row in sub.iterrows():
            x_positions.append(current_x)
            x_labels.append(str(int(row["seed"])))
            y_values.append(row["runtime_ratio_7b_over_32b_recomputed"])
            current_x += 1

        end_x = current_x - 1
        group_centers.append((start_x + end_x) / 2)
        group_labels.append(language_display(lang))
        current_x += 2

    ax.scatter(x_positions, y_values, s=45)
    ax.axhline(1.0, linewidth=1, linestyle="--")

    ax.set_ylabel("Runtime ratio\n7B repeated sampling / 32B single generation")
    ax.set_xlabel("Seed group")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    ymin, ymax = ax.get_ylim()
    y_text = ymin - 0.12 * (ymax - ymin)

    for center, label in zip(group_centers, group_labels):
        ax.text(center, y_text, label, ha="center", va="top", fontsize=11)

    fig.subplots_adjust(bottom=0.24)

    out_png = FIGURE_DIR / "runtime_ratio_by_seed.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote: {out_csv}")
    print(f"Wrote: {out_png}")


def main():
    FIGURE_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    df = load_summary()
    print_sanity_summary(df)

    make_paired_difference_plot(df)
    make_group_level_quality_plot(df)
    make_runtime_ratio_plot(df)

    print("\nDone. Generated seed-level figures and plotting CSV files.")


if __name__ == "__main__":
    main()
