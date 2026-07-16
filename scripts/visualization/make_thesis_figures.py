from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


RESULTS_DIR = Path("results")
QUALITY_CSV = RESULTS_DIR / "errorbar_plot_data.csv"
RUNTIME_CSV = RESULTS_DIR / "all_10group_statistics.csv"


def make_quality_figure():
    df = pd.read_csv(QUALITY_CSV)

    # Normalize metric names for plotting labels
    metric_label_map = {
        "32B_single": "32B single generation",
        "7B_logp_selected": "7B logP-selected",
        "7B_oracle": "7B best-cosine upper bound",
        # fallback aliases just in case
        "32B single": "32B single generation",
        "7B logP-selected": "7B logP-selected",
        "7B best-cosine upper bound": "7B best-cosine upper bound",
    }

    df["metric_label"] = df["metric"].map(metric_label_map).fillna(df["metric"])

    # Ensure no "oracle" appears in the figure
    df["metric_label"] = df["metric_label"].replace({
        "7B_oracle": "7B best-cosine upper bound"
    })

    language_order = ["python", "csharp"]
    language_display = {"python": "Python", "csharp": "C#"}
    metric_order = [
        "32B single generation",
        "7B logP-selected",
        "7B best-cosine upper bound",
    ]

    x = np.arange(len(language_order))
    width = 0.24

    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    for i, metric in enumerate(metric_order):
        sub = df[df["metric_label"] == metric].copy()
        sub["language"] = pd.Categorical(sub["language"], categories=language_order, ordered=True)
        sub = sub.sort_values("language")

        means = sub["mean_cosine"].to_numpy()
        stds = sub["std_cosine"].to_numpy()

        ax.bar(
            x + (i - 1) * width,
            means,
            width=width,
            yerr=stds,
            capsize=4,
            label=metric,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([language_display[l] for l in language_order], fontsize=11)
    ax.set_ylabel("Mean cosine similarity", fontsize=11)
    ax.tick_params(axis="y", labelsize=10)
    ax.legend(fontsize=9, frameon=False)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    pdf_path = RESULTS_DIR / "quality_cosine_comparison_errorbar.pdf"
    png_path = RESULTS_DIR / "quality_cosine_comparison_errorbar.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote: {pdf_path}")
    print(f"Wrote: {png_path}")


def make_runtime_figure():
    df = pd.read_csv(RUNTIME_CSV)

    language_order = ["python", "csharp"]
    language_display = {"python": "Python", "csharp": "C#"}

    df["language"] = pd.Categorical(df["language"], categories=language_order, ordered=True)
    df = df.sort_values("language")

    x = np.arange(len(language_order))
    width = 0.32

    mean_32b = df["mean_32b_time"].to_numpy()
    std_32b = df["std_32b_time"].to_numpy()
    mean_7b = df["mean_7b_time"].to_numpy()
    std_7b = df["std_7b_time"].to_numpy()

    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    ax.bar(
        x - width / 2,
        mean_32b,
        width=width,
        yerr=std_32b,
        capsize=4,
        label="32B single generation",
    )
    ax.bar(
        x + width / 2,
        mean_7b,
        width=width,
        yerr=std_7b,
        capsize=4,
        label="7B repeated sampling",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([language_display[l] for l in language_order], fontsize=11)
    ax.set_ylabel("Mean generation-only runtime (s)", fontsize=11)
    ax.tick_params(axis="y", labelsize=10)
    ax.legend(fontsize=9, frameon=False)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    pdf_path = RESULTS_DIR / "runtime_comparison_errorbar.pdf"
    png_path = RESULTS_DIR / "runtime_comparison_errorbar.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote: {pdf_path}")
    print(f"Wrote: {png_path}")


def main():
    if not QUALITY_CSV.exists():
        raise FileNotFoundError(f"Missing file: {QUALITY_CSV}")
    if not RUNTIME_CSV.exists():
        raise FileNotFoundError(f"Missing file: {RUNTIME_CSV}")

    make_quality_figure()
    make_runtime_figure()


if __name__ == "__main__":
    main()
