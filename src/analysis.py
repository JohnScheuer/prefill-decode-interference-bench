import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

PLOTS = Path("plots")
PLOTS.mkdir(exist_ok=True)


def _save(fig, name):
    path = PLOTS / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved -> {path}")


def run_analysis(dfs):
    summary = dfs["summary"]

    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.max_columns", 50)
    pd.set_option("display.width", 200)

    print("\n=== Summary ===")
    print(summary.to_string(index=False))

    models = sorted(summary["model"].unique())

    # Plot 1 — TTFT inflation median vs prompt_len
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 5), sharey=True)
    if len(models) == 1:
        axes = [axes]

    for ax, model in zip(axes, models):
        sub = summary[summary["model"] == model]
        for batch_size in sorted(sub["decode_batch_size"].unique()):
            s = sub[sub["decode_batch_size"] == batch_size].sort_values("prompt_len")
            ax.plot(
                s["prompt_len"], s["ttft_inflation_median"],
                marker="o", linewidth=2, label=f"batch={batch_size}",
            )
            ax.fill_between(
                s["prompt_len"],
                s["ttft_inflation_mean"] - s["ttft_inflation_std"].fillna(0),
                s["ttft_inflation_mean"] + s["ttft_inflation_std"].fillna(0),
                alpha=0.12,
            )

        ax.axhline(1.0, color="black", linestyle="--", alpha=0.3)
        ax.set_title(model.split("/")[-1])
        ax.set_xlabel("prompt_len")
        ax.set_ylabel("TTFT inflation (hot / cold)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("TTFT inflation vs prompt length")
    fig.tight_layout()
    _save(fig, "01_ttft_inflation.png")

    # Plot 2 — TTFT penalty in ms
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 5), sharey=True)
    if len(models) == 1:
        axes = [axes]

    for ax, model in zip(axes, models):
        sub = summary[summary["model"] == model]
        for batch_size in sorted(sub["decode_batch_size"].unique()):
            s = sub[sub["decode_batch_size"] == batch_size].sort_values("prompt_len")
            ax.plot(
                s["prompt_len"], s["ttft_penalty_ms_median"],
                marker="o", linewidth=2, label=f"batch={batch_size}",
            )

        ax.axhline(0.0, color="black", linestyle="--", alpha=0.3)
        ax.set_title(model.split("/")[-1])
        ax.set_xlabel("prompt_len")
        ax.set_ylabel("TTFT penalty (ms)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Absolute TTFT penalty vs prompt length")
    fig.tight_layout()
    _save(fig, "02_ttft_penalty_ms.png")

    # Plot 3 — decode slowdown (secondary metric)
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 5), sharey=True)
    if len(models) == 1:
        axes = [axes]

    for ax, model in zip(axes, models):
        sub = summary[summary["model"] == model]
        for batch_size in sorted(sub["decode_batch_size"].unique()):
            s = sub[sub["decode_batch_size"] == batch_size].sort_values("prompt_len")
            ax.plot(
                s["prompt_len"], s["decode_slowdown"],
                marker="o", linewidth=2, label=f"batch={batch_size}",
            )

        ax.axhline(1.0, color="black", linestyle="--", alpha=0.3)
        ax.set_title(model.split("/")[-1])
        ax.set_xlabel("prompt_len")
        ax.set_ylabel("decode_slowdown (secondary)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Decode slowdown (secondary metric)")
    fig.tight_layout()
    _save(fig, "03_decode_slowdown_secondary.png")

    # Plot 4 — wall overlap efficiency
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 5), sharey=True)
    if len(models) == 1:
        axes = [axes]

    for ax, model in zip(axes, models):
        sub = summary[summary["model"] == model]
        for batch_size in sorted(sub["decode_batch_size"].unique()):
            s = sub[sub["decode_batch_size"] == batch_size].sort_values("prompt_len")
            ax.plot(
                s["prompt_len"], s["wall_overlap_efficiency"],
                marker="o", linewidth=2, label=f"batch={batch_size}",
            )

        ax.axhline(1.0, color="black", linestyle="--", alpha=0.3)
        ax.set_title(model.split("/")[-1])
        ax.set_xlabel("prompt_len")
        ax.set_ylabel("serial / co-located wall")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Co-located wall-clock efficiency")
    fig.tight_layout()
    _save(fig, "04_wall_overlap_efficiency.png")

    print("\n=== TTFT pollution (primary result) ===")
    print(summary[[
        "model", "prompt_len", "decode_batch_size",
        "cold_prefill_ms_median", "hot_prefill_ms_median",
        "ttft_inflation_median", "ttft_penalty_ms_median",
        "ttft_inflation_std",
    ]].to_string(index=False))

    print("\n=== Worst TTFT inflation cases ===")
    worst = summary.sort_values("ttft_inflation_median", ascending=False).head(12)
    print(worst[[
        "model", "prompt_len", "decode_batch_size",
        "ttft_inflation_mean", "ttft_inflation_median", "ttft_inflation_std",
        "ttft_penalty_ms_mean", "ttft_penalty_ms_median"
    ]].to_string(index=False))

    print("\n=== Interpretation note ===")
    print(
        "Values below 1.0x TTFT inflation should be interpreted as measurement noise floor, "
        "not as evidence that co-location improves prefill. The stable signal is the set of "
        "cases with TTFT inflation significantly above 1.0, especially for longer prompts."
    )
