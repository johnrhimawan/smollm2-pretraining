"""Draw the report's training figures from the loss logs kept in paper/data/.

    python scripts/plot_training.py

The logs are copies of each run's ``log.jsonl``, kept in the repository because
the scratch filesystem deletes the originals after 60 days.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER = Path(__file__).resolve().parent.parent / "paper"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": MUTED,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.titlesize": 9,
        "axes.titlelocation": "left",
        "pdf.fonttype": 42,
    }
)


def series(name: str, key: str) -> tuple[list[int], list[float]]:
    records = [json.loads(line) for line in (PAPER / "data" / f"{name}.jsonl").open()]
    points = [(r["step"], r[key]) for r in records if key in r]
    return [p[0] for p in points], [p[1] for p in points]


def figure_pilot(path: Path, prefix: str, rates: list[str], y_limits: tuple[float, float]) -> None:
    styles = {
        "3e-4": (r"$3\times10^{-4}$", BLUE),
        "6e-4": (r"$6\times10^{-4}$", ORANGE),
        "1.2e-3": (r"$1.2\times10^{-3}$", AQUA),
    }
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0))
    for name in rates:
        label, color = styles[name]
        steps, loss = series(f"{prefix}-lr{name}", "val_loss")
        axes[0].plot(steps[1:], loss[1:], color=color, linewidth=1.5, marker="o", markersize=3)
        steps, norm = series(f"{prefix}-lr{name}", "grad_norm")
        axes[1].plot(steps, norm, color=color, linewidth=1.0, label=label)
    axes[0].set_title("Validation loss")
    axes[0].set_ylim(*y_limits)
    axes[1].set_title("Gradient norm before clipping")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("Update")
        ax.axvline(500, color=MUTED, linewidth=0.6, linestyle=":")
    legend = fig.legend(
        *axes[1].get_legend_handles_labels(),
        title="Peak learning rate",
        ncols=3,
        loc="lower center",
        frameon=False,
        labelcolor=INK,
    )
    for handle in legend.legend_handles:
        handle.set_linewidth(2.5)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def figure_run(path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6))
    steps, train = series("360m", "train_loss")
    tokens = [s * 524288 / 1e9 for s in steps]
    axes[0].plot(tokens, train, color=BLUE, linewidth=0.5, alpha=0.5, label="Training, one update")
    steps, val = series("360m", "val_loss")
    axes[0].plot(
        [s * 524288 / 1e9 for s in steps[1:]],
        val[1:],
        color=ORANGE,
        linewidth=1.5,
        marker="o",
        markersize=2.5,
        label="Validation, 1M tokens",
    )
    axes[0].set_ylim(2.6, 4.6)
    axes[0].set_title("Loss (nats per token)")
    axes[0].legend(frameon=False, labelcolor=INK)
    steps, lr = series("360m", "lr")
    axes[1].plot(
        [s * 524288 / 1e9 for s in steps], [1e4 * x for x in lr], color=BLUE, linewidth=1.5
    )
    axes[1].set_title(r"Learning rate ($\times10^{-4}$)")
    axes[1].set_ylim(0, 6.5)
    for ax in axes:
        ax.set_xlabel("Training tokens (billions)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_scaling(path: Path) -> None:
    """Validation loss of both models against training tokens, and the 1.7B training loss."""
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8))
    for name, label, color in [("1.7b", "1.7B", BLUE), ("360m", "360M", ORANGE)]:
        steps, val = series(name, "val_loss")
        tokens = [s * 524288 / 1e9 for s in steps[1:]]
        axes[0].plot(tokens, val[1:], color=color, linewidth=1.5, label=label)
    axes[0].set_xscale("log")
    axes[0].set_xticks([0.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"])
    axes[0].set_ylim(2.3, 4.2)
    axes[0].set_title("Validation loss, 1M tokens (nats per token)")
    axes[0].legend(frameon=False, labelcolor=INK)
    steps, train = series("1.7b", "train_loss")
    axes[1].plot([s * 524288 / 1e9 for s in steps], train, color=BLUE, linewidth=0.4, alpha=0.6)
    axes[1].axvline(40007 * 524288 / 1e9, color=MUTED, linewidth=0.6, linestyle=":")
    axes[1].set_ylim(2.2, 3.4)
    axes[1].set_title("1.7B training loss, one update")
    for ax in axes:
        ax.set_xlabel("Training tokens (billions)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    figures = PAPER / "figures"
    figure_pilot(figures / "train_pilot.pdf", "pilot", ["3e-4", "6e-4", "1.2e-3"], (3.5, 7.0))
    figure_pilot(figures / "train_pilot_1.7b.pdf", "pilot-1.7b", ["3e-4", "6e-4"], (3.4, 6.5))
    figure_run(figures / "train_run.pdf")
    figure_scaling(figures / "train_scaling.pdf")
