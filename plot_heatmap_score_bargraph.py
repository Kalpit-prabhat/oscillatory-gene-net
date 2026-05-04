import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_fraction_above_threshold(csv_path, threshold):
    total = 0
    above = 0

    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            score = float(row["score"])
            if np.isfinite(score):
                total += 1
                if score > threshold:
                    above += 1

    return (above / total) if total else np.nan


def prettify_pair_label(pair_name):
    left, _, right = pair_name.partition("_vs_")
    return f"{left} vs {right}"


def collect_model_summary(model_dir, threshold):
    summaries = {}

    for solver in ("ode", "ssa"):
        solver_dir = model_dir / solver
        if not solver_dir.exists():
            summaries[solver] = {}
            continue

        solver_summary = {}
        for pair_dir in sorted(path for path in solver_dir.iterdir() if path.is_dir() and "_vs_" in path.name):
            csv_files = sorted(pair_dir.glob("*.csv"))
            if not csv_files:
                continue
            solver_summary[pair_dir.name] = load_fraction_above_threshold(csv_files[0], threshold)
        summaries[solver] = solver_summary

    pair_order = sorted(set(summaries["ode"]) | set(summaries["ssa"]))
    return summaries, pair_order


def plot_summary(model_name, summaries, pair_order, threshold, outpath):
    ode_vals = [summaries["ode"].get(pair, np.nan) for pair in pair_order]
    ssa_vals = [summaries["ssa"].get(pair, np.nan) for pair in pair_order]

    x = np.arange(len(pair_order))
    width = 0.36

    fig, ax = plt.subplots(figsize=(max(10, len(pair_order) * 2.2), 6))
    ax.bar(x - width / 2, ode_vals, width, label="ODE", color="#1f77b4")
    ax.bar(x + width / 2, ssa_vals, width, label="SSA", color="#d62728")

    ax.set_xticks(x)
    ax.set_xticklabels([prettify_pair_label(pair) for pair in pair_order], rotation=15, ha="right")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel(f"Fraction of bins with score > {threshold:g}")
    ax.set_title(f"{model_name.upper()} robustness summary")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot ODE vs SSA bar graphs from saved heatmap CSVs."
    )
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=Path(__file__).parent / "outputs",
        help="Root outputs directory containing model/solver/pair folders.",
    )
    parser.add_argument(
        "--model",
        choices=["hal", "mdo"],
        default="hal",
        help="Which model folder under outputs to summarize.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4,
        help="Score threshold used to count robust bins.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output image path.",
    )
    args = parser.parse_args()

    model_dir = args.outputs_root / args.model
    summaries, pair_order = collect_model_summary(model_dir, args.threshold)
    if not pair_order:
        raise SystemExit(f"No heatmap CSV folders found under {model_dir}")

    outpath = args.out or (model_dir / f"{args.model}_score_bargraph_threshold_{args.threshold:g}.png")
    plot_summary(args.model, summaries, pair_order, args.threshold, outpath)
    print(f"Saved summary plot to {outpath}")


if __name__ == "__main__":
    main()
