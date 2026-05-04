import argparse
import importlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

from scoring import trajectory_oscillation_score


def load_model_module(model_name):
    model_name = model_name.lower()
    if model_name not in {"hal", "mdo"}:
        raise ValueError("model must be 'hal' or 'mdo'")
    return importlib.import_module(model_name)


def non_gene_species(model_name):
    model_mod = load_model_module(model_name)
    return [name for name in model_mod.species if not name.startswith("g")]


def scale_result_for_plot(result, species_names, omega):
    scaled = {"time": np.asarray(result["time"], dtype=float)}
    for name in species_names:
        scaled[name] = np.asarray(result[name], dtype=float) / omega
    return scaled


def simulate(model_name, solver, omega, t_end, num_points):
    model_mod = load_model_module(model_name)
    model_builder = getattr(model_mod, model_name)
    params_scaled, species_scaled = model_mod.scale_for_omega(
        dict(model_mod.params), dict(model_mod.species), omega
    )
    tspan = np.linspace(0, t_end, num_points)
    model = model_builder(params_scaled, species_scaled, tspan)

    if solver == "ode":
        result = model.run(algorithm="ODE")[0]
    else:
        result = model.run(algorithm="SSA", number_of_trajectories=1)[0]
    return result


def compute_spectrum(result, target, omega, drop_fraction):
    time = np.asarray(result["time"], dtype=float)
    signal = np.asarray(result[target], dtype=float) / omega

    start = int(len(time) * drop_fraction)
    time = time[start:]
    signal = signal[start:]
    if len(time) < 8:
        return np.array([]), np.array([])

    dt = float(np.mean(np.diff(time)))
    if dt <= 0:
        return np.array([]), np.array([])

    fs = 1.0 / dt
    freqs, psd = welch(signal - np.mean(signal), fs=fs, nperseg=min(1024, len(signal) // 2))
    if len(freqs) > 1:
        freqs = freqs[1:]
        psd = psd[1:]
    return freqs, psd


def plot_panel(ax, result_scaled, species_names, title, y_label):
    time = result_scaled["time"]
    styles = ["-", "--", ":", "-."]
    for idx, species_name in enumerate(species_names):
        ax.plot(
            time,
            result_scaled[species_name],
            label=species_name,
            linewidth=1.8,
            linestyle=styles[idx % len(styles)],
        )
    ax.set_title(title)
    ax.set_xlabel("time")
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.25)


def annotate_score(ax, result, omega, target):
    osc, freq, score = trajectory_oscillation_score(result, target=target, omega=omega)
    ax.text(
        0.03,
        0.95,
        f"score={score:.3f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=11,
        bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none"},
    )


def make_figure(model_name, omega, t_end, num_points, target, outpath):
    species_names = non_gene_species(model_name)
    ode_result = simulate(model_name, "ode", omega, t_end, num_points)
    ssa_result = simulate(model_name, "ssa", omega, t_end, num_points)

    ode_scaled = scale_result_for_plot(ode_result, species_names, omega)
    ssa_scaled = scale_result_for_plot(ssa_result, species_names, omega)

    ode_freqs, ode_psd = compute_spectrum(ode_result, target, omega, drop_fraction=0.1)
    ssa_freqs, ssa_psd = compute_spectrum(ssa_result, target, omega, drop_fraction=0.1)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    plot_panel(
        axes[0, 0],
        ode_scaled,
        species_names,
        f"{model_name.upper()} ODE trajectory",
        "amount / Ω",
    )
    annotate_score(axes[0, 0], ode_result, omega, target)

    plot_panel(
        axes[0, 1],
        ssa_scaled,
        species_names,
        f"{model_name.upper()} SSA trajectory",
        "amount / Ω",
    )
    annotate_score(axes[0, 1], ssa_result, omega, target)

    axes[1, 0].plot(ode_freqs, ode_psd, color="#1f77b4", linewidth=2.0)
    axes[1, 0].set_title(f"{model_name.upper()} ODE power spectrum")
    axes[1, 0].set_xlabel("frequency")
    axes[1, 0].set_ylabel("PSD")
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].plot(ssa_freqs, ssa_psd, color="#d62728", linewidth=2.0)
    axes[1, 1].set_title(f"{model_name.upper()} SSA power spectrum")
    axes[1, 1].set_xlabel("frequency")
    axes[1, 1].set_ylabel("PSD")
    axes[1, 1].grid(alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 6), frameon=False)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot default HAL/MDO ODE-vs-SSA trajectories and power spectra."
    )
    parser.add_argument("--model", choices=["hal", "mdo", "both"], default="both")
    parser.add_argument("--omega", type=float, default=100.0)
    parser.add_argument("--t-end", type=float, default=500.0)
    parser.add_argument("--num-points", type=int, default=1250)
    parser.add_argument("--target", default="A")
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path(__file__).parent / "outputs" / "default_comparisons",
    )
    args = parser.parse_args()

    model_names = ["hal", "mdo"] if args.model == "both" else [args.model]
    for model_name in model_names:
        outpath = args.outdir / f"{model_name}_default_ode_ssa_comparison.png"
        make_figure(
            model_name=model_name,
            omega=args.omega,
            t_end=args.t_end,
            num_points=args.num_points,
            target=args.target,
            outpath=outpath,
        )
        print(f"Saved figure to {outpath}")


if __name__ == "__main__":
    main()
