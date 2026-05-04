import argparse
import csv
import importlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_model_module(model_name):
    model_name = model_name.lower()
    if model_name not in {"hal", "mdo"}:
        raise ValueError("model must be 'hal' or 'mdo'")
    return importlib.import_module(model_name)


def load_heatmap_rows(csv_path):
    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            clean = {}
            for key, value in row.items():
                if key == "oscillating":
                    clean[key] = bool(int(float(value)))
                else:
                    clean[key] = float(value)
            rows.append(clean)
    return rows


def representative_rows_by_quartile(rows, score_key="score", include_extremes=True):
    finite_rows = [row for row in rows if np.isfinite(row.get(score_key, np.nan))]
    if len(finite_rows) < 4:
        return []

    ranked = sorted(finite_rows, key=lambda row: row[score_key])
    quartiles = np.array_split(np.arange(len(ranked)), 4)

    representatives = []
    representative_indices = set()
    for quartile_index, quartile_indices in enumerate(quartiles, start=1):
        if len(quartile_indices) == 0:
            continue
        middle_index = int(quartile_indices[len(quartile_indices) // 2])
        representatives.append((f"Q{quartile_index}", ranked[middle_index]))
        representative_indices.add(middle_index)

    if include_extremes and ranked:
        if 0 not in representative_indices:
            representatives.append(("Lowest", ranked[0]))
        if (len(ranked) - 1) not in representative_indices:
            representatives.append(("Highest", ranked[-1]))

    return representatives


def build_run_inputs(model_name, row, param1_name, param2_name, omega_default):
    model_mod = load_model_module(model_name)
    params = dict(getattr(model_mod, "params"))
    species = dict(getattr(model_mod, "species"))

    omega = float(omega_default)
    if param1_name.lower() == "omega":
        omega = float(row[param1_name])
    else:
        params[param1_name] = float(row[param1_name])

    if param2_name.lower() == "omega":
        omega = float(row[param2_name])
    else:
        params[param2_name] = float(row[param2_name])

    scaled_params, scaled_species = model_mod.scale_for_omega(params, species, omega)
    return model_mod, scaled_params, scaled_species, omega


def simulate_row(model_name, solver, row, param1_name, param2_name, omega_default, tspan):
    model_mod, scaled_params, scaled_species, omega = build_run_inputs(
        model_name, row, param1_name, param2_name, omega_default
    )
    model_builder = getattr(model_mod, model_name)
    model = model_builder(scaled_params, scaled_species, tspan)

    if solver == "ode":
        result = model.run(algorithm="ODE")[0]
    else:
        result = model.run(algorithm="SSA", number_of_trajectories=1)[0]
    return result, omega


def plot_species_for_model(model_name):
    model_mod = load_model_module(model_name)
    return [
        species_name
        for species_name in model_mod.species
        if not species_name.startswith(("g", "m"))
    ]


def make_figure(model_name, solver, param1_name, param2_name, representatives, outpath, omega_default, tspan):
    species_names = plot_species_for_model(model_name)
    n_panels = len(representatives)
    ncols = 3 if n_panels > 4 else 2
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 4.8 * nrows), sharex=True)
    axes = np.atleast_1d(axes).ravel()

    for axis, (label, row) in zip(axes, representatives):
        result, omega = simulate_row(
            model_name, solver, row, param1_name, param2_name, omega_default, tspan
        )
        time = np.asarray(result["time"], dtype=float)

        for species_name in species_names:
            axis.plot(time, result[species_name], label=species_name, linewidth=1.6)

        axis.set_title(
            "\n".join(
                [
                    f"{label} representative",
                    f"score={row['score']:.4g}, {param1_name}={row[param1_name]:.4g}",
                    f"{param2_name}={row[param2_name]:.4g}, Omega={omega:.4g}",
                ]
            ),
            fontsize=10,
        )
        axis.set_xlabel("Time")
        axis.set_ylabel("Amount")
        axis.grid(alpha=0.25)

    for axis in axes[len(representatives):]:
        axis.axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
    fig.suptitle(
        f"{model_name.upper()} {solver.upper()} trajectories for {param1_name} vs {param2_name}",
        fontsize=14,
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def process_pair_folder(pair_dir, model_name, solver, omega_default, tspan):
    csv_files = sorted(pair_dir.glob("*.csv"))
    if not csv_files:
        return False, f"no csv found in {pair_dir}"

    csv_path = csv_files[0]
    rows = load_heatmap_rows(csv_path)
    representatives = representative_rows_by_quartile(rows, include_extremes=True)
    if len(representatives) < 4:
        return False, f"not enough finite scores in {csv_path}"

    param1_name, _, param2_name = pair_dir.name.partition("_vs_")
    outpath = pair_dir / f"quartile_trajectories_{param1_name}_vs_{param2_name}.png"
    make_figure(
        model_name=model_name,
        solver=solver,
        param1_name=param1_name,
        param2_name=param2_name,
        representatives=representatives,
        outpath=outpath,
        omega_default=omega_default,
        tspan=tspan,
    )
    return True, str(outpath)


def main():
    parser = argparse.ArgumentParser(
        description="Plot representative quartile trajectories for heatmap CSV outputs."
    )
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=Path(__file__).parent / "outputs",
        help="Root directory containing outputs/{hal,mdo}/{ode,ssa}.",
    )
    parser.add_argument(
        "--omega",
        type=float,
        default=10.0,
        help="Default Omega to use when Omega is not one of the scanned parameters.",
    )
    parser.add_argument(
        "--t-end",
        type=float,
        default=500.0,
        help="Simulation end time for rerun trajectories.",
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=1250,
        help="Number of simulation points for rerun trajectories.",
    )
    args = parser.parse_args()

    tspan = np.linspace(0, args.t_end, args.num_points)

    for model_name in ("hal", "mdo"):
        for solver in ("ode", "ssa"):
            base_dir = args.outputs_root / model_name / solver
            if not base_dir.exists():
                print(f"Skipping missing directory: {base_dir}")
                continue

            pair_dirs = sorted(path for path in base_dir.iterdir() if path.is_dir() and "_vs_" in path.name)
            if not pair_dirs:
                print(f"No parameter-pair folders found in {base_dir}")
                continue

            print(f"\nScanning {base_dir}")
            for pair_dir in pair_dirs:
                ok, message = process_pair_folder(
                    pair_dir=pair_dir,
                    model_name=model_name,
                    solver=solver,
                    omega_default=args.omega,
                    tspan=tspan,
                )
                status = "saved" if ok else "skipped"
                print(f"  {status}: {message}")


if __name__ == "__main__":
    main()
