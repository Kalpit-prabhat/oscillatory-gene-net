import argparse
import importlib
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from scoring import *


def load_model_module(model_name):
	model_name = model_name.lower()
	if model_name not in {"hal", "mdo"}:
		raise ValueError("model must be 'hal' or 'mdo'")
	return importlib.import_module(model_name)


def _run_heatmap_bin(task):
	(
		i,
		j,
		param1_name,
		param1_value,
		param2_name,
		param2_value,
		model_name,
		base_params,
		base_species,
		solver,
		omega,
		n_runs,
		tspan,
		target_species,
	) = task

	model_mod = load_model_module(model_name)
	model_builder = getattr(model_mod, model_name)
	scale_for_omega_fn = getattr(model_mod, "scale_for_omega")

	local_omega = omega
	p = dict(base_params)

	if param1_name.lower() == "omega":
		local_omega = float(param1_value)
	else:
		p[param1_name] = float(param1_value)

	if param2_name.lower() == "omega":
		local_omega = float(param2_value)
	else:
		p[param2_name] = float(param2_value)

	params_scaled, species_scaled = scale_for_omega_fn(p, base_species, local_omega)
	model = model_builder(params_scaled, species_scaled, tspan)

	run_scores = []
	run_freqs = []
	run_oscillating = []
	for _ in range(n_runs):
		if solver == "ode":
			result = model.run(algorithm="ODE")
		else:
			result = model.run(algorithm="SSA", number_of_trajectories=1)
		osc, freq, score = trajectory_oscillation_score(result[0], target=target_species, omega=local_omega)
		run_scores.append(score)
		run_oscillating.append(bool(osc))
		run_freqs.append(freq if osc and np.isfinite(freq) and freq > 0 else np.nan)

	score = np.nanmedian(run_scores)
	freq = np.nanmedian(run_freqs) if np.any(np.isfinite(run_freqs)) else 0.0
	is_oscillating = bool(np.any(run_oscillating))
	return i, j, score, freq, is_oscillating, local_omega


def run_heatmap(
	param1_name,
	param1_vals,
	param2_name,
	param2_vals,
	model_name,
	base_params,
	base_species,
	solver="ssa",
	omega=10,
	n_runs=30,
	tspan=np.linspace(0, 500, 1250),
	target_species="A",
	n_workers=None,
	backend="process",
):

	scores = np.zeros((len(param1_vals), len(param2_vals)))
	freqs = np.zeros_like(scores)
	oscillating = np.zeros_like(scores, dtype=bool)

	n_workers = os.cpu_count() if n_workers is None else int(n_workers)
	backend = backend.lower()
	total_bins = len(param1_vals) * len(param2_vals)

	print(
		f"Computing heatmap: {param1_name} vs {param2_name} | "
		f"grid {len(param1_vals)}x{len(param2_vals)} | runs={n_runs} | "
		f"backend={backend} | workers={n_workers}"
	)

	tasks = [
		(
			i,
			j,
			param1_name,
			float(v1),
			param2_name,
			float(v2),
			model_name,
			base_params,
			base_species,
			solver,
			float(omega),
			int(n_runs),
			tspan,
			target_species,
		)
		for i, v1 in enumerate(param1_vals)
		for j, v2 in enumerate(param2_vals)
	]

	if n_workers <= 1 or backend == "serial":
		for done, task in enumerate(tasks, start=1):
			i, j, score, freq, is_oscillating, local_omega = _run_heatmap_bin(task)
			scores[i, j] = score
			freqs[i, j] = freq if is_oscillating else 0.0
			oscillating[i, j] = is_oscillating
			print(
				f"  bin {done}/{total_bins}: {param1_name}={param1_vals[i]:.6g}, "
				f"{param2_name}={param2_vals[j]:.6g}, Omega={local_omega:.6g}, "
				f"score={score:.3g}, freq={freq:.6g}"
			)
		return scores, freqs, oscillating

	if backend == "thread":
		executor_cls = ThreadPoolExecutor
	elif backend == "process":
		executor_cls = ProcessPoolExecutor
	else:
		raise ValueError("backend must be 'process', 'thread', or 'serial'")

	with executor_cls(max_workers=n_workers) as executor:
		futures = [executor.submit(_run_heatmap_bin, task) for task in tasks]
		for done, future in enumerate(as_completed(futures), start=1):
			i, j, score, freq, is_oscillating, local_omega = future.result()
			scores[i, j] = score
			freqs[i, j] = freq if is_oscillating else 0.0
			oscillating[i, j] = is_oscillating
			print(
				f"  bin {done}/{total_bins}: {param1_name}={param1_vals[i]:.6g}, "
				f"{param2_name}={param2_vals[j]:.6g}, Omega={local_omega:.6g}, "
				f"score={score:.3g}, freq={freq:.6g}"
			)

	return scores, freqs, oscillating


def save_heatmap_data(scores, freqs, oscillating, param1_vals, param2_vals, param1_name, param2_name, outpath):
	outpath = Path(outpath)
	outpath.parent.mkdir(parents=True, exist_ok=True)

	param1_vals = np.asarray(param1_vals, dtype=float)
	param2_vals = np.asarray(param2_vals, dtype=float)
	scores = np.asarray(scores, dtype=float)
	freqs = np.asarray(freqs, dtype=float)
	oscillating = np.asarray(oscillating, dtype=bool)

	np.savez(
		outpath.with_suffix(".npz"),
		param1_name=param1_name,
		param2_name=param2_name,
		param1_vals=param1_vals,
		param2_vals=param2_vals,
		scores=scores,
		freqs=freqs,
		oscillating=oscillating,
	)

	rows = []
	for i, v1 in enumerate(param1_vals):
		for j, v2 in enumerate(param2_vals):
			rows.append((v1, v2, scores[i, j], oscillating[i, j]))

	header = f"{param1_name},{param2_name},score,oscillating"
	np.savetxt(
		outpath.with_suffix(".csv"),
		rows,
		delimiter=",",
		header=header,
		comments="",
		fmt=["%.18e", "%.18e", "%.18e", "%d"],
	)


def _log_edges(values):
	values = np.asarray(values, dtype=float)
	if values.ndim != 1 or len(values) == 0:
		raise ValueError("Heatmap parameter values must be a non-empty 1D array")
	if np.any(values <= 0):
		raise ValueError("Log-scale heatmaps require strictly positive parameter values")
	if np.any(np.diff(values) <= 0):
		raise ValueError("Heatmap parameter values must be strictly increasing")

	if len(values) == 1:
		return np.array([values[0] / np.sqrt(10.0), values[0] * np.sqrt(10.0)])

	log_values = np.log10(values)
	log_edges = np.empty(len(values) + 1)
	log_edges[1:-1] = 0.5 * (log_values[:-1] + log_values[1:])
	log_edges[0] = log_values[0] - 0.5 * (log_values[1] - log_values[0])
	log_edges[-1] = log_values[-1] + 0.5 * (log_values[-1] - log_values[-2])
	return 10 ** log_edges


def plot_score_heatmap(scores, param1_vals, param2_vals, param1_name, param2_name, outpath):
	x_edges = _log_edges(param2_vals)
	y_edges = _log_edges(param1_vals)

	score_path = Path(outpath).with_name(f"{Path(outpath).stem}_score.png")

	fig_score, ax_score = plt.subplots(figsize=(7, 5))
	score_mesh = ax_score.pcolormesh(x_edges, y_edges, scores, shading="auto", cmap="inferno")
	ax_score.set_xscale("log")
	ax_score.set_yscale("log")
	ax_score.set_xlim(x_edges[0], x_edges[-1])
	ax_score.set_ylim(y_edges[0], y_edges[-1])
	ax_score.set_xlabel(param2_name)
	ax_score.set_ylabel(param1_name)
	ax_score.set_title("Oscillation score")
	fig_score.colorbar(score_mesh, ax=ax_score, label="score")
	fig_score.tight_layout()
	fig_score.savefig(score_path, dpi=200)
	plt.close(fig_score)


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Run robustness heatmaps for HAL or MDO (parallel).")
	parser.add_argument("--model", choices=["hal", "mdo"], default=os.getenv("MODEL", "hal"))
	parser.add_argument("--solver", choices=["ssa", "ode"], default=os.getenv("SOLVER", "ssa"))
	parser.add_argument("--grid-points", type=int, default=int(os.getenv("GRID_POINTS", "20")))
	parser.add_argument("--n-runs", type=int, default=int(os.getenv("N_RUNS", "10")))
	parser.add_argument("--omega", type=float, default=float(os.getenv("OMEGA", "10")))
	parser.add_argument("--workers", type=int, default=int(os.getenv("N_WORKERS", os.getenv("WORKERS", str(os.cpu_count() or 1)))))
	parser.add_argument("--backend", choices=["process", "thread", "serial"], default=os.getenv("PARALLEL_BACKEND", "process"))
	args = parser.parse_args()

	model_mod = load_model_module(args.model)
	base_params = getattr(model_mod, "params")
	base_species = getattr(model_mod, "species")

	if args.model == "hal":
		pairs = [
			# ("Omega", 1e-6, 100, "kb_A", 1e-6, 1),
			# ("kb_A", 1e-6, 1, "ku_A", 1e-5, 10),
			# ("kAB", 1e-3, 100, "kd_A", 1e-4, 1),
			# ("kdm", 1e-3, 10, "kd_A", 1e-4, 1.0),
			("k0_mA", 1e-3, 100, "kA_mA", 1e-3, 100),
		]
	else:
		pairs = [
			("Omega",  1e-5,     100,  "ku_AA",  1e-3,  0.5),
			("ku_AA",  1e-3,  0.5,   "kd_AA",  1e-3,  0.3),
			("kAA",    1e-5,  2.0,   "kd_AA",  1e-3,  1),
			("kdm",    0.05,  100,   "kd_A",   1e-3,  100),
		]

	out_dir = Path(__file__).parent / "outputs" / f"{args.model}" / f"{args.solver}"
	out_dir.mkdir(parents=True, exist_ok=True)

	for param1, p1_min, p1_max, param2, p2_min, p2_max in pairs:
		print(f"\nStarting pair {param1} vs {param2}")
		p1_vals = np.logspace(np.log10(p1_min), np.log10(p1_max), args.grid_points)
		p2_vals = np.logspace(np.log10(p2_min), np.log10(p2_max), args.grid_points)

		scores, freqs, oscillating = run_heatmap(
			param1,
			p1_vals,
			param2,
			p2_vals,
			args.model,
			base_params,
			base_species,
			solver=args.solver,
			omega=args.omega,
			n_runs=args.n_runs,
			n_workers=args.workers,
			backend=args.backend,
		)

		pair_dir = out_dir / f"{param1}_vs_{param2}"
		pair_dir.mkdir(parents=True, exist_ok=True)
		outpath = pair_dir / f"heatmap_{param1}_vs_{param2}.png"
		save_heatmap_data(scores, freqs, oscillating, p1_vals, p2_vals, param1, param2, outpath)
		plot_score_heatmap(scores, p1_vals, p2_vals, param1, param2, outpath)
		print(f"Saved score heatmap and data to {pair_dir}")
