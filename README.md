# Stochastic Dynamics of Minimal Gene Regulatory Oscillators

Brief description of the core files and how to run them.

## Files

### hal.py
Defines the HAL GillesPy2 model, default parameters/species, and Omega scaling.

How to use:
- Run directly to generate a demo stochastic simulation plot.

### mdo.py
Defines the MDO GillesPy2 model, default parameters/species, and Omega scaling.

How to use:
- Run directly to generate demo ODE plots and a power spectrum.

### robustness_parallel.py
Runs parallel heatmap sweeps over parameter pairs and saves score heatmaps plus CSV/NPZ data.

Arguments:
- --model: hal or mdo (default: hal)
- --solver: ssa or ode (default: ssa)
- --grid-points: heatmap resolution per axis (default: 20)
- --n-runs: trajectories per bin (default: 10)
- --omega: Omega scaling (default: 10)
- --workers: worker count (default: CPU count)
- --backend: process, thread, or serial (default: process)

### plot_default_model_comparison.py
Simulates default ODE and SSA trajectories for HAL/MDO, plots trajectories and power spectra, and annotates scores.


Arguments:
- --model: hal, mdo, or both (default: both)
- --omega: Omega scaling (default: 100)
- --t-end: simulation end time (default: 500)
- --num-points: number of time points (default: 1250)
- --target: target species for scoring (default: A)
- --outdir: output directory (default: outputs/default_comparisons)

### plot_heatmap_score_bargraph.py
Builds a bar graph summary of heatmap CSVs, reporting the fraction of bins above a score threshold for ODE vs SSA.

Arguments:
- --outputs-root: root outputs directory (default: outputs)
- --model: hal or mdo (default: hal)
- --threshold: score threshold (default: 0.4)
- --out: optional output image path (default: derived from model/threshold)

### plot_quartile_trajectories.py
Reruns representative trajectories for each heatmap quartile plus lowest/highest score bins.

Arguments:
- --outputs-root: root outputs directory (default: outputs)
- --omega: default Omega when Omega is not a scanned parameter (default: 10)
- --t-end: simulation end time (default: 500)
- --num-points: number of time points (default: 1250)

## Setup

1. Create a Python environment.
2. Install dependencies from requirements.txt.

Outputs are written under outputs/ by default.
