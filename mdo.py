from pathlib import Path

import gillespy2


def mdo(params: dict, species: dict, tspan) -> gillespy2.Model:
    model = gillespy2.Model(name="mdo_old")

    kb_A = gillespy2.Parameter(name="kb_A", expression=params["kb_A"])
    ku_A = gillespy2.Parameter(name="ku_A", expression=params["ku_A"])
    kb_AA = gillespy2.Parameter(name="kb_AA", expression=params["kb_AA"])
    ku_AA = gillespy2.Parameter(name="ku_AA", expression=params["ku_AA"])
    k0_mA = gillespy2.Parameter(name="k0_mA", expression=params["k0_mA"])
    kA_mA = gillespy2.Parameter(name="kA_mA", expression=params["kA_mA"])
    kAA_mA = gillespy2.Parameter(name="kAA_mA", expression=params["kAA_mA"])
    kdm = gillespy2.Parameter(name="kdm", expression=params["kdm"])
    kd_A = gillespy2.Parameter(name="kd_A", expression=params["kd_A"])
    kAA = gillespy2.Parameter(name="kAA", expression=params["kAA"])
    kAA_r = gillespy2.Parameter(name="kAA_r", expression=params["kAA_r"])
    kd_AA = gillespy2.Parameter(name="kd_AA", expression=params["kd_AA"])
    translate = gillespy2.Parameter(name="translate", expression=params.get("translate", 1))
    model.add_parameter([
        kb_A, ku_A, kb_AA, ku_AA,
        k0_mA, kA_mA, kAA_mA,
        kdm, kd_A, kAA, kAA_r, kd_AA,
        translate,
    ])

    g0A = gillespy2.Species(name="g0A", initial_value=species["g0A"])
    gA_A = gillespy2.Species(name="gA_A", initial_value=species["gA_A"])
    gAA_A = gillespy2.Species(name="gAA_A", initial_value=species["gAA_A"])
    mA = gillespy2.Species(name="mA", initial_value=species["mA"])
    A = gillespy2.Species(name="A", initial_value=species["A"])
    AA = gillespy2.Species(name="AA", initial_value=species["AA"])
    model.add_species([g0A, gA_A, gAA_A, mA, A, AA])

    A_binds = gillespy2.Reaction(
        name="A_binds",
        reactants={"g0A": 1, "A": 1},
        products={"gA_A": 1, "A": 1},
        rate=kb_A,
    )
    A_unbinds = gillespy2.Reaction(
        name="A_unbinds",
        reactants={"gA_A": 1},
        products={"g0A": 1},
        rate=ku_A,
    )
    AA_binds = gillespy2.Reaction(
        name="AA_binds",
        reactants={"g0A": 1, "AA": 1},
        products={"gAA_A": 1, "AA": 1},
        rate=kb_AA,
    )
    AA_unbinds = gillespy2.Reaction(
        name="AA_unbinds",
        reactants={"gAA_A": 1},
        products={"g0A": 1},
        rate=ku_AA,
    )
    transcribe_basal = gillespy2.Reaction(
        name="transcribe_basal",
        reactants={"g0A": 1},
        products={"g0A": 1, "mA": 1},
        rate=k0_mA,
    )
    transcribe_active = gillespy2.Reaction(
        name="transcribe_active",
        reactants={"gA_A": 1},
        products={"gA_A": 1, "mA": 1},
        rate=kA_mA,
    )
    transcribe_blocked = gillespy2.Reaction(
        name="transcribe_blocked",
        reactants={"gAA_A": 1},
        products={"gAA_A": 1, "mA": 1},
        rate=kAA_mA,
    )
    degrade_mA = gillespy2.Reaction(
        name="degrade_mA",
        reactants={"mA": 1},
        products={},
        rate=kdm,
    )
    translate_A = gillespy2.Reaction(
        name="translate_A",
        reactants={"mA": 1},
        products={"mA": 1, "A": 1},
        rate=translate,
    )
    degrade_A = gillespy2.Reaction(
        name="degrade_A",
        reactants={"A": 1},
        products={},
        rate=kd_A,
    )
    dimerize_AA = gillespy2.Reaction(
        name="dimerize_AA",
        reactants={"A": 2},
        products={"AA": 1},
        rate=kAA,
    )
    dissociate_AA = gillespy2.Reaction(
        name="dissociate_AA",
        reactants={"AA": 1},
        products={"A": 2},
        rate=kAA_r,
    )
    degrade_AA = gillespy2.Reaction(
        name="degrade_AA",
        reactants={"AA": 1},
        products={},
        rate=kd_AA,
    )

    model.add_reaction([
        A_binds, A_unbinds,
        AA_binds, AA_unbinds,
        transcribe_basal, transcribe_active, transcribe_blocked,
        degrade_mA, translate_A, degrade_A,
        dimerize_AA, dissociate_AA, degrade_AA,
    ])

    model.timespan(tspan)
    return model


params = {
    "ku_A": 102.55322170476641,
    "kb_A": 2.1757611847099145,
    "ku_AA": 0.02395013519193025,
    "kb_AA": 1.8098246394764124,
    "k0_mA": 0.06024499630715723,
    "kA_mA": 50.896459257858226,
    "kAA_mA": 0.010469256896384104,
    "kdm": 0.9171826901262857,
    "kd_A": 0.45027499914339975,
    "kAA": 0.0014427583086,
    "kAA_r": 1.9960803370105718e-06,
    "kd_AA": 0.07062971823089285,
    "translate": 1,
}

species = {
    "g0A": 1,
    "gA_A": 0,
    "gAA_A": 0,
    "mA": 0,
    "A": 0,
    "AA": 0,
}


def scale_for_omega(params: dict, species: dict, omega: float) -> tuple[dict, dict]:
    scaled_params = {
        "kb_A": params["kb_A"] / omega,
        "kb_AA": params["kb_AA"] / omega,
        "k0_mA": params["k0_mA"] * omega,
        "kA_mA": params["kA_mA"] * omega,
        "kAA_mA": params["kAA_mA"] * omega,
        "kAA": params["kAA"] / omega,
        "ku_A": params["ku_A"],
        "ku_AA": params["ku_AA"],
        "kdm": params["kdm"],
        "kd_A": params["kd_A"],
        "kAA_r": params["kAA_r"],
        "kd_AA": params["kd_AA"],
        "translate": params["translate"],
    }

    scaled_species = {
        "g0A": species["g0A"],
        "gA_A": species["gA_A"],
        "gAA_A": species["gAA_A"],
        "mA": round(species["mA"] * omega),
        "A": round(species["A"] * omega),
        "AA": round(species["AA"] * omega),
    }

    return scaled_params, scaled_species


if __name__ == "__main__":
    import numpy as np
    import matplotlib.pyplot as plt

    from spectral import compute_power_spectrum, oscillation_score

    omega = 1
    params_scaled, species_scaled = scale_for_omega(params, species, omega)
    tspan = gillespy2.TimeSpan.linspace(t=5000, num_points=5001)
    model = mdo_old(params_scaled, species_scaled, tspan)
    results = model.run(algorithm="ODE", number_of_trajectories=1)
    result = results[0]

    time = np.asarray(result["time"], dtype=float)
    signal = np.asarray(result["A"], dtype=float)
    start = int(len(time) * 0.5)
    dt = float(np.mean(np.diff(time[start:])))
    freqs, pxx = compute_power_spectrum(signal[start:], 1.0 / dt)
    oscillating, dominant_freq, score = oscillation_score(freqs[1:], pxx[1:])

    print(f"Oscillating: {oscillating}, dominant frequency: {dominant_freq}, score: {score}")
    print(f"Late A range: {np.min(signal[start:])} to {np.max(signal[start:])}")

    plt.figure(figsize=(10, 6))
    plt.plot(time, result["A"], label="A")
    plt.plot(time, result["AA"], label="AA", linestyle="--")
    plt.xlabel("Time")
    plt.ylabel("Amount")
    plt.title("Old MDO GillesPy2 ODE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(__file__).parent / "mdo_old_simulation_ode.png", dpi=200)

    plt.figure(figsize=(8, 5))
    plt.plot(freqs, pxx)
    plt.xlabel("Frequency")
    plt.ylabel("Power")
    plt.title("Old MDO GillesPy2 ODE power spectrum")
    if oscillating:
        plt.axvline(dominant_freq, color="r", linestyle="--", label=f"{dominant_freq:.4g}")
        plt.legend()
    plt.tight_layout()
    plt.savefig(Path(__file__).parent / "mdo_old_power_spectrum_ode.png", dpi=200)

