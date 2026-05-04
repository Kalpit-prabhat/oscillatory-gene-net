import gillespy2

def hal(params: list, species: list, tspan) -> gillespy2.Model:
    model = gillespy2.Model(name="hal")

    # Parameters
    kb_A = gillespy2.Parameter(name="kb_A", expression=params["kb_A"])
    ku_A = gillespy2.Parameter(name="ku_A", expression=params["ku_A"])
    k0_mA = gillespy2.Parameter(name="k0_mA", expression=params["k0_mA"])
    kA_mA = gillespy2.Parameter(name="kA_mA", expression=params["kA_mA"])
    k0_mB = gillespy2.Parameter(name="k0_mB", expression=params["k0_mB"])
    kdm = gillespy2.Parameter(name="kdm", expression=params["kdm"])
    kd_A = gillespy2.Parameter(name="kd_A", expression=params["kd_A"])
    kd_B = gillespy2.Parameter(name="kd_B", expression=params["kd_B"])
    kAB = gillespy2.Parameter(name="kAB", expression=params["kAB"])
    kAB_r = gillespy2.Parameter(name="kAB_r", expression=params["kAB_r"])
    kd_AB = gillespy2.Parameter(name="kd_AB", expression=params["kd_AB"])
    translate = gillespy2.Parameter(name="translate", expression=params.get("translate", 1))
    model.add_parameter([kb_A, ku_A, k0_mA, kA_mA, k0_mB, kdm, kd_A, kd_B, kAB, kAB_r, kd_AB, translate])

    # Species
    gA = gillespy2.Species(name="gA", initial_value=species["gA"])
    gAA = gillespy2.Species(name="gAA", initial_value=species["gAA"])
    gB = gillespy2.Species(name="gB", initial_value=species["gB"])
    mA = gillespy2.Species(name="mA", initial_value=species["mA"])
    mB = gillespy2.Species(name="mB", initial_value=species["mB"])
    A = gillespy2.Species(name="A", initial_value=species["A"])
    B = gillespy2.Species(name="B", initial_value=species["B"])
    AB = gillespy2.Species(name="AB", initial_value=species["AB"])
    model.add_species([gA, gAA, gB, mA, mB, A, B, AB])

    # Reactions
    A_gA_bind = gillespy2.Reaction(name="A_gA_bind", reactants={"gA": 1, "A": 1}, products={"gAA": 1, "A": 1}, rate=kb_A)
    A_gA_unbind = gillespy2.Reaction(name="A_gA_unbind", reactants={"gAA": 1}, products={"gA": 1}, rate=ku_A)
    mA_transcribe_basal = gillespy2.Reaction(name="mA_transcribe_basal", reactants={"gA": 1}, products={"gA": 1, "mA": 1}, rate=k0_mA)
    mA_transcribe_repressed = gillespy2.Reaction(name="mA_transcribe_repressed", reactants={"gAA": 1}, products={"gAA": 1, "mA": 1}, rate=kA_mA)
    mB_transcribe = gillespy2.Reaction(name="mB_transcribe", reactants={"gB": 1}, products={"gB": 1, "mB": 1}, rate=k0_mB)
    mA_degrade = gillespy2.Reaction(name="mA_degrade", reactants={"mA": 1}, products={}, rate=kdm)
    mB_degrade = gillespy2.Reaction(name="mB_degrade", reactants={"mB": 1}, products={}, rate=kdm)
    B_translate = gillespy2.Reaction(name="B_translate", reactants={"mB": 1}, products={"mB": 1, "B": 1}, rate=translate)
    A_translate = gillespy2.Reaction(name="A_translate", reactants={"mA": 1}, products={"mA": 1, "A": 1}, rate=translate)
    A_degrade = gillespy2.Reaction(name="A_degrade", reactants={"A": 1}, products={}, rate=kd_A)
    B_degrade = gillespy2.Reaction(name="B_degrade", reactants={"B": 1}, products={}, rate=kd_B)
    AB_dimerize = gillespy2.Reaction(name="AB_dimerize", reactants={"A": 1, "B": 1}, products={"AB": 1}, rate=kAB)
    AB_dissociate = gillespy2.Reaction(name="AB_dissociate", reactants={"AB": 1}, products={"A": 1, "B": 1}, rate=kAB_r)
    AB_degrade = gillespy2.Reaction(name="AB_degrade", reactants={"AB": 1}, products={}, rate=kd_AB)
    model.add_reaction([A_gA_bind, A_gA_unbind, mA_transcribe_basal, mA_transcribe_repressed, mB_transcribe, mA_degrade, mB_degrade, A_translate, B_translate, A_degrade, B_degrade, AB_dimerize, AB_dissociate, AB_degrade])

    model.timespan(tspan)
    return model

params = {
    "ku_A": 0.0965577,
    "kb_A": 0.0118218,
    "k0_mA": 4.09771,
    "kA_mA": 0.315826,
    "kdm": 0.1,
    "k0_mB": 2.43078,
    "kd_A": 0.01,
    "kAB": 1.94822,
    "kAB_r": 0.0138555,
    "kd_B": 0.0192531,
    "kd_AB": 0.5,
    "translate": 1,   # as specified in Appendix C (sets timescale)
}
species = {
    "gA": 1,
    "gAA": 0,
    "gB": 1,
    "mA": 0,
    "mB": 0,
    "A": 0,
    "B": 0,
    "AB": 0,
}

def scale_for_omega(params: dict, species: dict, omega: float) -> tuple[dict, dict]:
    scaled_params = {
        # Gene binding (gene × scalable protein → product)
        "kb_A":      params["kb_A"]      / omega,

        # Transcription (gene copy = 1, doesn't scale with omega)
        "k0_mA":     params["k0_mA"]     * omega,
        "kA_mA":     params["kA_mA"]     * omega,
        "k0_mB":     params["k0_mB"]     * omega,

        # Second-order between two scalable species
        "kAB":       params["kAB"]       / omega,

        # First-order (all unchanged)
        "ku_A":      params["ku_A"],
        "kdm":       params["kdm"],
        "kd_A":      params["kd_A"],
        "kd_B":      params["kd_B"],
        "kAB_r":     params["kAB_r"],
        "kd_AB":     params["kd_AB"],
        "translate": params["translate"],
    }

    scaled_species = {
        # Gene copy numbers: discrete, do NOT scale
        "gA":  species["gA"],
        "gAA": species["gAA"],
        "gB":  species["gB"],

        # All other species: scale with Ω
        "mA":  round(species["mA"]  * omega),
        "mB":  round(species["mB"]  * omega),
        "A":   round(species["A"]   * omega),
        "B":   round(species["B"]   * omega),
        "AB":  round(species["AB"]  * omega),
    }

    return scaled_params, scaled_species

Omega = 100

if __name__ == "__main__":
    params_scaled, species_scaled = scale_for_omega(params, species, Omega)

    tspan = gillespy2.TimeSpan.linspace(t=1000, num_points=1001)

    model = hal(params_scaled, species_scaled, tspan)
    results = model.run(number_of_trajectories=1)

    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 6))
    for i in range(len(results)):
        plt.plot(results[i]["time"][100:], results[i]["A"][100:], label=f"A Trajectory {i+1}")
        plt.plot(results[i]["time"][100:], results[i]["B"][100:], label=f"B Trajectory {i+1}", linestyle='--')
        plt.plot(results[i]["time"][100:], results[i]["AB"][100:], label=f"AB Trajectory {i+1}", linestyle=':')
    plt.xlabel("Time")
    plt.ylabel("Number of A molecules")
    plt.title("Stochastic Simulation of HAL Model")
    plt.legend()
    plt.savefig("hal_simulation.png")