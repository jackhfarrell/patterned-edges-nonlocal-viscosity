"""Data for the six supplemental tables."""

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre

from . import response
from .dirac_termination import wall_drag
from .edge_estimates import ENTHALPY, slip, wall_share, zigzag
from .paths import DATA, read_json, write_json


def activation():
    """Tabulate activation slopes at the paper's k/T values for each mirror-wall model."""
    x = np.array([10.0, 15, 20, 30])
    spectra = {
        "holographic": response.holographic_stress(),
        **{
            label: response.kinetic_stress(ell)
            for label, ell in (
                ("1/pi", response.MATCHED),
                ("1.5", 1.5),
                ("10", 10),
                ("100", 100),
            )
        },
        "free": response.free_stress,
    }
    values = {
        label: response.activation(response.attenuation(stress), x)
        for label, stress in spectra.items()
    }
    return [
        dict(k_over_T=wave, **{label: a[i] for label, a in values.items()})
        for i, wave in enumerate(x)
    ]


def short_texture():
    """Tabulate the short-texture drag from the continuum and bound bands."""
    nodes, weights = roots_legendre(300)
    t = (nodes + 1) / 2
    waves = 200 * t**2
    measure = 2 / (np.pi * ENTHALPY) * 200 * t * weights
    rows = []
    for theta in (0, np.pi / 12, np.pi / 6, np.pi / 4, np.pi / 2):
        if theta == np.pi / 2:
            continuum, bound = measure @ [zigzag(k) for k in waves], 0
        else:
            continuum, bound = measure @ np.array(
                [wall_drag(k, theta, 140, 60) for k in waves]
            )
        rows.append(
            {
                "fluid": "Dirac",
                "theta_over_pi": theta / np.pi,
                "continuum": continuum,
                "bound": bound,
                "total": continuum + bound,
            }
        )
    stress = response.holographic_stress()
    moment = 4 * quad(lambda k: k**3 * stress(k), 0, 110, limit=400)[0]
    rows.append(
        {
            "fluid": "holographic",
            "theta_over_pi": 0,
            "continuum": None,
            "bound": None,
            "total": 5 * moment / (64 * np.pi**2),
        }
    )
    return rows


def graphene():
    """Estimate slip in micrometres and heat loss for the graphene edges in Table S3."""
    rows = []
    for c in (1, 0.2, 0.15, 0.1, 0):
        for height, xi in ((1, 10), (3, 20)):
            for temperature in (60, 100):
                b = slip(np.arccos(c), height, xi, 1.5, temperature)
                share, _ = wall_share(b, 1.5, temperature, width=1.0, lmr=1.5)
                rows.append(
                    {
                        "cos_theta": c,
                        "rms_nm": height,
                        "xi_nm": xi,
                        "T_K": temperature,
                        "slip_um": b,
                        "heat_loss_percent": 100 * share,
                    }
                )
    return rows


def resistance():
    """Tabulate the simulated and predicted resistance per height squared at fixed density."""
    report = read_json(DATA / "fixed_density_crossing.json")
    clean = {row["T"]: row["C"] for row in report["prediction"]}
    rows = []
    for row in report["direct"]:
        temperature = row["T"]
        for i, (k, label) in enumerate(((8, "coarse"), (16, "fine"))):
            predicted = clean[temperature][i]
            simulated = row[label]["transport"]["C"]
            rows.append(
                {
                    "T_over_T0": temperature,
                    "k_over_T0": k,
                    "clean": predicted,
                    "simulation": simulated,
                    "residual_percent": 100 * (simulated / predicted - 1),
                }
            )
    return rows


def generate():
    """Write the six supplemental table datasets."""
    walls = read_json(DATA / "wall-sweeps.json")
    write_json(
        DATA / "supplement-tables.json",
        {
            "activation": activation(),
            "edges": short_texture(),
            "graphene": graphene(),
            "random": walls["random"]["rows"],
            "steep": [row for row in walls["steep"] if row["accepted"]],
            "res": resistance(),
        },
    )
