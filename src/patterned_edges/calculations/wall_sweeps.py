"""Resolve random and steep walls near charge neutrality."""

import numpy as np
from scipy.interpolate import CubicSpline

from .. import response
from ..paths import DATA, read_json, write_json
from .neutral_channel import coefficients, equilibrium

OUT = DATA / "wall-sweeps.json"
TEMPERATURES = (1.5, 1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.13, 0.1)
CONTROL_TEMPERATURES = (1.0, 0.35, 0.1)


def transport(path, width):
    """Fit the heat and charge flows over the central third of the mean channel width."""
    check = read_json(path.parent / "checks.json")
    entries = coefficients(path, width / 6)
    return {
        "UU": entries["UU"],
        "JJ": entries["JJ"],
        "parabola": entries["parabola"],
        "uniform": entries["uniform"],
        "grid_change": entries["grid_change"],
        "accepted": check["accepted_background"],
        "einstein": check["dense"]["einstein_max"],
        "tail": check["fourier_relative_tail"],
    }


def random_wall(stress, modulus, label, temperatures, nx, height=1.0, reverse=False):
    """Cool one fixed random wall and compare it with second-order theory.

    stress is in units of 4 eta and modulus is the neutral conformal correction.
    As controls, height rescales the reference rms height, and reverse flips the
    displacement to expose any terms odd in the height.
    """
    k0, rms = 0.5, 0.03 * height
    wave = k0 * np.arange(1, 9)
    power = np.exp(-(wave**2) / 2)
    amplitudes = np.sqrt(2 * rms**2 * power / power.sum())
    phases = np.random.default_rng(1).uniform(0, 2 * np.pi, 8)
    if reverse:
        phases += np.pi
    cosines = amplitudes * np.cos(phases)
    sines = -amplitudes * np.sin(phases)
    weights = amplitudes**2 * wave**3
    classical_weights = amplitudes**2 * wave / 2
    rows = []
    for T in temperatures:
        width = max(12.0, 6 / T)
        path = equilibrium(
            f"random_{label}_T{T}_p10_x{nx}",
            T,
            k0,
            cosines,
            sines,
            width,
            10,
            nx,
            mu=0.01,
        )
        result = transport(path, width)
        if not result["accepted"]:
            raise ValueError(f"Unresolved random wall {path.parent}")
        scaled_width = width * T
        eta = (4 * np.pi * T / 3) ** 2
        viscous = (
            eta
            * weights
            @ [response.strip_sum(np.ones_like, k / T, scaled_width) for k in wave]
        )
        theory = (
            eta
            * weights
            @ [response.strip_sum(stress, k / T, scaled_width) for k in wave]
        )
        width_theory = classical_weights @ [
            1 / np.tanh(k * width / 2) + mod_strip(modulus, k / T, scaled_width)
            for k in wave
        ]
        rows.append(
            dict(
                T=T,
                width=width,
                **result,
                UU_over_visc=result["UU"] / viscous,
                theory=theory / viscous,
                JJ_over_classical=result["JJ"] / classical_weights.sum(),
                JJ_theory=width_theory / classical_weights.sum(),
            )
        )
    return {
        "k0": k0,
        "rms": rms,
        "amplitudes": amplitudes.tolist(),
        "phases": phases.tolist(),
        "rows": rows,
    }


def mod_strip(kernel, k, width):
    """Project the conformal correction onto the strip modes, using thermal k and width."""
    p = 2 * np.pi * np.arange(4000) / width
    q = np.hypot(k, p)
    return (
        16
        * k**3
        * np.sum(np.where(p == 0, 1, 2) / width * kernel(q) * (k**2 - p**2) / q**6)
    )


def steep_wall(stress, modulus):
    """Compare resolved drag and width loss with the classical curves at k/T=2 and 6."""
    classical = read_json(DATA / "strong_walls.json")
    stokes = CubicSpline(classical["stokes_ka"], np.log(classical["factorized"]))
    ohmic = CubicSpline(classical["ohm_ka"], classical["ohm"])
    rows = []
    for kT in (2, 6):
        seed, width = None, 6.0 * kT
        for ka, order, nx in (
            (0.05, 10, 17),
            (0.3, 10, 17),
            (0.6, 12, 25),
            (0.75, 12, 33),
            (0.9, 12, 41),
        ):
            name = f"steep_kT{kT}_W{width:g}_ka{ka}_p{order}_x{nx}"
            seed = equilibrium(
                name, 1 / kT, 1.0, (ka,), (0.0,), width, order, nx, mu=0.01, seed=seed
            )
            if (kT, ka) == (6, 0.9):
                order = 14
                seed = equilibrium(
                    "steep_kT6_W36_ka0.9_p14_x41",
                    1 / kT,
                    1.0,
                    (ka,),
                    (0.0,),
                    width,
                    order,
                    nx,
                    mu=0.01,
                    seed=seed,
                )
            checks = read_json(seed.parent / "checks.json")
            if (kT, ka) == (6, 0.9) and not checks["accepted_background"]:
                # The supplement reports this failed refinement and omits its drag
                rows.append(
                    {
                        "k_over_T": kT,
                        "width": width,
                        "ka": ka,
                        "order": order,
                        "nx": nx,
                        "accepted": False,
                        "einstein": checks["dense"]["einstein_max"],
                        "tail": checks["fourier_relative_tail"],
                    }
                )
                continue
            result = transport(seed, width)
            if (kT, ka) != (6, 0.9) and not result["accepted"]:
                raise ValueError(f"Unresolved steep wall {seed.parent}")
            scaled_width = width / kT
            attenuation = response.strip_sum(stress, kT, scaled_width)
            eta = (4 * np.pi / (3 * kT)) ** 2
            rows.append(
                dict(
                    k_over_T=kT,
                    width=width,
                    ka=ka,
                    order=order,
                    nx=nx,
                    **result,
                    attenuation=attenuation,
                    UU_over_second=result["UU"] / (eta * ka**2 * attenuation),
                    stokes_rule=np.exp(stokes(ka)),
                    JJ_over_classical=result["JJ"] / (ka**2 / 2),
                    ohm=float(ohmic(ka)),
                    mod=mod_strip(modulus, kT, scaled_width),
                )
            )
    return rows


def generate():
    """Write the random- and steep-wall sweeps."""
    stress = response.holographic_stress()
    modulus = response.modulus_kernel()
    write_json(
        OUT,
        {
            "random": random_wall(stress, modulus, "main", TEMPERATURES, 49),
            "random_coarse": random_wall(stress, modulus, "grid", TEMPERATURES, 33),
            "random_half_height": random_wall(
                stress, modulus, "half", CONTROL_TEMPERATURES, 49, height=0.5
            ),
            "random_reversed": random_wall(
                stress, modulus, "reversed", CONTROL_TEMPERATURES, 49, reverse=True
            ),
            "steep": steep_wall(stress, modulus),
        },
    )
