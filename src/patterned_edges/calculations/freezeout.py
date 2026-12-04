"""Find the activation energy of one ripple at charge neutrality."""

import itertools
import json

import numpy as np

from .. import response
from ..paths import DATA, write_json
from .neutral_channel import entries, equilibrium, solve

OUT = DATA / "freezeout_neutral.json"


def measure(x, height, width, order, nx, stress, half_plane):
    """Cool one ripple at fixed geometry, with k=1 and T=1/x.

    The drag, fitted from the flow, is compared with the finite-strip and
    half-plane predictions, both of which take the clean stress in units of 4 eta.
    """
    k = 1.0
    temperature = k / x
    name = f"freezeout_x{x}_a{height:g}_W{width:g}_p{order}_n{nx}"
    path = equilibrium(name, temperature, k, (height,), (0.0,), width, order, nx)
    checks = json.loads((path.parent / "checks.json").read_text())
    if not checks["accepted_background"]:
        raise ValueError(f"Unresolved equilibrium at {name}")
    fine = solve(path, 33, 90)
    central = entries(fine, width / 6)
    narrower = entries(fine, width / 8)
    coarse = entries(solve(path, 25, 70), width / 6)
    drag = central["UU"]
    eta = (4 * np.pi * temperature / 3) ** 2
    attenuation = drag / (eta * height**2 * k**3)
    if not np.isfinite(attenuation) or attenuation <= 0:
        raise ValueError(f"Invalid drag at {name}")
    return {
        "x": x,
        "T": temperature,
        "eta": eta,
        "Gamma_UU": drag,
        "attenuation": attenuation,
        "strip_prediction": response.strip_sum(stress, x, width * temperature),
        "half_plane_prediction": float(half_plane(x)),
        "horizon_grid_change": abs(coarse["UU"] / drag - 1),
        "fit_window_change": abs(narrower["UU"] / drag - 1),
        "parabola_residual": central["parabola"],
        "einstein_max": checks["dense"]["einstein_max"],
        "junction_max": checks["dense"]["junction_max"],
        "fourier_tail": checks["fourier_relative_tail"],
    }


def rates(rows):
    """Estimate Delta_k/k from the slope of log drag between adjacent k/T, taking
    the same secant through the strip prediction so that the intervals match.
    """
    values = []
    for left, right in itertools.pairwise(rows):
        step = right["x"] - left["x"]
        values.append(
            {
                "x_left": left["x"],
                "x_right": right["x"],
                "x_mid": (left["x"] + right["x"]) / 2,
                "delta_over_k": np.log(left["attenuation"] / right["attenuation"])
                / step,
                "theory_secant": np.log(
                    left["strip_prediction"] / right["strip_prediction"]
                )
                / step,
            }
        )
    return values


def main():
    """Write the mirror-ripple sweep and its controls."""
    stress = response.holographic_stress()
    half_plane = response.attenuation(stress)
    controls = (8, 10, 12)
    series = {}
    for label, height, width, order, nx, temperatures in (
        ("main", 0.05, 60, 10, 13, range(2, 16)),
        ("half_height", 0.025, 60, 10, 13, controls),
        ("refined", 0.05, 60, 12, 17, controls),
        ("wide", 0.05, 90, 10, 13, controls),
    ):
        rows = []
        for x in temperatures:
            row = measure(x, height, width, order, nx, stress, half_plane)
            rows.append(row)
            print(label, x, f"Gamma / visc = {row['attenuation']:.9f}", flush=True)
        series[label] = {
            "ka": height,
            "kW": width,
            "order": order,
            "nx": nx,
            "rows": rows,
            "rates": rates(rows),
        }
    # Use the same temperature intervals for the main run and the controls
    baseline = rates([row for row in series["main"]["rows"] if row["x"] in controls])
    output = dict(
        k=1.0,
        mu=0.0,
        **series.pop("main"),
        control_baseline_rates=baseline,
        controls=series,
    )
    write_json(OUT, output)


if __name__ == "__main__":
    main()
