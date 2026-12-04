"""Compare two reflecting strips as they cool at fixed charge density."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import holograpy as hp
import numpy as np
from holograpy.spectral._maxwell import _transport_geometry
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.special import roots_legendre

from ..paths import DATA, read_json, write_json
from . import charged_transport as wavelength

WORK = wavelength.WORK / "fixed_density"
W = wavelength.WIDTH
K = (8, 16)
A = 0.003


def flat_charge(T, mu):
    """Return the charge density of the straight reference strip at T and mu."""
    p = hp.Parameters(T=T, mu=mu, W=W)
    return mu / (p.gF2 * hp.RNReference.from_parameters(p).zh)


TARGET = flat_charge(1, 5)


def reference_mu(T):
    """Find the chemical potential that holds the flat-strip density fixed as T varies."""
    return brentq(lambda mu: flat_charge(T, mu) - TARGET, 0, 10, xtol=1e-14)


def spectral(T, fine=False):
    """Predict the resistance per squared height of both walls at the target density.

    Near the crossing, fine=True gives the denser wave-number sampling and radial fit.
    """
    mu = reference_mu(T)
    path = WORK / f"spectrum_T{T:g}_{'fine' if fine else 'base'}.json"
    if path.exists():
        samples = read_json(path)
    elif T == 1:
        samples = wavelength.cold_spectrum()
    else:
        step = 0.5 if fine else 1.0
        waves = np.unique(
            np.r_[
                np.arange(3, 24.1, step),
                8 / T,
                16 / T,
                np.arange(26, 42, 2),
                45,
                50,
                60,
            ]
        )
        orders = (25, 20, 16) if fine else (20, 16, 12)
        samples = [
            hp.planar_response(float(q), orders, chemical_potential=mu / T)
            for q in waves
        ]
        write_json(path, samples)
    q, s = np.array([(r["q_over_T"], r["S_over_eta"]) for r in samples]).T
    weight = PchipInterpolator(np.r_[0, q], np.r_[4, s])
    coeff = []
    for k in K:
        Q = np.hypot(k, np.arange(0, W * T * q[-1] / np.pi + 1, 2) * np.pi / W)
        Q = Q[Q / T <= q[-1]]
        geom = (k / Q) ** 4
        geom[0] *= 0.5
        coeff.append(k * k / (2 * W**2 * mu**2) * 8 / W * (geom @ weight(Q / T)))
    return {
        "T": T,
        "mu": mu,
        "rho": flat_charge(T, mu),
        "C": coeff,
        "ratio": coeff[1] / coeff[0],
    }


def observed_density(background):
    """Charge per mean channel width, integrated at the horizon, where the
    conserved flux gives the same total as at the AdS boundary.
    """
    grid = background.grid
    edges = np.asarray(grid.channel.transverse_breaks) * (grid.width / 2)
    lo, hi = edges[:-1], edges[1:]
    nodes, weights = roots_legendre(16)
    half_patch = (hi - lo)[:, None] / 2
    y = ((lo + hi)[:, None] / 2 + half_patch * nodes).ravel()
    quadrature = (half_patch * weights).ravel()
    sample = SimpleNamespace(
        x=grid.x, Dx=grid.Dx, r=np.array([0.0]), y=y, logical_y=2 * y / grid.width
    )
    # The tagged solver's internal interpolator includes the warped-map Jacobian
    horizon, fields = _transport_geometry(
        background.problem, background.fields, 1, 1, len(grid.x), target_grid=sample
    )
    log_z, log_x, log_y, log_v = fields[[1, 2, 3, 7], 0]
    p = background.parameters
    rho_ref = p.mu / (p.gF2 * background.problem.reference.zh)
    charge = rho_ref * horizon.h[:, None] * np.exp((log_x + log_y) / 2 + log_v - log_z)
    return (charge.mean(axis=0) @ quadrature) * (2 if grid.half else 1) / grid.width


def resolved(T, k, degree, amplitude=A):
    """Tune mu to the target density before comparing two transport resolutions."""
    nx = 17
    runs = WORK if amplitude == A else WORK / f"height{amplitude:g}"
    stage = runs / f"T{T:g}_k{k}_p{degree}"
    result = stage / "direct.json"
    if result.exists():
        return read_json(result)
    old = wavelength.weak_background(k, amplitude, 14, nx)
    mu = reference_mu(T)
    slope = (flat_charge(T, mu + 1e-5) - flat_charge(T, mu - 1e-5)) / 2e-5
    trace = []
    seed = old / "background.npz"
    original = WORK / stage.name / "direct.json"
    if amplitude != A and original.exists():
        start = read_json(original)["trace"][-1]
        seed = Path(start["folder"]) / "background.npz"
    lower_order = runs / f"T{T:g}_k{k}_p12" / "direct.json"
    if degree > 12 and T != 1 and lower_order.exists():
        start = read_json(lower_order)["trace"][-1]
        seed = Path(start["folder"]) / "background.npz"
        mu = start["mu"]
    for i in range(4):
        if T == 1 and i == 0 and degree == 14:
            folder = old
        else:
            folder = wavelength.equilibrate(
                stage / f"step{i}_mu{mu:.16g}",
                width=W,
                height=amplitude,
                k=k,
                T=T,
                mu_over_T=mu / T,
                degree=degree,
                nx=nx,
                seed=seed,
            )
        checks = read_json(folder / "checks.json")
        if not checks["root_converged"] or not checks["accepted_background"]:
            raise ValueError(f"Equilibrium audit failed at {folder}")
        background = hp.load_background(folder / "background.npz").require_accepted()
        parameters = background.parameters
        np.testing.assert_allclose(
            [
                parameters.T,
                parameters.mu,
                2 * np.pi / background.grid.length,
                parameters.W,
            ],
            [T, mu, k, W],
            rtol=1e-12,
        )
        charge = observed_density(background)
        trace.append({"mu": mu, "charge": charge, "folder": str(folder)})
        if abs(charge / TARGET - 1) < 2e-9:
            break
        if i:
            slope = (charge - trace[-2]["charge"]) / (mu - trace[-2]["mu"])
        mu -= (charge - TARGET) / slope
        seed = folder / "background.npz"
    else:
        raise ValueError(f"Charge calibration failed: {trace}")
    coarse = wavelength.measure_transport(background, folder, amplitude, 19, 70)
    fine = wavelength.measure_transport(background, folder, amplitude, 25, 90)
    mesh_change = coarse["C"] / fine["C"] - 1
    if abs(mesh_change) > 1e-5:
        raise ValueError(
            f"Resistance changes by {mesh_change:.3g} between grids at {folder}"
        )
    row = {
        "T": T,
        "k": k,
        "degree": degree,
        "trace": trace,
        "transport": fine,
        "coarse_transport": coarse,
        "mesh_change": mesh_change,
    }
    write_json(result, row)
    return row


def report():
    """Save the crossing along with the equilibrium-order and half-height checks."""
    temperatures = (1, 1.2, 1.4, 1.5, 1.6, 1.65, 1.66, 1.67, 1.7, 1.8, 2)
    predicted = [spectral(t, fine=t >= 1.6) for t in temperatures]
    curve = PchipInterpolator(temperatures, [r["ratio"] for r in predicted])
    crossing = brentq(lambda t: curve(t) - 1, 1.6, 1.7)
    controls = [resolved(1.67, k, 12) for k in K]
    direct = []
    for t in (1, 1.6, 1.65, 1.67, 1.8, 2):
        rows = []
        for k in K:
            degree = 14 if t in (1, 1.67) else 12
            rows.append(resolved(t, k, degree))
        coarse, fine = rows
        direct.append(
            {
                "T": t,
                "ratio": fine["transport"]["C"] / coarse["transport"]["C"],
                "coarse": coarse,
                "fine": fine,
            }
        )
    lower_grid = controls[1]["transport"]["C"] / controls[0]["transport"]["C"]
    cold = wavelength.cold_spectrum()
    viscous = wavelength.coefficients(16, cold)[1] / wavelength.coefficients(8, cold)[1]
    result = {
        "rho": TARGET,
        "amplitude": A,
        "width": W,
        "crossing": crossing,
        "viscous_ratio": viscous,
        "comparison_grid_ratio_at_1p67": lower_grid,
        "prediction": predicted,
        "direct": direct,
    }
    result["controls"] = {
        "grid_at_1p67": controls,
        "grid_at_2": [resolved(2, k, 14) for k in K],
        "half_height_at_2": [resolved(2, k, 12, amplitude=A / 2) for k in K],
        "half_height_refined_at_2": [resolved(2, k, 14, amplitude=A / 2) for k in K],
    }
    write_json(DATA / "fixed_density_crossing.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--temperature", type=float)
    p.add_argument("--fine", action="store_true")
    p.add_argument("--wall", type=int, choices=K)
    p.add_argument("--degree", type=int, default=12)
    p.add_argument("--height", type=float, default=A)
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    if a.report:
        print(json.dumps(report(), indent=2))
        sys.exit()
    if a.temperature is None or a.temperature <= 0:
        p.error("Supply a positive temperature or --report")
    if a.height <= 0:
        p.error("Supply a positive ripple height")
    if a.wall:
        out = resolved(a.temperature, a.wall, a.degree, a.height)
    else:
        out = spectral(a.temperature, a.fine)
    print(json.dumps(out), flush=True)
