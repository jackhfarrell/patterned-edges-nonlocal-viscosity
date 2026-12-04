"""Solve charged strips and drive their horizons with a fixed electric field."""

from pathlib import Path
from tempfile import TemporaryDirectory

import holograpy as hp
import numpy as np
from scipy.interpolate import PchipInterpolator

from ..paths import RESULTS, read_json, write_json

WORK = RESULTS / "charged_roughness_wavelength"
WIDTH = 6
ETA_OVER_RHO2 = 0.04


def equilibrate(
    folder, *, width, height, k, T, mu_over_T, degree, nx, seed=None, cell=False
):
    """Return the run directory once the equilibrium passes its physical checks.

    The strong-wall case, with its shorter ripple period, takes cell=True, and
    a seed checkpoint, if one exists, gives Newton's method its starting fields.
    """
    checks = folder / "checks.json"
    checkpoint = folder / "background.npz"
    if (
        checks.is_file()
        and checkpoint.is_file()
        and read_json(checks)["accepted_background"]
    ):
        return folder
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as temporary:
        from .charged_equilibrium import solve_strip

        report = solve_strip(
            Path(temporary),
            width=width,
            height=height,
            k=k,
            T=T,
            mu=T * mu_over_T,
            degree=degree,
            nx=nx,
            cell=cell,
            seed=seed if seed is not None and seed.is_file() else None,
        )
        if not read_json(report)["accepted_background"]:
            raise ValueError(
                f"Equilibrium audit failed for {folder}\n{report.read_text()}"
            )
        folder.mkdir(exist_ok=True)
        # Write the checks last so we can spot an incomplete save
        for name in ("background.npz", "checks.json"):
            (report.parent / name).replace(folder / name)
    return folder


def weak_background(k, amplitude, degree, nx, seed=None):
    """Return the background directory for a shallow ripple at T=1 and mu/T=5."""
    return equilibrate(
        WORK / f"W6_a{amplitude:g}_b0_p{degree}_x{nx}_k{k:g}_T1_layers",
        width=WIDTH,
        height=amplitude,
        k=k,
        T=1,
        mu_over_T=5,
        degree=degree,
        nx=nx,
        seed=seed,
    )


def coefficients(k, spec):
    """Return the spectral and Stokes predictions for resistance divided by height squared."""
    waves, stress = np.array([(r["q_over_T"], r["S_over_eta"]) for r in spec]).T
    response = PchipInterpolator(np.r_[0, waves], np.r_[4, stress], extrapolate=False)
    transverse = np.arange(0, waves[-1] * WIDTH / np.pi + 1, 2) * np.pi / WIDTH
    q = np.hypot(k, transverse)
    keep = q <= waves[-1]
    weights = (k / q[keep]) ** 4
    weights[0] *= 0.5
    z = k * WIDTH / 2
    scale = ETA_OVER_RHO2 * k**2 / (2 * WIDTH**2)
    return (
        scale * (8 / WIDTH) * (weights @ response(q[keep])),
        scale * 4 * k * (1 / np.tanh(z) + z / np.sinh(z) ** 2),
    )


def measure_transport(background, folder, amplitude, nx, ny):
    """Measure isothermal resistance per unit length under a unit electric field."""
    cache = folder / f"driven_current_x{nx}_y{ny}.json"
    if cache.exists():
        return read_json(cache)
    flow = hp.driven_current(
        background,
        longitudinal_points=nx,
        transverse_intervals=ny,
        rtol=2e-8,
        maxiter=2500,
    )
    if flow.info:
        raise ValueError(
            f"Driven current failed at {folder} on the {nx} x {ny} grid "
            f"(residual {flow.residual_norm:.3g}, tolerance {flow.tolerance:.3g})"
        )
    current = float(np.mean(flow.current[0] @ flow.grid.integration_weights))
    if not np.isfinite(current) or current <= 0:
        raise ValueError(f"Invalid section current at {folder} on the {nx} x {ny} grid")
    # Normalize leakage by the mean longitudinal current density
    current_error = flow.current_variation / current
    wall_error = flow.wall_leakage * flow.grid.width / current
    errors = np.array([flow.power_mismatch, current_error, wall_error])
    if not np.isfinite(errors).all() or np.any(errors > [1e-5, 1e-6, 1e-6]):
        raise ValueError(
            f"Power or charge balance failed at {folder} on the {nx} x {ny} grid "
            f"(power {flow.power_mismatch:.3g}, current {current_error:.3g}, "
            f"wall leakage {wall_error:.3g})"
        )
    result = {
        "current": current,
        "per_length": 1 / current,
        "C": 1 / (current * amplitude**2),
        "power_error": flow.power_mismatch,
        "current_variation": current_error,
        "wall_leakage": wall_error,
        "longitudinal_points": nx,
        "transverse_intervals": ny,
        "iterations": flow.iterations,
    }
    write_json(cache, result)
    print(result, flush=True)
    return result


def cold_spectrum():
    """Combine the clean spectra at mu/T=5, using the finer fit where grids overlap."""
    base = np.r_[0.05, np.arange(0.5, 24.5, 0.5), 27, 30, 35, 40, 50, 60, 80]
    refined = np.r_[np.arange(4, 24.25, 0.25), np.arange(25, 41)]
    even = [np.hypot(k, 2 * np.pi * np.arange(25) / WIDTH) for k in (0.125, 0.25, 0.5)]
    path = WORK / "cold_spectrum.json"
    if path.is_file():
        return read_json(path)
    samples = {}
    even = np.concatenate(even)
    for waves, orders in (
        (base, (20, 16, 12)),
        (even, (20, 16, 12)),
        (refined, (25, 20, 16)),
    ):
        for q in waves:
            samples[q] = hp.planar_response(float(q), orders, chemical_potential=5)
    rows = [samples[q] for q in sorted(samples)]
    write_json(path, rows)
    return rows
