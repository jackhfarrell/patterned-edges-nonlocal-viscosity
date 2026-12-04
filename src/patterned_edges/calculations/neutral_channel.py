"""Neutral channels whose two walls share the outward displacement
d(x) = sum_n a_n cos(n k0 x + phase_n).
"""

import time

import holograpy as hp
import numpy as np

from ..paths import RESULTS, staged_file, write_json
from .strip_matrix import entries, solve

ROOT = RESULTS / "rough_walls_prl"


def equilibrium(name, T, k0, cosines, sines, width, order, nx, mu=0.0, seed=None):
    """Solve one mirror channel and return its checkpoint path.

    The wall harmonics, outward displacements in units of length, start at wave
    number k0. Here mu means mu/T, and an earlier checkpoint, passed as seed,
    supplies the starting fields.
    """
    folder = ROOT / name
    if (folder / "background.npz").is_file() and (folder / "checks.json").is_file():
        return folder / "background.npz"
    folder.mkdir(parents=True, exist_ok=True)
    channel = hp.Channel.mirrored(2 * np.pi / k0, hp.Wall(width / 2, cosines, sines))
    mesh = hp.Mesh.near_wall(channel, order=order, nx=nx, T=T)
    start = time.time()
    background = hp.solve_background(
        channel,
        mesh=mesh,
        T=T,
        mu=T * mu,
        seed=seed,
        tolerance=1e-8,
        restart=40,
        cycles=4,
        max_steps=18,
        callback=lambda i, e, n, d, f: print(" ", name, i, e, n, d, flush=True),
    )
    report = background.diagnostics
    report.update(
        seconds=time.time() - start,
        T=T,
        k0=k0,
        mu_over_T=mu,
        cosines=list(map(float, cosines)),
        sines=list(map(float, sines)),
        width=width,
    )
    with staged_file(folder / "background.npz") as destination:
        background.save(destination)
    write_json(folder / "checks.json", report)
    print(
        name,
        "accepted",
        report["accepted_background"],
        "einstein",
        report["dense"]["einstein_max"],
        "tail",
        report["fourier_relative_tail"],
        f"{time.time() - start:.0f}s",
        flush=True,
    )
    return folder / "background.npz"


def coefficients(path, window, grids=((33, 90), (25, 70))):
    """Use the finer horizon grid for the fit and compare UU and JJ on both grids."""
    out = [entries(solve(path, *g), window) for g in grids]
    a = out[0]
    a["grid_change"] = max(abs(out[1][e] / a[e] - 1) for e in ("UU", "JJ"))
    return a
