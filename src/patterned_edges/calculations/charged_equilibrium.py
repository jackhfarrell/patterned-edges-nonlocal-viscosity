"""Prepare the charged strip and its production mesh."""

import holograpy as hp
import numpy as np

from ..paths import write_json


def solve_strip(folder, *, width, height, k, T, mu, degree, nx, cell, seed):
    """Write the fixed-wavelength equilibrium and its independent checks."""
    period = 2 * np.pi / (k * (4 if cell else 1))
    channel = hp.Channel.mirrored(
        period, hp.Wall(width / 2, (height,) if cell else (height, 0, 0, 0))
    )
    mesh = hp.Mesh.near_wall(channel, order=degree, nx=nx)
    background = hp.solve_background(
        channel,
        T=T,
        mu=mu,
        mesh=mesh,
        seed=seed,
        recycled=True,
        tolerance=1e-8,
        restart=32,
        cycles=8,
        max_steps=24,
    )
    background.diagnostics.update(
        harmonic_heights=[0, height] if cell else [height, 0],
        period=period,
        mean_width=width,
    )
    background.save(folder / "background.npz")
    checks = folder / "checks.json"
    write_json(checks, background.diagnostics)
    return checks
