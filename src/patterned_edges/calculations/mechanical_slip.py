"""Stokes flow in a periodic channel whose walls exert no tangential traction,
which serves as the long-wavelength comparison.
"""

import numpy as np
from numpy.polynomial import chebyshev as ch
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BarycentricInterpolator
from scipy.linalg import solve

from ..paths import DATA, write_json


def fields(width, amplitude, modes, degree, nx, ny, at_wall=False):
    """Evaluate the stream basis at k=1, on the quadrature grid or else at the
    wall, with quadrature weights for the physical channel area.
    """
    x = 2 * np.pi * np.arange(nx) / nx
    s, weights = (np.array([1.0]), np.ones(1)) if at_wall else leggauss(ny)
    h = width / 2 + amplitude * np.cos(x)
    hp = -amplitude * np.sin(x)
    hpp = -amplitude * np.cos(x)
    return (
        x,
        s,
        *stokes_basis(x, s, h, hp, hpp, modes, degree, 1.0),
        (h[:, None] * weights * (2 * np.pi / nx)).ravel(),
    )


def stokes_basis(x, s, h, hp, hpp, modes, degree, wave, *, sine_modes=False):
    """Evaluate the velocity, strain and traction basis at Y=h(x)s.

    h is the local half-width and hp and hpp its x derivatives, and the sine
    harmonics matter only when the wall breaks reflection symmetry along x.
    """
    r = hp / h
    rp = hpp / h - r * r
    X, S = np.broadcast_arrays(x[:, None], s)
    h, r, rp = (a[:, None] for a in (h, r, rp))
    series = [(np.ones_like(X), np.zeros_like(X), np.zeros_like(X))]
    for m in range(1, modes + 1):
        k = m * wave
        series.append((np.cos(k * X), -k * np.sin(k * X), -k * k * np.cos(k * X)))
        if sine_modes:
            series.append((np.sin(k * X), k * np.cos(k * X), -k * k * np.sin(k * X)))
    columns = [
        (
            np.zeros_like(X),
            0.5 * np.ones_like(X),
            np.zeros_like(X),
            np.zeros_like(X),
            np.zeros_like(X),
        )
    ]
    for j in range(1, degree + 1, 2):
        p = ch.Chebyshev.basis(j) * ch.Chebyshev([0.5, 0, -0.5])
        z, z1, z2 = p(S), p.deriv()(S), p.deriv(2)(S)
        for f, f1, f2 in series:
            columns.append((f1 * z, f * z1, f2 * z, f1 * z1, f * z2))
    psx, psy, psxx, psxy, psyy = (np.stack(v, axis=-1) for v in zip(*columns))
    H, R, RP, SS = (a[..., None] for a in (h, r, rp, S))
    u = psy / H
    v = -psx + SS * R * psy
    exx = psxy / H - R / H * (psy + SS * psyy)
    u_y = psyy / H**2
    v_x = -psxx + 2 * SS * R * psxy + SS * (RP - R**2) * psy - SS**2 * R**2 * psyy
    shear = u_y + v_x
    hp = hp[:, None, None]
    traction = (shear * (1 - hp**2) - 4 * hp * exx) / (1 + hp**2)
    return (
        u.reshape(-1, u.shape[-1]),
        v.reshape(-1, u.shape[-1]),
        exx.reshape(-1, u.shape[-1]),
        shear.reshape(-1, u.shape[-1]),
        traction.reshape(-1, u.shape[-1]),
    )


def run(width, amplitude, modes, degree):
    """Fit the slip length of a Stokes flow at unit force and unit viscosity.

    Only the central strip, common to every longitudinal section, enters the fit,
    and the report also checks traction and leakage at the wall and the power balance.
    """
    nx = max(96, 6 * modes + 8)
    ny = max(64, degree + 16)
    x, s, u, _, e, g, _, weight = fields(width, amplitude, modes, degree, nx, ny)
    # Free tangential traction is the natural boundary condition of the dissipation form
    matrix = 4 * (e.T @ (weight[:, None] * e)) + g.T @ (weight[:, None] * g)
    rhs = u.T @ weight
    coeff = solve(matrix, rhs, assume_a="pos")
    volume = u @ coeff
    power = float(coeff @ matrix @ coeff)
    forcework = float(rhs @ coeff)
    _, _, uw, vw, _, _, tw, _ = fields(
        width, amplitude, modes, degree, nx, 1, at_wall=True
    )
    tau = tw @ coeff
    wall_leakage = (vw @ coeff) - (-amplitude * np.sin(x)) * (uw @ coeff)
    common = width / 2 - amplitude
    ys = np.linspace(-0.8 * common, 0.8 * common, 81)
    full = volume.reshape(nx, ny)
    profile = np.array(
        [
            BarycentricInterpolator(s, full[i])(
                ys / (width / 2 + amplitude * np.cos(x[i]))
            )
            for i in range(nx)
        ]
    )
    mean = profile.mean(axis=0)
    intercept = float(np.mean(mean + ys**2 / 2))
    slip = (2 * intercept - (width / 2) ** 2) / width
    residual = float(np.max(np.abs(mean - (intercept - ys**2 / 2))))
    return {
        "width": width,
        "amplitude": amplitude,
        "modes": modes,
        "degree": degree,
        "nx": nx,
        "ny": ny,
        "slip": slip,
        "slip_over_width": slip / width,
        "drag_per_wall": 1 / slip,
        "mean_velocity": intercept,
        "force": 1,
        "viscosity": 1,
        "interior_parabolic_residual": residual,
        "wall_shear_rms": float(np.sqrt(np.mean(tau * tau))),
        "wall_shear_max": float(np.max(np.abs(tau))),
        "wall_leakage_max": float(np.max(np.abs(wall_leakage))),
        "power_relative_error": abs(power - forcework) / abs(forcework),
        "matrix_residual": float(
            np.linalg.norm(matrix @ coeff - rhs) / np.linalg.norm(rhs)
        ),
        "profile_y": ys.tolist(),
        "profile_mean": mean.tolist(),
    }


def ohmic_shift(ka, width=12.0, modes=18, degree=39):
    """Return the loss of conductance per wall at k=1, where ka is the peak slope."""
    nx, ny = max(128, 6 * modes + 8), max(64, degree + 16)
    _, _, u, v, _, _, _, weights = fields(width, ka, modes, degree, nx, ny)
    matrix = u.T @ (weights[:, None] * u) + v.T @ (weights[:, None] * v)
    source = u.T @ weights
    coefficients = solve(matrix, source, assume_a="pos")
    return (width - float(source @ coefficients) / (2 * np.pi)) / 2


def generate():
    """Write the classical Stokes and Ohmic comparison curves."""
    cases = (
        (0.05, 12, 22),
        (0.10, 16, 30),
        (0.15, 18, 39),
        (0.20, 12, 22),
        (0.30, 16, 30),
        (0.45, 18, 39),
        (0.50, 20, 38),
        (0.60, 16, 30),
        (0.70, 20, 38),
        (0.75, 20, 38),
        (0.80, 20, 38),
        (0.85, 20, 38),
        (0.90, 20, 39),
    )
    stokes = [run(12.0, amplitude, modes, degree) for amplitude, modes, degree in cases]
    ka = np.linspace(0.02, 0.95, 48)
    write_json(
        DATA / "strong_walls.json",
        {
            "stokes_ka": [row["amplitude"] for row in stokes],
            "factorized": [1 / (row["amplitude"] ** 2 * row["slip"]) for row in stokes],
            "ohm_ka": ka.tolist(),
            "ohm": [ohmic_shift(a) / (a**2 / 2) for a in ka],
            "stokes": stokes,
        },
    )
