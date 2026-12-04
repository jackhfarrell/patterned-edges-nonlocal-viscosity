"""Clean stress spectra and wall drag in units with T=v=1."""

import numpy as np
from holograpy import neutral_profile
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.special import expit, gamma, roots_legendre

from .paths import DATA, read_json, staged_file

ZH = 3 / (4 * np.pi)
# Holographic activation energy Delta_k/k as T/k goes to zero
ALPHA = gamma(1 / 3) / (2 * np.sqrt(np.pi) * gamma(5 / 6))
# This Dirac mean free path, in thermal units, matches the holographic viscosity
MATCHED = 1 / np.pi
NEUTRAL_SPECTRUM = DATA / "neutral-spectrum.npz"


def prepare_spectrum():
    """Compute and save the neutral stress spectrum."""
    q = np.linspace(0, 110, 551)
    with staged_file(NEUTRAL_SPECTRUM) as temporary:
        np.savez_compressed(
            temporary, q_over_T=q, log_stress_over_4eta=2 * np.log(neutral_profile(q))
        )


def holographic_stress():
    """Interpolate the neutral spectrum S(q)/(4 eta) = tau(q)^2 in log stress."""
    with np.load(NEUTRAL_SPECTRUM, allow_pickle=False) as data:
        q = data["q_over_T"]
        log_s = CubicSpline(q, data["log_stress_over_4eta"])
    return lambda x: np.where(x <= q[-1], np.exp(log_s(np.minimum(x, q[-1]))), 0.0)


def thermal(p):
    """Fermi weight -n_F'(p) for energy p in units of T."""
    return expit(p) * expit(-p)


THIRD = quad(lambda p: p**3 * thermal(p), 0, 80)[0]
ENTHALPY = THIRD / (4 * np.pi)


def free_stress(q):
    """Collisionless stress of one Dirac band at q/T, with E=q/2+t**2 at the threshold."""
    nodes, weights = roots_legendre(120)
    t = np.sqrt(64) * (1 + nodes) / 2
    q = np.asarray(q, float)[..., None]
    p = q / 2 + t**2
    integrand = p**2 * t * np.sqrt(q + t**2) * thermal(p) * 2 * t
    return np.sqrt(64) / 2 * (integrand @ weights) / (2 * np.pi * q[..., 0])


def relaxation_stress(q, ell):
    """Zero-frequency stress in the conserving relaxation-time model.

    With q and ell in thermal units, the stress tends to w*ell = 4*eta when
    q*ell is small and to 2*w/q when it is large.
    """
    return 2 * ENTHALPY * ell / (1 + np.sqrt(1 + (np.asarray(q, float) * ell) ** 2))


def kinetic_stress(ell):
    """S(q)/(4 eta) with the Dirac threshold, where 4 eta = w*ell and ell is in thermal units."""
    grid = np.geomspace(1e-6, 110, 700)
    values = (
        relaxation_stress(grid, ell)
        * free_stress(grid)
        / (2 * ENTHALPY / grid)
        / (ENTHALPY * ell)
    )
    log_s = CubicSpline(np.log(grid), np.log(values))
    return lambda x: np.where(
        x <= grid[-1], np.exp(log_s(np.log(np.clip(x, grid[0], grid[-1])))), 0.0
    )


def attenuation(stress, order=128):
    """Ripple drag in units of eta*a**2*k**3 against k/T, from an angular
    integral over the clean spectrum in units of 4 eta.
    """
    nodes, weights = roots_legendre(order)
    cosine = np.cos(np.pi * (nodes + 1) / 4)
    return lambda k: np.sum(
        weights * cosine**2 * stress(np.asarray(k)[..., None] / cosine), axis=-1
    )


def activation(att, x, step=1e-3):
    """Delta_k/k from the slope of log drag against x=k/T at fixed wall geometry."""
    return (np.log(att(x - step)) - np.log(att(x + step))) / (2 * step)


def gaussian_wall(att, xi, order=1600):
    """Average the ripple drag over a Gaussian wall with correlation length xi in thermal units.

    Returns b_visc/b and the slip exponent -d log(b)/d log(T), holding the physical geometry fixed.
    """
    xi = np.atleast_1d(xi)
    k = np.geomspace(1e-5, 105, order)
    kxi = xi[:, None] * k
    density = k**4 * np.exp(-(kxi**2) / 2) * att(k)
    total = np.trapezoid(density, np.log(k), axis=1)
    exponent = 4 - np.trapezoid(kxi**2 * density, np.log(k), axis=1) / total
    return total * xi**4 / 2, exponent


def modulus_kernel():
    """Interpolate K(q/T) in log space, with a low-q power law and high-q limit 1/128."""
    rows = read_json(DATA / "incoherent_modulus.json")["neutral"]
    q = np.array([r["q_over_T"] for r in rows])
    k = np.array([r["K"] for r in rows])
    spline = CubicSpline(np.log(q), np.log(k))
    low = np.polyfit(np.log(q[:3]), np.log(k[:3]), 1)

    def kernel(x):
        inside = np.exp(spline(np.log(np.clip(x, q[0], q[-1]))))
        return np.where(
            x < q[0],
            np.exp(np.polyval(low, np.log(x))),
            np.where(x > q[-1], 1 / 128, inside),
        )

    return kernel


def composite(a, b, n, parts):
    """Gauss–Legendre rule with n nodes on each of `parts` equal intervals from a to b."""
    x, w = roots_legendre(n)
    edges = np.linspace(a, b, parts + 1)
    half = np.diff(edges) / 2
    return (edges[:-1, None] + half[:, None] * (x + 1)).ravel(), (
        half[:, None] * w
    ).ravel()


def lost_width(kernel, xi, order=24):
    """Width loss relative to the classical value for a neutral Gaussian wall (xi in thermal units)."""
    q, wq = composite(1e-6, 60.0 + 12 / xi, order, 80)
    th, wt = composite(0, np.pi / 2, order, 60)
    height = (
        np.sqrt(2 * np.pi) * xi * np.exp(-((np.outer(q, np.cos(th)) * xi) ** 2) / 2)
    )
    mod = (
        16
        / np.pi**2
        * np.sum(
            wq * q * kernel(q) * (height @ (wt * np.cos(th) ** 4 * np.cos(2 * th)))
        )
    )
    return 1 + mod * xi / np.sqrt(2 / np.pi)


def strip_sum(stress, k, width):
    """Ripple drag in units of eta*a**2*k**3, summed over the even transverse modes.

    k and width are in thermal units, and stress returns S/(4 eta).
    """
    p = np.arange(0, 110 * width / np.pi + 2, 2) * np.pi / width
    q = np.hypot(k, p)
    weight = np.where(p == 0, 1, 2) / width
    return 4 / k * np.sum(weight * (k / q) ** 4 * stress(q))


def dirac_exponent(theta, xi, order=160):
    """Slip exponent -d log(b)/d log(T), at fixed ell*T, for a Gaussian wall with xi << ell.

    The edge angle theta is in radians, and xi in thermal units.
    """
    from .dirac_termination import wall_drag

    k = np.geomspace(1e-3, 600, 700)
    drag = np.array([sum(wall_drag(v, theta, order, 60)) for v in k])
    kxi = np.asarray(xi)[:, None] * k
    density = k * drag * np.exp(-(kxi**2) / 2)
    return 4 - np.trapezoid(kxi**2 * density, np.log(k), axis=1) / np.trapezoid(
        density, np.log(k), axis=1
    )
