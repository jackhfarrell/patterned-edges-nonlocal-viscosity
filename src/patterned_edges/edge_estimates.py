"""Drag and heat loss at rough graphene edges.

Units are T=v=1 for a single neutral cone. Because a bound state scatters into
the continuum at rate gamma_r while relaxing toward the fluid at rate gamma, its
drift lies between U*p_b and the continuum's mean U*p, weighted by those rates.
"""

import numpy as np
from scipy.special import expit, roots_legendre

from .dirac_termination import wall_drag
from .response import ENTHALPY as BAND_ENTHALPY

K = np.geomspace(1e-3, 600, 700)
# Divided by T in kelvin, this is the thermal length in nm for v=1e6 m/s
THERMAL_NM_K = 1.054571817e-34 * 1e6 / 1.380649e-23 * 1e9
# A single cone has two bands, and both enter its enthalpy
ENTHALPY = 2 * BAND_ENTHALPY


def bound_channel(theta, d, xi, emax=60.0, order=160):
    """Bound-state drag resolved in energy, up to emax in units of T.

    With theta the edge angle in radians, and d and xi the rms height and
    correlation length in thermal units, each energy gets a thermal weight, a
    total scattering rate, and the two parts of the drag, variance and lag.
    """
    c, s = np.cos(theta), np.sin(theta)
    x, wx = roots_legendre(order)
    t = (x + 1) / 2
    e, we = emax * t**2, emax * t * wx
    angle, wangle = np.pi / 2 * (x + 1), np.pi / 2 * wx
    pb = e / c
    p = e[:, None] * np.cos(angle)
    nu = np.sqrt(e[:, None] ** 2 - p**2) / (np.pi * (e[:, None] - c * p))
    vertex = e[:, None] - c * (p + pb[:, None]) / 2
    spectrum = (
        np.sqrt(2 * np.pi) * d**2 * xi * np.exp(-((p - pb[:, None]) ** 2) * xi**2 / 2)
    )
    rate = (
        (2 * pb * s)[:, None]
        * spectrum
        * nu
        * vertex**2
        * e[:, None]
        * np.sin(angle)
        * wangle
    )
    total = rate.sum(1)
    safe = np.where(total > 0, total, 1)
    mean = (rate * p).sum(1) / safe
    variance = (rate * (p - mean[:, None]) ** 2).sum(1)
    weight = we * expit(e) * expit(-e) / (2 * np.pi * c)
    return e, weight, total, variance, total * (pb - mean) ** 2


def bound_drag(theta, d, xi, gamma, **kw):
    """Bound-state drag of one cone at collision rate gamma, in thermal units.

    Collisions restore the drift of the bound states even as roughness
    scatters them into the continuum.
    """
    e, weight, total, variance, lag = bound_channel(theta, d, xi, **kw)
    share = (
        np.ones_like(e)
        if np.isinf(gamma)
        else np.where(total > 0, gamma / (gamma + np.where(total > 0, total, 1)), 1)
    )
    return weight @ (variance + share * lag)


def zigzag(k, order=120):
    """Continuum drag per height squared for one cone at the flat-band edge (theta=pi/2)."""
    x, wx = roots_legendre(order)
    t = (x + 1) / 2 * np.sqrt(60)
    span, we = t**2, wx / 2 * np.sqrt(60) * 2 * t
    e = k / 2 + span
    mid, jac = (
        span[:, None] * np.cos(np.pi * (x + 1) / 2),
        span[:, None] * np.sin(np.pi * (x + 1) / 2) * np.pi / 2 * wx,
    )
    prod = np.clip(
        (e[:, None] ** 2 - (mid - k / 2) ** 2) * (e[:, None] ** 2 - (mid + k / 2) ** 2),
        0,
        None,
    )
    return (
        k**2
        / 2
        * np.sum(we * expit(e) * expit(-e) * np.sum(np.sqrt(prod) / np.pi**2 * jac, 1))
    )


_cache = {}


def continuum(theta):
    """Continuum drag on the wave-number grid K for edge angle theta in radians."""
    if theta not in _cache:
        _cache[theta] = np.array(
            [
                zigzag(k) if theta == np.pi / 2 else wall_drag(k, theta, 160, 60)[0]
                for k in K
            ]
        )
    return _cache[theta]


def drag(theta, d, xi, gamma):
    """Total drag per unit length of a Gaussian wall, for one Dirac cone.

    The rms height d and correlation length xi are in thermal units, and gamma,
    in units of T, is the rate at which bound states relax to the fluid's drift.
    """
    spectrum = np.sqrt(2 * np.pi) * d**2 * xi * np.exp(-((K * xi) ** 2) / 2)
    total = 2 / np.pi * np.trapezoid(K * spectrum * continuum(theta), np.log(K))
    return total + (bound_drag(theta, d, xi, gamma) if 0 < theta < np.pi / 2 else 0)


def slip(theta, d, xi, ell, temperature, rate=1.0):
    """Slip length in micrometres at a wall whose rms height d and correlation length xi are in nm.

    Temperature is in kelvin and theta in radians, ell=l*T, and rate is in units of v/l.
    """
    lam = THERMAL_NM_K / temperature
    return ENTHALPY * ell / 4 / drag(theta, d / lam, xi / lam, rate / ell) * lam * 1e-3


def exponent(*a, **kw):
    """Slip exponent -d log(b)/d log(T) at fixed wall geometry and fixed ell=l*T."""
    theta, d, xi, ell, t = a
    return -np.log(
        slip(theta, d, xi, ell, 1.01 * t, **kw)
        / slip(theta, d, xi, ell, t / 1.01, **kw)
    ) / np.log(1.01**2)


def wall_share(b, ell, temperature, width, lmr):
    """Fraction of the heat current lost to the walls, and the viscous length in micrometres.

    b, width and lmr are in micrometres, while temperature is in kelvin and ell in thermal units.
    """
    gurzhi = np.sqrt(ell * THERMAL_NM_K / temperature * 1e-3 * lmr / 4)
    th = np.tanh(width / 2 / gurzhi)
    return 2 * gurzhi / width * th / (1 + b / gurzhi * th), gurzhi


def edge_velocity(tp, p=0.01, n=1500):
    """Edge speed relative to the Dirac velocity sqrt(3)/2 on a zigzag ribbon of n chains.

    With t=a=1, tp is the next-nearest hopping, and p is measured from the Dirac point.
    """
    ka = 2 * np.pi / 3 + p
    g = 2 * np.cos(ka / 2)
    h = np.zeros((2 * n, 2 * n))
    i = np.arange(n)
    h[2 * i, 2 * i + 1] = h[2 * i + 1, 2 * i] = -g
    h[2 * i[:-1] + 1, 2 * i[1:]] = h[2 * i[1:], 2 * i[:-1] + 1] = -1
    h[np.arange(2 * n), np.arange(2 * n)] = -2 * tp * np.cos(ka)
    j = np.arange(2 * n - 2)
    h[j, j + 2] = h[j + 2, j] = -tp * g
    e, v = np.linalg.eigh(h)
    k = np.argmax(v[0] ** 2 + v[1] ** 2 + v[-1] ** 2 + v[-2] ** 2)
    return (e[k] - 3 * tp) / (np.sqrt(3) / 2 * p)


if __name__ == "__main__":
    for th, name in ((0.0, "mirror"), (np.pi / 2, "zigzag")):
        print(
            name,
            "short-texture prefactor",
            2 / np.pi * np.trapezoid(K * continuum(th), np.log(K)) / ENTHALPY,
        )
    for th in (np.pi / 4, np.pi / 3, 0.45 * np.pi):
        full = np.array([wall_drag(k, th, 160, 60)[1] for k in K])
        for xi in (0.05, 0.2, 1.0):
            ref = (
                2
                / np.pi
                * np.trapezoid(
                    K * np.sqrt(2 * np.pi) * xi * np.exp(-((K * xi) ** 2) / 2) * full,
                    np.log(K),
                )
            )
            fast = bound_drag(th, 1, xi, np.inf)
            print(
                f"cos={np.cos(th):.3f} xi T={xi}: bound drag/bound part of the co-drifting drag {fast / ref:.6f}, orders {bound_drag(th, 1, xi, np.inf, order=240) / fast - 1:.1e}, "
                f"no collisions/fast collisions {bound_drag(th, 1, xi, 0.0) / fast:.4f}, over cos^2/5 {bound_drag(th, 1, xi, 0.0) / fast / np.cos(th) ** 2 * 5:.2f}"
            )
    for tp in (0.02, 0.1, 0.2):
        print(
            "t'/t",
            tp,
            "edge velocity/v",
            edge_velocity(tp),
            "from tan(F/2)",
            np.sin(2 * np.arctan(tp)),
        )
    ell, lmr = 1.5, 1.5
    T = np.array([50.0, 60, 80, 100, 150, 200, 300])
    for d, xi in ((1, 10), (3, 10), (2, 5), (1, 20), (3, 20)):
        for c in (1, 0, 0.2, 0.15, 0.1):
            th = 0.0 if c == 1 else np.pi / 2 if c == 0 else np.arccos(c)
            for rate in (1.0,) if c in (0, 1) else (np.inf, 1.0, c * c, 0.0):
                b = np.array([slip(th, d, xi, ell, t, rate) for t in T])
                n = np.array([exponent(th, d, xi, ell, t, rate=rate) for t in T])
                sh = wall_share(b, ell, T, 1.0, lmr)[0]
                print(
                    f"d={d} xi={xi} cos={c} rate={rate:.3g} b",
                    np.round(b, 3),
                    "n",
                    np.round(n, 2),
                    "share%",
                    np.round(100 * sh, 2),
                )
            if 0 < c < 1:
                for t in (60, 100):
                    lam = THERMAL_NM_K / t
                    e, w, g, var, lag = bound_channel(th, d / lam, xi / lam)
                    ww = w * lag / (w @ lag)
                    print(
                        f"     T={t}: E/T={ww @ e:.2f} gamma_r/T={ww @ g:.4f} p_b d={ww @ e / c / lam * d:.2f} k xi={ww @ e / c / lam * xi:.2f}"
                    )
    print("Gurzhi um", wall_share(1.0, ell, T, 1.0, lmr)[1])
