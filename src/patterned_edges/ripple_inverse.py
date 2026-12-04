"""Infer the neutral stress from the measured ripple drags, in thermal units."""

import numpy as np
from scipy.special import roots_legendre

from . import response as r
from .paths import read_json


def measured_drag():
    """Read the resolved mirror-ripple drags in units of eta*a**2*k**3 and return them against k/T."""
    sweep = read_json(r.DATA / "freezeout_neutral.json")
    k = sweep["k"]
    height = sweep["ka"] / k
    rows = sweep["rows"]
    x = np.array([k / row["T"] for row in rows])
    drag = np.array([row["Gamma_UU"] / (row["eta"] * height**2 * k**3) for row in rows])
    return x, drag


def invert(x, drag, q, order=24):
    """Recover the stress at q from the measured drag and bound the missing tail.

    The drags must be positive on an increasing grid of k/T, and every q must lie
    below the last ripple. Substituting x=q*cosh(u) removes the Abel singularity,
    log(drag) is linear between samples, and drag/x**3 vanishes at infinity.
    """
    x = np.asarray(x, dtype=float)
    drag = np.asarray(drag, dtype=float)
    q = np.asarray(q, dtype=float)
    if np.any(np.diff(x) <= 0) or np.any(drag <= 0):
        raise ValueError("need increasing wave numbers and positive drags")
    if not np.all((x[0] <= q) & (q < x[-1])):
        raise ValueError("q must lie in the measured range, below the last ripple")
    nodes, weights = roots_legendre(order)
    slopes = np.diff(np.log(drag)) / np.diff(x)
    result = []
    for wave in np.atleast_1d(q):
        use = x[1:] > wave
        left = x[:-1][use]
        start = np.arccosh(np.maximum(left / wave, 1.0))
        stop = np.arccosh(x[1:][use] / wave)
        half = (stop - start) / 2
        sample = wave * np.cosh(start[:, None] + half[:, None] * (1 + nodes))
        slope = slopes[use, None]
        amplitude = drag[:-1][use, None] * np.exp(slope * (sample - left[:, None]))
        integrand = amplitude / sample**3 * (3 / sample - slope)
        result.append(wave**4 / 2 * (half @ (integrand @ weights)))
    tail_bound = q**4 * drag[-1] / (2 * x[-1] ** 3 * np.sqrt(x[-1] ** 2 - q**2))
    return np.array(result), tail_bound


if __name__ == "__main__":
    x, drag = measured_drag()
    q = (x[:-1] + x[1:]) / 2
    estimate, tail = invert(x, drag, q)
    direct = r.neutral_profile(q) ** 2
    # Keep the endpoints so thinning only changes the interior samples
    coarse = np.unique(np.r_[np.arange(0, len(x), 2), len(x) - 1])
    thinned = invert(x[coarse], drag[coarse], q)[0]
    step = 1e-5
    sensitivity = []
    for direction in np.eye(len(x)):
        plus = invert(x, drag * np.exp(step * direction), q)[0]
        minus = invert(x, drag * np.exp(-step * direction), q)[0]
        sensitivity.append((plus - minus) / (2 * step * estimate))
    noise_gain = np.linalg.norm(sensitivity, axis=0)
    print(
        "q/T   finite inverse    direct       error (%)   tail bound (%)   thinning change (%)   noise gain"
    )
    columns = (
        q,
        estimate,
        direct,
        100 * (estimate / direct - 1),
        100 * tail / estimate,
        100 * (thinned / estimate - 1),
        noise_gain,
    )
    for wave, value, exact, error, bound, change, gain in zip(*columns):
        print(
            f"{wave:4.1f}  {value:13.7g}  {exact:11.7g}  {error:+10.3f}"
            f"  {bound:15.3f}  {change:+15.3f}  {gain:11.3f}"
        )
