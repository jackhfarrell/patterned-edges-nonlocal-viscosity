"""Second-order horizon modulus from planar response, checked at neutrality
against the quadratic Weyl calculation.
"""

from concurrent.futures import ProcessPoolExecutor

import holograpy as hp
import numpy as np
from numpy.polynomial.chebyshev import chebder, chebval
from scipy.special import roots_legendre

from ..paths import DATA, write_json
from .neutral_weyl_regular import run as weyl_solution

ORDERS = (32, 24, 18)
NEUTRAL_WAVES = (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 28, 32, 80, 200)


def modulus_kernel(q, mu, orders=ORDERS, quadrature=48):
    """Quadratic resistance for the Weyl source exp(eps cos(qx)), with q > 0
    and both q and mu in units of T.

    The mean shear is integrated one radial patch at a time, and its coefficient
    comes back together with the linear gauge checks.
    """
    if q <= 0:
        raise ValueError("q must be positive")
    parameters = hp.Parameters(T=1, mu=mu)
    reference = hp.RNReference.from_parameters(parameters)
    q2 = reference.Q2
    zh = reference.zh
    response = hp.planar_response(q, orders, chemical_potential=mu, radial=True)
    nodes, weights = roots_legendre(quadrature)
    nodes, weights = (1 + nodes) / 2, weights / 2

    def fhat(u):
        return 1 + u + u**2 - q2 * u**3

    def lapse_source(u, lo, hi, coefficients):
        coordinate = 1 - 2 * (u - lo) / (hi - lo)
        time, radial = chebval(coordinate, coefficients[:, :2])
        return radial + (1 - u) * time / 2

    patches = response["radial_response"]
    coefficient = gauge_error = 0.0
    for lo, hi, fields in patches:
        u = lo + (hi - lo) * nodes
        f = (1 - u) * fhat(u)
        shift = np.zeros_like(u)
        for panel_lo, panel_hi, panel_fields in patches:
            start = np.clip(u, panel_lo, panel_hi)
            span = panel_hi - start
            point = start[:, None] + span[:, None] * nodes
            active = span > 0
            if np.any(active):
                source = lapse_source(point[active], panel_lo, panel_hi, panel_fields)
                shift[active] += span[active] * (
                    (source / point[active] ** 2) @ weights
                )
        shift *= u**2

        coordinate = 1 - 2 * (u - lo) / (hi - lo)
        time, radial, _, _, zx, potential = chebval(coordinate, fields)
        fp = u**2 * (-3 * (1 + q2) + 4 * q2 * u)
        lapse = (radial + (1 - u) * time) / 2 + (fp / (2 * f) - 1 / u) * shift
        electric = mu * ((1 - u) * potential - shift)

        # Integrate the horizon pole analytically to keep the quadrature regular
        point = u[:, None] * nodes
        primitive = -np.log1p(-u) - u * (
            ((q2 * point + 2) * point + 1) / fhat(point) @ weights
        )
        primitive /= 3 - q2
        source = (lapse / u) ** 2 - parameters.kappa2 * (
            zh * electric / parameters.L
        ) ** 2 / (2 * parameters.gF2 * f)
        coefficient += (hi - lo) * (weights @ (primitive * source))

        # Conformal gauge also requires the transformed radial cross term to vanish
        shift_coefficients = (fields[:, 3] - fields[:, 2]) / (2 * q)
        shift_derivative = (
            -2 * chebval(coordinate, chebder(shift_coefficients)) / (hi - lo)
        )
        cross_term = shift_derivative - zx / 2 - q * zh**2 * shift / f
        gauge_error = max(gauge_error, float(np.max(np.abs(cross_term))))

    return {
        "q_over_T": q,
        # The planar source has twice the Weyl amplitude, so divide the quadratic term by four
        "K": float((q * zh) ** 2 * coefficient / 4),
        "tau": response["horizon_metric"] / 2,
        "gauge_error": gauge_error,
        "linear_residual": response["residual_max"],
    }


def neutral_modulus(q):
    """At q/T up to 32, compare the neutral modulus with the independent Weyl solve."""
    row = modulus_kernel(q, 0)
    if q <= 32:
        previous = weyl_solution(float(q), 50, 6)
        row.update(previous_K=previous["R2"], previous_tau=previous["transfer"])
    return row


def generate():
    """Write the neutral modulus samples."""
    with ProcessPoolExecutor(max_workers=4) as executor:
        rows = list(executor.map(neutral_modulus, NEUTRAL_WAVES))
    write_json(DATA / "incoherent_modulus.json", {"neutral": rows})
