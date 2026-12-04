"""Elastic drag in a neutral Dirac half-plane with a spinor condition along the wall."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, roots_legendre


def wall_drag(k, theta, order=96, thermal_window=48):
    """Continuum and bound-state drag per squared ripple height, at T=v=1.

    k must be positive and 0 <= theta < pi/2, and the energy integral, which
    starts at the elastic threshold, stops thermal_window temperatures above it.
    """
    if k <= 0 or not 0 <= theta < np.pi / 2:
        raise ValueError("need k > 0 and 0 <= theta < pi/2")
    c, s = np.cos(theta), np.sin(theta)
    nodes, weights = roots_legendre(order)
    angle = (nodes + 1) * np.pi / 2
    angle_weights = weights * np.pi / 2
    t = np.sqrt(thermal_window) * (nodes + 1) / 2
    span = t[:, None] ** 2
    energy = k / 2 + span
    midpoint = span * np.cos(angle)
    # left and right vanish at opposite ends of the grazing interval
    left = 2 * span * np.cos(angle / 2) ** 2
    right = 2 * span * np.sin(angle / 2) ** 2
    normal_product = np.sqrt(left * (right + k) * right * (left + k))
    denominator = ((1 - c) * energy + c * (right + k)) * ((1 - c) * energy + c * right)
    vertex_squared = (energy - c * midpoint) ** 2
    angular = (
        span * np.sin(angle) * normal_product * vertex_squared / denominator
    ) @ angle_weights
    thermal = expit(-energy[:, 0]) * expit(energy[:, 0])
    continuum = (
        k**2
        / (2 * np.pi**2)
        * np.dot(weights * t * np.sqrt(thermal_window) * thermal, angular)
    )
    if theta == 0:
        return continuum, 0.0

    low = k / (1 + c)
    high = k * (1 + c) / s**2
    length = min(high - low, thermal_window / c)
    ell = low + length * np.sin(angle / 2) ** 2
    normal = s * np.sqrt((ell - low) * (high - ell))
    jacobian = length * np.sin(angle) / 2
    thermal = expit(-c * ell) * expit(c * ell)
    edge = (
        c
        * s
        * k**3
        / (8 * np.pi)
        * np.dot(angle_weights, ell * normal * jacobian * thermal)
    )
    return continuum, edge


def benchmarks(theta, order=96):
    """Drag at k/T = 4, 8 and 16, the k/T where k and 2k drag equally, and
    the centered temperature slope that the three drags give.
    """

    def total(k):
        return sum(wall_drag(k, theta, order))

    drags = np.array([total(k) for k in (4, 8, 16)])
    crossing = brentq(lambda k: total(2 * k) - total(k), 2, 12)
    rate = -np.log(drags[0] * drags[2] / drags[1] ** 2) / 4
    return drags, crossing, rate


if __name__ == "__main__":
    for angle in (0, np.pi / 6, np.pi / 3):
        values, crossing, rate = benchmarks(angle)
        print(
            f"theta/pi={angle / np.pi:g}  drags={values}  crossing={crossing:.6f}  rate={rate:.6f}"
        )
