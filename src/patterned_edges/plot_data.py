"""Arrays behind each figure."""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from . import response
from .edge_estimates import zigzag
from .paths import DATA, read_json
from .ripple_inverse import invert, measured_drag

MEAN_FREE_PATHS = (response.MATCHED, 10, 100)
DIRAC_ANGLES = (0, np.pi / 6, np.pi / 3, 0.45 * np.pi)


def stress_curves(q, paths):
    """Sample the normalized Dirac spectra on a common q/T grid in mean-free-path order."""
    return np.array([response.kinetic_stress(ell)(q) for ell in paths])


def clean_response():
    """Pair the neutral metric profiles with the direct and reconstructed stress spectra."""
    depth = np.linspace(0, 1, 161)
    along = np.linspace(0, 2 * np.pi / 3, 321)
    waves = np.array([3, 12])
    field = np.stack(
        [
            response.neutral_profile(q, depth)[0, :, None] * np.cos(q * along)
            for q in waves
        ]
    )
    q = np.geomspace(0.1, 20, 400)
    x, drag = measured_drag()
    reconstructed_q = (x[:-1] + x[1:]) / 2
    reconstructed, tail = invert(x, drag, reconstructed_q)
    return {
        "depth": depth,
        "along": along,
        "profile_waves": waves,
        "field": field,
        "q_over_T": q,
        "holographic": response.holographic_stress()(q),
        "dirac": stress_curves(q, (10, 100)),
        "reconstructed_q_over_T": reconstructed_q,
        "reconstructed": reconstructed,
        "tail_bound": tail,
    }


def gaussian_curves(stress, paths):
    """Normalized drag and slip exponent at Gaussian walls.

    The first curve comes from the supplied stress, in units of 4 eta, and each
    of the others from a Dirac fluid at one of the mean free paths (thermal units).
    """
    xi = np.geomspace(0.03, 1000, 320)
    spectra = [stress, *(response.kinetic_stress(ell) for ell in paths)]
    curves = np.array(
        [response.gaussian_wall(response.attenuation(s), xi) for s in spectra]
    )
    return {"xi_T": xi, "attenuation": curves[:, 0], "exponent": curves[:, 1]}


def freezeout():
    """Compare Gaussian-wall slip and single-ripple activation with the low-temperature limits."""
    stress = response.holographic_stress()
    holo = response.attenuation(stress)
    free = response.attenuation(response.free_stress)

    def flat_edge(u):
        u = np.atleast_1d(u)
        return np.array([zigzag(v) for v in u]) / u**3

    k_over_t = np.geomspace(4, 80, 300)
    tt = np.linspace(0, 0.1, 50)
    x, drag = measured_drag()
    mid = (x[:-1] + x[1:]) / 2
    return dict(
        **gaussian_curves(stress, (10, 100)),
        alpha=response.ALPHA,
        T_over_k=1 / k_over_t,
        activation_holographic=response.activation(holo, k_over_t),
        activation_free_mirror=response.activation(free, k_over_t),
        activation_flat_edge=response.activation(flat_edge, k_over_t),
        asymptotic_T_over_k=tt,
        asymptotic_holographic=response.ALPHA - 2.5 * tt,
        asymptotic_free_mirror=0.5 - tt,
        resolved_T_over_k=1 / mid,
        activation_resolved=-np.diff(np.log(drag)) / np.diff(x),
    )


def planar_response():
    """Sample the clean holographic and Dirac spectra on the same q/T grid."""
    q = np.geomspace(0.02, 30, 500)
    return {
        "q_over_T": q,
        "holographic": response.holographic_stress()(q),
        "dirac": stress_curves(q, MEAN_FREE_PATHS),
    }


def slip():
    """Compare Gaussian-wall slip at the same mean free paths as the stress spectra."""
    return gaussian_curves(response.holographic_stress(), MEAN_FREE_PATHS)


def dirac_edges():
    """Evaluate the slip exponent over a common range of xi*T for each edge angle."""
    xi = np.geomspace(0.01, 10, 300)
    return {
        "xi_T": xi,
        "theta": DIRAC_ANGLES,
        "exponent": np.array(
            [response.dirac_exponent(theta, xi) for theta in DIRAC_ANGLES]
        ),
    }


def walls():
    """Compare resolved heat drag and electrical width with the weak and classical wall limits."""
    sweeps = read_json(DATA / "wall-sweeps.json")
    random = sweeps["random"]
    amplitudes = np.array(random["amplitudes"])
    k = random["k0"] * np.arange(1, 1 + len(amplitudes))
    weight = amplitudes**2 * k**3
    t = np.geomspace(0.08, 2, 120)
    att = response.attenuation(response.holographic_stress())
    rows = random["rows"]

    cl = read_json(DATA / "strong_walls.json")
    ka = np.linspace(0, 0.92, 200)
    stokes = CubicSpline(np.r_[0, cl["stokes_ka"]], np.r_[0, np.log(cl["factorized"])])
    ohmic = CubicSpline(np.r_[0, cl["ohm_ka"]], np.r_[1, cl["ohm"]])
    steep_rows = [row for row in sweeps["steep"] if row["accepted"]]
    return {
        "random_curve_T": t,
        "random_heat_curve": np.array([weight @ att(k / v) / weight.sum() for v in t]),
        "random_charge_curve": np.ones_like(t),
        "random_T": [row["T"] for row in rows],
        "random_charge": [row["JJ_over_classical"] for row in rows],
        "random_heat": [row["UU_over_visc"] for row in rows],
        "classical_ka": ka,
        "classical_stokes": np.exp(stokes(ka)),
        "classical_ohmic": ohmic(ka),
        "steep_k_over_T": [row["k_over_T"] for row in steep_rows],
        "steep_ka": [row["ka"] for row in steep_rows],
        "steep_heat": [row["UU_over_second"] for row in steep_rows],
        "steep_charge": [row["JJ_over_classical"] for row in steep_rows],
    }


def wall_axion_drag():
    """Subtract the straight-wall drag before taking the activation slope of the ripple."""
    data = read_json(DATA / "wall_axion_drag.json")
    rows = data["rows"]
    x = np.array([row["k_over_T"] for row in rows])
    k = data["k"]
    eta = (4 * np.pi * k / (3 * x)) ** 2
    stokes = eta * data["height"] ** 2 * k**3
    straight = np.array([row["Gamma_straight"] for row in rows]) / stokes
    total = np.array([row["Gamma_ripple"] for row in rows]) / stokes
    excess = total - straight
    mirror = np.array([row["Gamma_mirror"] for row in rows]) / stokes
    # The slopes span intervals in k/T, so take the midpoint before inverting the axis
    midpoint = 2 / (x[:-1] + x[1:])
    step = np.diff(x)
    return {
        "T_over_k": 1 / x,
        "normalized_straight": straight,
        "normalized_total": total,
        "normalized_excess": excess,
        "normalized_mirror": mirror,
        "midpoint_T_over_k": midpoint,
        "activation_mirror": -np.diff(np.log(mirror)) / step,
        "activation_excess": -np.diff(np.log(excess)) / step,
    }


def resolved():
    """Compare the charged wall coefficients and the fixed-density crossing with clean theory."""
    rows = read_json(DATA / "planar_response.json")["5.000000"]["refined"]
    q = np.array([row["q"] for row in rows])
    s = np.array([row["S_over_eta"] for row in rows]) / 4
    spline = CubicSpline(np.r_[0, q], np.r_[0, np.log(s)])

    def stress(x):
        return np.where(x <= q[-1], np.exp(spline(np.minimum(x, q[-1]))), 0.0)

    matrix = [
        row
        for row in read_json(DATA / "strip_wall_matrix.json")
        if row["role"] == "main"
    ]
    matrix.sort(key=lambda row: row["k_over_T"])
    kk = np.linspace(0.05, 17.5, 300)
    report = read_json(DATA / "fixed_density_crossing.json")
    prediction, direct = report["prediction"], report["direct"]
    t = np.linspace(1, 2, 301)
    temperatures = [row["T"] for row in prediction]
    interpolated = [
        np.exp(
            PchipInterpolator(
                temperatures, np.log([row["C"][j] for row in prediction])
            )(t)
        )
        for j in range(2)
    ]
    return {
        "curve_k_over_T": kk,
        "curve_drift": response.attenuation(stress)(kk),
        "curve_incoherent": np.ones_like(kk),
        "resolved_k_over_T": [row["k_over_T"] for row in matrix],
        "resolved_drift": [row["UU_over_viscous"] for row in matrix],
        "resolved_incoherent": [row["JJ_over_classical"] for row in matrix],
        "density_curve_temperature": t,
        "density_curve_resistance": interpolated,
        "density_resolved_temperature": [row["T"] for row in direct],
        "density_resolved_resistance": [
            [row[label]["transport"]["C"] for row in direct]
            for label in ("coarse", "fine")
        ],
        "crossing": report["crossing"],
    }
