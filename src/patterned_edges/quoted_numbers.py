"""Numbers and checks quoted in the Letter and supplement."""

import numpy as np
from numpy.polynomial.chebyshev import chebval
from scipy.constants import Boltzmann, hbar
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

from . import response as r
from .dirac_termination import wall_drag
from .edge_estimates import THERMAL_NM_K, wall_share, zigzag
from .paths import read_json


def metric_check():
    """Compare the two gauges at 301 depths for the waves in Letter Fig. 1(a)."""
    import holograpy as hp

    depth = np.linspace(0, 1, 301)
    for wave in (3, 12):
        profile = r.neutral_profile(wave, depth)[0]
        for orders in ((32, 24, 18), (48, 28, 19)):
            full = hp.planar_response(wave, orders, chemical_potential=0, radial=True)
            fixed_redshift = np.full_like(depth, np.nan)
            for lo, hi, fields in full["radial_response"]:
                mask = (depth >= lo) & (depth <= hi)
                u = depth[mask]
                time, radial, _, yy, _, _ = chebval(
                    1 - 2 * (u - lo) / (hi - lo), fields
                )
                fixed_redshift[mask] = (
                    2 + yy - 2 * (1 - u**3) / (2 + u**3) * (radial + (1 - u) * time)
                ) / 2
            np.testing.assert_allclose(profile, fixed_redshift, rtol=0, atol=1e-8)
            print(
                "metric check at q/T",
                wave,
                "orders",
                orders,
                "max profile error",
                max(abs(profile - fixed_redshift)),
                "horizon error",
                abs(profile[-1] - fixed_redshift[-1]),
            )


def ripple_comparison(stress, holo):
    """Compare ripple drags at matched low-momentum viscosity, given the clean
    stress in units of 4 eta and the single-ripple drag in Stokes units.
    """
    kinetic_stress = r.kinetic_stress(r.MATCHED)
    kinetic = r.attenuation(kinetic_stress)
    q = np.array([1, 3, 4.4])
    print("q/T, S_holo/(4 eta), S_kin/(4 eta)")
    print(np.column_stack((q, stress(q), kinetic_stress(q))))
    maximum = minimize_scalar(
        lambda u: -abs(kinetic_stress(u) / stress(u) - 1),
        bounds=(0, 4.4),
        method="bounded",
    )
    print(
        "peak fractional spectrum difference through 4.4T",
        -maximum.fun,
        "at",
        maximum.x,
    )

    xi = np.array([0.1, 0.3, 0.5])
    fh, nh = r.gaussian_wall(holo, xi)
    fk, nk = r.gaussian_wall(kinetic, xi)
    print("xi*T, A_holo, A_kin, n_holo, n_kin, |A_kin/A_holo-1|")
    print(np.column_stack((xi, fh, fk, nh, nk, abs(fk / fh - 1))))
    xi = np.geomspace(0.5, 1000, 1001)
    errors = abs(r.gaussian_wall(kinetic, xi)[0] / r.gaussian_wall(holo, xi)[0] - 1)
    print(
        "peak Gaussian difference from xi*T=.5 to 1000",
        max(errors),
        "at",
        xi[np.argmax(errors)],
    )

    x = np.array([10.0, 15.0, 20.0, 30.0])
    print("activation at fixed k, columns k/T =", x)
    print("holographic", r.activation(holo, x))
    for ell in (r.MATCHED, 1.5, 10, 100, np.inf):
        att = (
            r.attenuation(r.free_stress)
            if np.isinf(ell)
            else r.attenuation(r.kinetic_stress(ell))
        )
        print("kinetic, ell_mfp*T =", ell, r.activation(att, x))
    print("holographic b_visc/b at k/T =", x, holo(x))
    half = brentq(lambda u: r.activation(holo, u) - 0.5, 8, 12)
    print("half-energy crossing", half, "drag fraction", holo(half))
    print(
        "one percent of viscous drag at k/T", brentq(lambda u: holo(u) - 0.01, 10, 15)
    )

    def billiard_peak(att, ell):
        return minimize_scalar(
            lambda u: -3 * np.pi / 16 * ell * u * att(u),
            bounds=(0.01, 30),
            method="bounded",
        )

    print("maximum drag of a sinusoid relative to the billiard value")
    for tag, ell in (
        ("holographic", r.MATCHED),
        ("kinetic", r.MATCHED),
        ("kinetic", 1.5),
        ("kinetic", 10),
        ("kinetic", 100),
    ):
        att = holo if tag == "holographic" else r.attenuation(r.kinetic_stress(ell))
        peak = billiard_peak(att, ell)
        print(tag, ell, "k/T", peak.x, "billiard fraction", -peak.fun)

    angles = np.unique(
        np.r_[np.linspace(0, np.pi / 2, 161), np.pi / 2 - np.geomspace(1e-5, 0.1, 41)]
    )

    def edge_rate(theta, x):
        # In thermal units, the single ripple's Stokes normalization brings a factor x³
        def att(u):
            continuum_and_edge = (
                zigzag(u)
                if theta == np.pi / 2
                else sum(wall_drag(u, theta, order=96, thermal_window=60))
            )
            return continuum_and_edge / u**3

        return r.activation(att, x)

    for u in (6, 10, 15, 20, 30):
        print(
            "edge rates at k/T",
            u,
            "flat",
            edge_rate(np.pi / 2, u),
            "nearly flat (theta/pi=.499)",
            edge_rate(0.499 * np.pi, u),
        )
    for u in (10, 15):
        rates = [edge_rate(theta, u) for theta in angles]
        print(
            "maximum over",
            len(angles),
            "edges at k/T",
            u,
            max(rates),
            "theta/pi",
            angles[np.argmax(rates)] / np.pi,
        )

    print("alpha", r.ALPHA, "1/(alpha-1/2)", 1 / (r.ALPHA - 0.5))
    period_nm = 2 * np.pi * hbar * 1e6 / (10 * Boltzmann * 60) * 1e9
    print("graphene ripple period [nm] at v=1e6 m/s, T=60 K, k/T=10", period_nm)

    wave_nm = 2 * np.pi / 80
    amplitude_nm = 1.0
    for temperature in (60, 40):
        x = wave_nm * THERMAL_NM_K / temperature
        slip_um = 1e-3 / (amplitude_nm**2 * wave_nm**3 * holo(x))
        loss, _ = wall_share(slip_um, r.MATCHED, temperature, width=1.0, lmr=1.5)
        background_nm = amplitude_nm * np.sqrt(8 * holo(x) / holo(x / 2))
        print(
            "ripple T [K], slip [um], heat loss [%], equal-drag half-wave-number height [nm]",
            temperature,
            slip_um,
            100 * loss,
            background_nm,
        )


def channel_checks(stress):
    """Check the resolved channels against the clean stress spectrum in units of 4 eta."""
    sweeps = read_json(r.DATA / "wall-sweeps.json")
    wall = sweeps["random"]
    k = wall["k0"] * np.arange(1, 1 + len(wall["amplitudes"]))
    a = np.array(wall["amplitudes"])
    drag_errors = []
    width_effects = []
    for row in wall["rows"]:
        T, W = row["T"], row["width"]
        factors = np.array([r.strip_sum(stress, v / T, W * T) for v in k])
        prediction = (4 * np.pi * T / 3) ** 2 * np.sum(a**2 * k**3 * factors)
        drag_errors.append(abs(row["UU"] / prediction - 1))
        width_effects.append(
            abs(
                np.sum(a**2 * k**3 * r.attenuation(stress)(k / T))
                / np.sum(a**2 * k**3 * factors)
                - 1
            )
        )
    drags = [row["UU_over_visc"] for row in wall["rows"]]
    widths = [row["JJ_over_classical"] for row in wall["rows"]]
    temps = [row["T"] for row in wall["rows"]]
    print(
        "random wall, rms slope",
        np.linalg.norm(a * k) / np.sqrt(2),
        "cooling factor",
        max(temps) / min(temps),
        "drag endpoints",
        drags[0],
        drags[-1],
        "max relative drag error",
        max(drag_errors),
        "max finite-width drag correction",
        max(width_effects),
        "relative lost-width variation",
        max(widths) / min(widths) - 1,
    )
    steep = sweeps["steep"]
    accepted = [row for row in steep if row["accepted"]]
    for x in (2, 6):
        row = max(
            (row for row in accepted if row["k_over_T"] == x), key=lambda row: row["ka"]
        )
        print(
            "steep sinusoid, k/T",
            x,
            "ka",
            row["ka"],
            "drag relative to second order",
            row["UU_over_second"],
            "Stokes",
            row["stokes_rule"],
        )
    print(
        "largest relative Ohmic error",
        max(abs(row["JJ_over_classical"] / row["ohm"] - 1) for row in accepted),
    )
    compare = read_json(r.DATA / "fixed_density_crossing.json")
    print("fixed density, crossing T/T0", compare["crossing"])
    for method in ("prediction", "direct"):
        points = compare[method]
        print(
            method,
            "fine/coarse resistance at T0 and 2T0",
            points[0]["ratio"],
            points[-1]["ratio"],
        )


def classical(delta):
    """Return the specular drag at wall tilt delta, in radians, relative to its quadratic limit."""

    def tilted(d):
        return quad(
            lambda a: np.sin(a + d) * (np.cos(a) - np.cos(a + 2 * d)) * np.cos(a),
            max(0, -d),
            np.pi - max(0, d),
        )[0]

    return (tilted(delta) + tilted(-delta)) / 2 / delta**2 / (8 / 3)


def flat_edge(v):
    """The flat-edge drag of edge_estimates.zigzag at k/T=v, by an independent quadrature."""

    def momenta(e):
        return quad(
            lambda p: np.sqrt(max((e * e - p * p) * (e * e - (p + v) ** 2), 0)),
            -e,
            e - v,
            limit=200,
        )[0]

    return (
        v**2
        / (2 * np.pi**2)
        * quad(lambda e: r.thermal(e) * momenta(e), v / 2, v / 2 + 50, limit=200)[0]
    )


def main():
    """Print the checks and numerical values quoted in the paper."""
    metric_check()
    s = r.holographic_stress()
    att = r.attenuation(s)
    ripple_comparison(s, att)
    channel_checks(s)
    print("half height q/T", brentq(lambda x: s(x) - 0.5, 2, 8))
    rows = read_json(r.DATA / "spectrum_mu0p01.json")
    q = np.array([x["q_over_T"] for x in rows])
    ref = np.array([x["S_over_eta"] for x in rows]) / 4
    m = q < 20
    print(
        "against independent spectrum at mu/T=0.01, max rel",
        np.max(abs(s(q[m]) / ref[m] - 1)),
    )
    M = 4 * quad(lambda x: x**3 * s(x), 0, 110, limit=400)[0]
    print("M", M, "prefactor 5M/(8 sqrt(2pi))", 5 * M / (8 * np.sqrt(2 * np.pi)))
    # The conversion from viscosity to enthalpy uses eta/w = 1/(4 pi T)
    print(
        "amplitude Gamma/(S0 w T^3) neutral holography",
        5 / (16 * np.pi) * M / (4 * np.pi),
    )
    print("WKB rate", 2 * r.ZH * quad(lambda u: 1 / np.sqrt(1 - u**3), 0, 1)[0])
    xs = np.array([0.02, 0.03, 0.05, 0.1, 0.2, 0.5, 1, 2, 10])
    F, n = r.gaussian_wall(att, xs)
    print("xi", xs, "\n b_visc/b", F, "\n exponent", n)
    short = M * 5 / (8 * np.sqrt(2 * np.pi)) * xs**4 / (4 * np.sqrt(2 / np.pi))
    print(" T^-4 law / full", short / F)
    print(
        "drag half at xi T =",
        brentq(lambda x: r.gaussian_wall(att, x)[0][0] - 0.5, 0.1, 5),
    )
    print(
        "exponent = 2 at xi T =",
        brentq(lambda x: r.gaussian_wall(att, x)[1][0] - 2, 0.05, 2),
    )
    ker = r.modulus_kernel()
    print(
        "delta_J/cl",
        [(x, r.lost_width(ker, x)) for x in (0.03, 0.1, 0.3, 1, 3, 10)],
        "order",
        r.lost_width(ker, 0.1, 36),
    )
    width_error = minimize_scalar(
        lambda x: -abs(r.lost_width(ker, x) - 1), bounds=(0.3, 1), method="bounded"
    )
    print(
        "peak lost-width deviation above xi*T=.3", -width_error.fun, "at", width_error.x
    )
    mu = 5
    zh = 6 / (np.sqrt((4 * np.pi) ** 2 + 3 * mu**2) + 4 * np.pi)
    print(
        "flat-strip plasma/soliton crossing WT at mu/T=5",
        2 * np.pi * zh / (3 * (1 + (mu * zh / 2) ** 2) ** (1 / 3)),
    )
    moduli = read_json(r.DATA / "incoherent_modulus.json")["neutral"]
    print(
        "neutral modulus against independent quadratic solution",
        max(
            abs(row["previous_K"] - row["K"])
            for row in moduli
            if 2 <= row["q_over_T"] <= 32
        ),
    )
    x_high = np.array([80, 100])
    prefactor = att(x_high) * np.exp(r.ALPHA * x_high) / x_high**2.5
    print(
        "holographic WKB prefactor, relative change from k/T=80 to 100",
        prefactor[-1] / prefactor[0] - 1,
    )
    for v in (80, 120):
        direct = sum(wall_drag(v, 0, 128, 60))
        print(
            "free Dirac drag above its leading asymptote at k/T",
            v,
            direct / (v**4 * np.exp(-v / 2) / (8 * np.pi)) - 1,
        )
    for ell in (3, 10, 100, 1000):
        k = r.kinetic_stress(ell)
        xk = np.geomspace(0.03, 3000, 400)
        _, nk = r.gaussian_wall(r.attenuation(k), xk)
        print(
            "ell",
            ell,
            "S/4eta at q*ell=1e-2",
            k(1e-2 / ell),
            "S*q/2w at q=min(.05,1000/ell)",
            k(min(0.05, 1000 / ell)) * min(0.05, 1000 / ell) * ell / 2,
            "flattest exponent",
            [(round(x, 3), round(n, 3)) for x, n in zip(xk, nk)][
                int(
                    np.argmin(
                        np.where(
                            (nk > 0.3) & (nk < 2.5), abs(np.gradient(nk, np.log(xk))), 9
                        )
                    )
                )
            ],
            "exponent at xi=0.5*sqrt(ell)",
            np.interp(0.5 * ell**0.5, xk, nk),
        )
    for th in (0, np.pi / 6, np.pi / 3):
        print(
            "theta/pi",
            th / np.pi,
            "Gamma/(4wk^2/3pi) at k=.01",
            sum(wall_drag(0.01, th, 200, 60))
            / (4 * 2 * r.ENTHALPY * 1e-4 / (3 * np.pi)),
        )

    def neutral_drag(k):
        return k**3 * att(k)

    print(
        "neutral crossing k,2k",
        brentq(lambda k: neutral_drag(2 * k) - neutral_drag(k), 3, 6),
    )
    for q0 in (3, 12):
        print("tau at", q0, r.neutral_profile(q0))

    # Short texture samples a flat height spectrum over the thermally active modes
    nodes, weights = np.polynomial.legendre.leggauss(300)
    t = (nodes + 1) / 2
    k = 200 * t**2
    for th in (0, np.pi / 12, np.pi / 6, np.pi / 4, np.pi / 3):
        parts = np.array([wall_drag(v, th, 140, 60) for v in k])
        amp = (2 / np.pi) * (200 * t * weights) @ parts / (2 * r.ENTHALPY)
        print(
            "short-texture prefactor theta/pi",
            th / np.pi,
            "continuum, bound",
            amp,
            "total",
            amp.sum(),
        )
    x60, w60 = np.polynomial.legendre.leggauss(60)
    half = [flat_edge(v) for v in 60 * ((x60 + 1) / 2) ** 2]
    print(
        "theta = pi/2",
        (2 / np.pi) * np.dot(60 * (x60 + 1) / 2 * w60, half) / (2 * r.ENTHALPY),
    )
    free = r.attenuation(lambda q: 2 * r.free_stress(q))
    for v in (1.0, 4.0, 16.0):
        print("mirror check k/T", v, v**3 * free(v) / 4, sum(wall_drag(v, 0, 160, 60)))

    print(
        "specular trajectories relative to the ballistic law",
        classical(0.1),
        classical(1e-3),
    )
