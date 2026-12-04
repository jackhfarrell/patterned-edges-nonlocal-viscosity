"""Find the charged wall matrix from two independent horizon flows."""

from pathlib import Path

import holograpy as hp
import numpy as np
from scipy.interpolate import BarycentricInterpolator as Bary
from scipy.interpolate import CubicSpline

from ..paths import DATA, RESULTS, read_json, write_json

OUT = DATA / "strip_wall_matrix.json"


def charged_cases():
    """Prepare the paper's charged strips and their grid and ripple-height checks."""
    from .charged_transport import equilibrate, weak_background

    main_grids = (
        (4, 14, 17),
        (6, 11, 15),
        (8, 14, 17),
        (10, 12, 17),
        (12, 12, 17),
        (16, 14, 17),
    )
    coarse_grids = (
        (4, 9, 13),
        (6, 9, 13),
        (8, 9, 13),
        (10, 11, 15),
        (12, 11, 15),
        (16, 12, 17),
    )
    coarse = [
        ("grid", weak_background(k, 0.003, degree, nx), k, 0.003, 1.5)
        for k, degree, nx in coarse_grids
    ]
    main = [
        (
            "main",
            weak_background(k, 0.003, degree, nx, seed=grid[1] / "background.npz"),
            k,
            0.003,
            1.5,
        )
        for (k, degree, nx), grid in zip(main_grids, coarse, strict=True)
    ]
    cell = equilibrate(
        RESULTS / "strong_walls" / "W12_a0_b0.1_p10_x17_layers_cell",
        width=12,
        height=0.1,
        k=0.25,
        T=0.5,
        mu_over_T=5,
        degree=10,
        nx=17,
        cell=True,
    )
    main.append(("main", cell, 1.0, 0.1, 2.0))
    heights = [
        ("height", weak_background(k, height, 14, 17), k, height, 1.5)
        for k in (4, 8, 16)
        for height in (0.0015, 0.006)
    ]
    fixed_density = read_json(DATA / "fixed_density_crossing.json")["direct"][-1]
    density = [
        ("density", Path(fixed_density[label]["trace"][-1]["folder"]), k, 0.003, 1.2)
        for label, k in (("coarse", 8), ("fine", 16))
    ]
    return main + heights + coarse + density


class Planar:
    def __init__(self, rows):
        q = np.array([r["q"] for r in rows])
        self.lc = CubicSpline(q, np.log(np.array([r["c"] for r in rows]) / q**2))
        self.lt = CubicSpline(np.r_[0, q], np.r_[0, np.log([r["tau"] for r in rows])])
        self.ls = CubicSpline(
            np.r_[0, q], np.r_[np.log(4), np.log([r["S_over_eta"] for r in rows])]
        )

    def c(self, q):
        """Proper horizon charge response at q/T, splined as log(c/q²)."""
        return np.exp(self.lc(q)) * q**2

    def tau(self, q):
        """Horizon metric transfer at q/T, normalized to one at q=0."""
        return np.exp(self.lt(q))

    def spectrum(self, q):
        """Charged stress S(q)/eta at q/T, with S(0)/eta=4."""
        return np.exp(self.ls(q))


def solve(path, nx, ny, rtol=1e-12):
    """Solve both unit-flux problems on a grid independent of the background mesh."""
    return hp.horizon_transport(hp.load_background(path), nx=nx, ny=ny, rtol=rtol)


def entries(response, window):
    """Fit the heat- and charge-driven flows over the central strip |Y| <= window.

    Y is proper transverse distance in units of the planar horizon scale. A
    parabola fits the mean velocity and a constant the relative current, and the
    two independent drives give two equations for each row of the wall matrix.
    """
    problem, s = response.problem, response.horizon
    p, ref = problem.parameters, problem.reference
    scale = (p.L / ref.zh) ** 2
    eta, rho0, W = (
        scale / (2 * p.kappa2),
        p.mu / (p.gF2 * ref.zh) / scale,
        problem.grid.width,
    )
    y, gy = s.grid.y, np.sqrt(s.metric[..., 1, 1] / scale)
    Y = np.empty_like(gy)
    nodes, w = np.polynomial.legendre.leggauss(60)
    ip = Bary(y, gy.T, axis=0)
    for j, yy in enumerate(y):
        Y[:, j] = (ip(yy * (nodes + 1) / 2) * w[:, None]).sum(0) * yy / 2
    Yg = np.linspace(-window, window, 61)
    rows, parabola, uniform = [], [], []
    drives = (
        (response.profiles.unit_velocity_flux, 1.0, 0.0),
        (response.profiles.unit_electric_flux, 0.0, 1.0),
    )
    for (v, j), qv, qc in drives:
        vs, js = np.empty((Y.shape[0], Yg.size)), np.empty((Y.shape[0], Yg.size))
        for i in range(Y.shape[0]):
            f, dY = Bary(y, Y[i]), np.gradient(Y[i], y)
            yc = np.interp(Yg, Y[i], y)
            for _ in range(6):
                yc = yc - (f(yc) - Yg) / np.interp(yc, y, dY)
            vs[i], js[i] = Bary(y, v[i])(yc), Bary(y, j[i])(yc)
        vm, jm = vs.mean(0), js.mean(0)
        c = np.polyfit(Yg**2, vm, 1)
        jj = scale * jm.mean()
        parabola.append(
            np.abs(np.polyval(c, Yg**2) - vm).max() / np.abs(vm).max()
            if np.any(vm)
            else 0.0
        )
        uniform.append(np.ptp(scale * jm) / abs(jj) if np.any(jm) else 0.0)
        rows.append(
            (c[1] + c[0] * W**2 / 4, jj, -eta * c[0] * W, (qc - rho0 * qv - jj * W) / 2)
        )
    M = np.array([r[:2] for r in rows])
    guu, guj = np.linalg.solve(M, [r[2] for r in rows])
    gju, gjj = -p.gF2 * np.linalg.solve(M, [r[3] for r in rows])
    return {
        "UU": guu,
        "UJ": guj,
        "JU": gju,
        "JJ": gjj,
        "parabola": max(parabola),
        "uniform": max(uniform),
    }


def theory(problem, s, k, a, planar):
    """Predict the wall matrix at ripple height a using the clean-brane spectrum."""
    p, ref = problem.parameters, problem.reference
    T, W, L = p.T, problem.grid.width, s.grid.length
    scale = (p.L / ref.zh) ** 2
    eta, rho = scale / (2 * p.kappa2), p.mu / (p.gF2 * ref.zh)
    y = np.arange(0, int(39 * T * W / np.pi) + 1, 2) * np.pi / W
    q = np.hypot(k, y)
    keep = q < 39.9 * T
    y, q = y[keep], q[keep]
    # Reflection leaves only even transverse modes in the strip sum
    w = np.where(y == 0, 1, 2) / W
    c, tau, spec = planar.c(q / T), planar.tau(q / T), planar.spectrum(q / T) * eta
    N = np.sum(s.weights * s.density) / L
    A = np.sum(s.weights * s.root) / L
    return {
        "UU": a**2 * k**2 * np.sum(w * (k / q) ** 4 * spec),
        "UU_viscous": eta * k**3 * a**2,
        "UJ_dynamic": 2 * p.gF2 * rho * a**2 * k**6 * np.sum(w * c * tau / q**6),
        "UJ_static": -p.gF2 * (N - rho / scale * A) / 2,
        "JJ_classical": p.gF2 * k * a**2 / 2,
        "JJ_fluid": -(p.gF2**2 * rho**2 / eta)
        * a**2
        * k**4
        * np.sum(w * c**2 * y**2 / q**8),
        "UJ_unit": p.gF2 * rho * k * a**2 / 2,
    }


def main():
    """Write the charged wall matrix and its checks."""
    tables = {
        float(k): Planar(v["refined"])
        for k, v in read_json(DATA / "planar_response.json").items()
    }
    out = []
    for role, folder, k, a, window in charged_cases():
        path = Path(folder) / "background.npz"
        response = solve(path, 17, 60)
        problem = response.problem
        p = problem.parameters
        mu = min(tables, key=lambda m: abs(m - p.mu / p.T))
        assert abs(mu - p.mu / p.T) < 1e-3, p.mu / p.T
        r = entries(response, window)
        alt = entries(solve(path, 25, 90), window)
        t = theory(problem, response.horizon, k, a, tables[mu])
        checks_path = Path(folder) / "checks.json"
        checks = read_json(checks_path) if checks_path.exists() else {}
        row = {
            "role": role,
            "folder": str(folder),
            "k_over_T": k / p.T,
            "mu_over_T": p.mu / p.T,
            "ka": k * a,
            "W_k": problem.grid.width * k,
            "resolved": r,
            "theory": t,
            "UU_over_viscous": r["UU"] / t["UU_viscous"],
            "UU_over_theory": r["UU"] / t["UU"],
            "JJ_over_classical": r["JJ"] / t["JJ_classical"],
            "JJ_fluid_fraction": t["JJ_fluid"] / t["JJ_classical"],
            "UJ_over_theory": r["UJ"] / (t["UJ_dynamic"] + t["UJ_static"]),
            "reciprocity": r["JU"] / r["UJ"] - 1,
            "horizon_grid_change": max(
                abs(alt[e] / r[e] - 1) for e in ("UU", "UJ", "JJ")
            ),
            "einstein_max": checks.get("dense", {}).get("einstein_max"),
            "junction_max": checks.get("dense", {}).get("junction_max"),
        }
        out.append(row)
        print(
            role,
            f"k/T={row['k_over_T']:g} mu/T={row['mu_over_T']:.3f} ka={row['ka']:g}",
            f"UU/visc {row['UU_over_viscous']:.4f} UU/th {row['UU_over_theory']:.5f} JJ/cl {row['JJ_over_classical']:.5f}",
            f"(fluid {row['JJ_fluid_fraction']:+.5f}) UJ/th {row['UJ_over_theory']:.5f} UJ/unit {r['UJ'] / t['UJ_unit']:+.5f}",
            f"dyn {t['UJ_dynamic'] / t['UJ_unit']:+.5f} stat {t['UJ_static'] / t['UJ_unit']:+.5f} recip {row['reciprocity']:.1e}",
            f"grid {row['horizon_grid_change']:.1e} E {row['einstein_max']}",
            flush=True,
        )
    write_json(OUT, out)


if __name__ == "__main__":
    main()
