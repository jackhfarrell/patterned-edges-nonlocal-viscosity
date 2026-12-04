"""Clean charged-brane response for the wall matrix."""

from multiprocessing import Pool

import holograpy as hp
import numpy as np

from ..paths import DATA, write_json

OUT = DATA / "planar_response.json"
Q = np.unique(
    np.r_[np.arange(0.5, 4, 0.25), np.arange(4, 30, 0.5), np.arange(30, 41, 1.0)]
)
ORDERS = {"base": (20, 16, 12), "refined": (24, 20, 16)}
# These values of mu/T give the same reference density at T=1 and T=2
MU = (5.0, 1.3718898414695415)


def one(task):
    """Metric and proper charge responses of one mode at the given q/T and mu/T."""
    q, mu, orders = task
    r = hp.planar_response(float(q), orders, chemical_potential=mu)
    return {
        "q": float(q),
        "tau": r["horizon_metric"] / 2,
        "c": r["horizon_proper_charge"],
        "S_over_eta": r["S_over_eta"],
        "S_electric_over_eta": r["S_electric_over_eta"],
        "residual": r["residual_max"],
    }


def generate():
    """Write the charged planar response on the paper's common grid."""
    out = {}
    with Pool(6) as pool:
        for mu in MU:
            out[f"{mu:.6f}"] = {
                name: pool.map(one, [(q, mu, o) for q in Q])
                for name, o in ORDERS.items()
            }
            a, b = (out[f"{mu:.6f}"][n] for n in ORDERS)
            print(
                mu,
                "max relative change between orders:",
                {
                    k: max(abs(x[k] / y[k] - 1) for x, y in zip(a, b))
                    for k in ("tau", "c", "S_over_eta")
                },
                flush=True,
            )
    write_json(OUT, out)


def generate_near_neutral():
    """Write the clean response at mu/T=0.01."""
    waves = np.r_[
        np.linspace(0.1, 2, 8), np.arange(2.25, 12.25, 0.25), np.arange(12.5, 25.5, 0.5)
    ]
    rows = []
    for q in waves:
        result = hp.planar_response(float(q), (20, 16, 12), chemical_potential=0.01)
        rows.append(
            {key: result[key] for key in ("q_over_T", "S_over_eta", "residual_max")}
        )
    write_json(DATA / "spectrum_mu0p01.json", rows)
