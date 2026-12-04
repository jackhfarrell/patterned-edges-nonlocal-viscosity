"""Quadratic anisotropy of the neutral Weyl solution.

The two spatial factors agree at first order. At second order, the anisotropy
chi2 = mean(gamma2 - delta2) obeys d/dz[(f/z**2) d chi2/dz] = 2 Src/z**4, which
we integrate from chi2(0)=0 with no shear flux through the horizon, a condition
that excludes the logarithmic solution there and leaves R2 = chi2(1)/2.
"""

import numpy as np
from numpy.polynomial import chebyshev as C
from numpy.polynomial.legendre import leggauss

from .neutral_weyl_nonlinear import Problem


def first_order(P, h=1e-6):
    """Return the finite-difference Jacobian and the fields linear in the Weyl amplitude."""
    n = int(np.prod(P.shape))
    J = np.array(
        [(P.residual(h * e) - P.residual(-h * e)) / (2 * h) for e in np.eye(n)]
    ).T
    c = np.cos(P.k * P.x)
    M, w = P.Mx, 1e2
    rhs = np.zeros(J.shape[0])
    rhs[-4 * M :] = np.concatenate([np.zeros(M), w * c, w * c, np.zeros(M)])
    u1, *_ = np.linalg.lstsq(J, rhs, rcond=1e-10)
    return J, u1


def blocks(P, vec):
    """Read the five interior equations from the residual vector, before the boundary rows."""
    m = (P.Nz - 1) * P.Mx
    return [vec[i * m : (i + 1) * m].reshape(P.Nz - 1, P.Mx) for i in range(5)]


def run(kT, Nz, Mx, eta=1e-4, check=False):
    """Find the regular quadratic shear and the resistance it gives.

    eta is the centered-difference step in source amplitude, and check=True
    tests the discretized mean shear operator against its exact action on chi=z**2.
    """
    P = Problem(Nz, Mx, kT, 0.0)
    J, u1 = first_order(P)
    _, g1, d1 = u1.reshape(P.shape)
    zin = P.z[1:-1]
    r0 = P.residual(np.zeros_like(u1))
    quad = (P.residual(eta * u1) + P.residual(-eta * u1) - 2 * r0) / (2 * eta**2)
    _, Ey, _, Exx, _ = blocks(P, quad)
    src = (Exx + Ey).mean(axis=1)
    if check:
        # This pure shear profile gives a closed-form check of the linear operator
        chi = P.z**2
        u = np.zeros(P.shape)
        u[1] = chi[:, None] / 2
        u[2] = -chi[:, None] / 2
        _, Ey_l, _, Exx_l, _ = blocks(P, J @ u.ravel())
        lin = (Exx_l + Ey_l).mean(axis=1)
        f = 1 - zin**3
        fp = -3 * zin**2
        expected = -(zin**4) * (fp / zin - f / zin**2)
        print(
            "  operator check max |lin - expected| =",
            np.max(abs(lin - expected)),
            " max |expected| =",
            np.max(abs(expected)),
        )
    # The source is known at interior nodes, but the flux integral starts at the horizon
    s = 1 - 2 * zin
    coef = C.chebfit(s, src, deg=len(zin) - 1)
    xg, wg = leggauss(200)
    zq = (xg + 1) / 2
    wq = wg / 2

    def inner(z):
        zz = 1 + (z - 1) * zq
        source = C.chebval(1 - 2 * zz, coef)
        return (z - 1) * np.sum(wq * 2 * source / zz**4)

    # The shear flux vanishes at the horizon and cancels the pole in 1/f
    vals = np.array([zq_**2 / (1 - zq_**3) * inner(zq_) for zq_ in zq])
    chi1 = np.sum(wq * vals)
    transfer = 2 * np.mean(d1[-1] * np.cos(P.k * P.x))
    aniso1 = np.max(abs(g1 - d1))
    return {
        "R2": chi1 / 2,
        "transfer": transfer,
        "aniso1": aniso1,
        "src_scale": np.max(abs(src)),
    }


if __name__ == "__main__":
    r = run(2.0, 22, 6, check=True)
    for kT in (0.5, 1.0, 2.0, 4.0, 6.0, 8.0):
        for Nz, Mx in ((22, 6), (30, 8), (38, 10)):
            r = run(kT, Nz, Mx)
            print(
                f"k/T={kT} Nz={Nz} Mx={Mx}: transfer {r['transfer']:.6f}  max|gamma1-delta1| {r['aniso1']:.1e}"
                f"  max|Src| {r['src_scale']:.2e}  R2 = {r['R2']:+.4e}",
                flush=True,
            )
