"""Solve the neutral Einstein equations for a Weyl ripple.

With z_h=1, so that T=3/(4 pi), and with g_zx=0 and f=1-z**3, the metric
factors along t, z, x and y are f*(1+a)/z**2, (1-a)/(z**2*f), (1+g)/z**2 and
(1+d)/z**2. At the boundary a=0 and g=d=exp(eps cos(kx))-1, and a vanishes too
at the horizon, where the basis is regular. The interior equations hold at
Chebyshev nodes, and the resistance is the x average of sqrt((1+g)/(1+d)) there.
"""

import argparse

import numpy as np


def cheb(N):
    """Return the Chebyshev nodes and first derivative on 0 <= z <= 1."""
    j = np.arange(N + 1)
    s = np.cos(np.pi * j / N)
    c = np.r_[2, np.ones(N - 1), 2] * (-1) ** j
    S = np.tile(s, (N + 1, 1)).T
    D = np.outer(c, 1 / c) / (S - S.T + np.eye(N + 1))
    D -= np.diag(D.sum(axis=1))
    return (1 - s) / 2, -2 * D


def fourier(M, period):
    """Return M equally spaced points and the derivative for one periodic cell."""
    x = period * np.arange(M) / M
    h = 2 * np.pi / M
    col = np.r_[0, 0.5 * (-1) ** np.arange(1, M) / np.tan(np.arange(1, M) * h / 2)]
    D = np.array([[col[(i - j) % M] for j in range(M)] for i in range(M)]) * (
        2 * np.pi / period
    )
    return x, D


class Problem:
    def __init__(self, Nz, Mx, kT, eps):
        self.z, self.Dz = cheb(Nz)
        self.k = kT * 3 / (4 * np.pi)
        self.x, self.Dx = fourier(Mx, 2 * np.pi / self.k)
        self.eps = eps
        self.Nz, self.Mx = Nz, Mx
        self.inner = slice(1, Nz)
        self.shape = (3, Nz + 1, Mx)

    def derivs(self, u):
        """Return the metric fields and their z, x, zz, xx and zx derivatives."""
        Dz, Dx = self.Dz, self.Dx
        uz = np.einsum("ij,jm->im", Dz, u)
        ux = u @ Dx.T
        uzz = np.einsum("ij,jm->im", Dz, uz)
        uxx = ux @ Dx.T
        uzx = uz @ Dx.T
        return u, uz, ux, uzz, uxx, uzx

    def residual(self, U):
        """Evaluate the bulk equations and the boundary conditions in one residual vector."""
        a, g, d = U.reshape(self.shape)
        z = self.z[:, None]
        f, fp, fpp = 1 - z**3, -3 * z**2, -6 * z
        A, Az, Ax, Azz, Axx, Azx = self.derivs(a)
        G, Gz, Gx, Gzz, Gxx, Gzx = self.derivs(g)
        Dd, Dz_, Dx_, Dzz, Dxx, Dzx = self.derivs(d)
        sl = (self.inner, slice(None))
        z, f, fp, fpp = z[self.inner], f[self.inner], fp[self.inner], fpp[self.inner]
        A, Az, Ax, Azz, Axx, Azx = (t[sl] for t in (A, Az, Ax, Azz, Axx, Azx))
        G, Gz, Gx, Gzz, Gxx, Gzx = (t[sl] for t in (G, Gz, Gx, Gzz, Gxx, Gzx))
        Dd, Dz_, Dx_, Dzz, Dxx, Dzx = (t[sl] for t in (Dd, Dz_, Dx_, Dzz, Dxx, Dzx))
        # Keep the background blackening and AdS factors explicit in log N and log L
        nu_z = fp / (2 * f) + Az / (2 * (1 + A)) - 1 / z
        nu_x = Ax / (2 * (1 + A))
        nu_zz = (
            (fpp * f - fp**2) / (2 * f**2)
            + Azz / (2 * (1 + A))
            - Az**2 / (2 * (1 + A) ** 2)
            + 1 / z**2
        )
        nu_xx = Axx / (2 * (1 + A)) - Ax**2 / (2 * (1 + A) ** 2)
        nu_zx = Azx / (2 * (1 + A)) - Az * Ax / (2 * (1 + A) ** 2)
        l_z = Dz_ / (2 * (1 + Dd)) - 1 / z
        l_x = Dx_ / (2 * (1 + Dd))
        l_zz = Dzz / (2 * (1 + Dd)) - Dz_**2 / (2 * (1 + Dd) ** 2) + 1 / z**2
        l_xx = Dxx / (2 * (1 + Dd)) - Dx_**2 / (2 * (1 + Dd) ** 2)
        l_zx = Dzx / (2 * (1 + Dd)) - Dz_ * Dx_ / (2 * (1 + Dd) ** 2)
        iP = z**2 * f / (1 - A)
        iQ = z**2 / (1 + G)
        p_z = -Az / (1 - A) - 2 / z - fp / f
        p_x = -Ax / (1 - A)
        p_xx = -Axx / (1 - A) - Ax**2 / (1 - A) ** 2
        q_z = Gz / (1 + G) - 2 / z
        q_x = Gx / (1 + G)
        q_zz = Gzz / (1 + G) - Gz**2 / (1 + G) ** 2 + 2 / z**2
        Q_over_P = (1 + G) * f / (1 - A)
        P_over_Q = 1 / Q_over_P
        K = -0.5 * iP * (0.5 * (q_z - p_z) * q_z + q_zz) - 0.5 * iQ * (
            0.5 * (p_x - q_x) * p_x + p_xx
        )

        def hess(Sz, Sx, Szz, Sxx, Szx):
            hzz = Szz - (p_z / 2) * Sz + (P_over_Q * p_x / 2) * Sx
            hxx = Sxx + (Q_over_P * q_z / 2) * Sz - (q_x / 2) * Sx
            hzx = Szx - (p_x / 2) * Sz - (q_z / 2) * Sx
            return hzz, hxx, hzx

        Hn = hess(nu_z, nu_x, nu_zz, nu_xx, nu_zx)
        Hl = hess(l_z, l_x, l_zz, l_xx, l_zx)
        box_n = iP * Hn[0] + iQ * Hn[1]
        box_l = iP * Hl[0] + iQ * Hl[1]
        dn_dl = iP * nu_z * l_z + iQ * nu_x * l_x
        Et = box_n + iP * nu_z**2 + iQ * nu_x**2 + dn_dl - 3
        Ey = box_l + iP * l_z**2 + iQ * l_x**2 + dn_dl - 3
        Ezz = K + 3 - iP * (Hn[0] + nu_z**2 + Hl[0] + l_z**2)
        Exx = K + 3 - iQ * (Hn[1] + nu_x**2 + Hl[1] + l_x**2)
        Ezx = -np.sqrt(iP * iQ) * (Hn[2] + nu_z * nu_x + Hl[2] + l_z * l_x)
        a0, g0, d0 = U.reshape(self.shape)
        bdy = np.exp(self.eps * np.cos(self.k * self.x)) - 1
        w = 1e2
        bc = np.concatenate(
            [w * a0[0], w * (g0[0] - bdy), w * (d0[0] - bdy), w * a0[-1]]
        )
        return np.concatenate([E.ravel() for E in (Et, Ey, Ezz, Exx, Ezx)] + [bc])

    def solve(self, U=None, tol=1e-12, maxit=20):
        """Solve the nonlinear Weyl equations by Gauss–Newton, starting from U if supplied."""
        U = np.zeros(np.prod(self.shape)) if U is None else U.copy()
        h = 1e-7
        for it in range(maxit):
            r = self.residual(U)
            J = np.empty((r.size, U.size))
            for j in range(U.size):
                dU = np.zeros_like(U)
                dU[j] = h
                J[:, j] = (self.residual(U + dU) - r) / h
            step, *_ = np.linalg.lstsq(J, -r, rcond=None)
            U += step
            if np.max(abs(step)) < tol:
                break
        r = self.residual(U)
        return U, np.linalg.norm(r[: -4 * self.Mx]) / np.sqrt(r.size), it

    def observables(self, U):
        """Return the relative resistance and the first horizon harmonic."""
        _, g, d = U.reshape(self.shape)
        R = np.mean(np.sqrt((1 + g[-1]) / (1 + d[-1])))
        c = np.cos(self.k * self.x)
        d1 = 2 * np.mean(d[-1] * c) / self.eps
        return R, d1


def perturbative(Nz, Mx, kT, h=1e-6, eta=1e-3):
    """Find R2 in R = 1 + R2 eps**2 at a given k/T.

    The Jacobian is a finite difference with step h, while the quadratic source
    comes from centered differences with step eta.
    """
    P = Problem(Nz, Mx, kT, 0.0)
    n = int(np.prod(P.shape))
    U0 = np.zeros(n)
    r0 = P.residual(U0)
    J = np.empty((r0.size, n))
    for j in range(n):
        dU = np.zeros(n)
        dU[j] = h
        J[:, j] = (P.residual(U0 + dU) - P.residual(U0 - dU)) / (2 * h)
    c = np.cos(P.k * P.x)
    M = P.Mx
    w = 1e2

    def bc_source(vec):
        s = np.zeros(r0.size)
        s[-4 * M :] = np.concatenate([np.zeros(M), -w * vec, -w * vec, np.zeros(M)])
        return s

    rhs1 = -bc_source(c)
    u1, *_ = np.linalg.lstsq(J, rhs1, rcond=None)
    res1 = np.linalg.norm(J @ u1 - rhs1) / np.linalg.norm(rhs1)
    quad = (P.residual(eta * u1) + P.residual(-eta * u1) - 2 * r0) / (2 * eta**2)
    rhs2 = -(quad + bc_source(c**2 / 2))
    u2, *_ = np.linalg.lstsq(J, rhs2, rcond=None)
    res2 = np.linalg.norm(J @ u2 - rhs2) / np.linalg.norm(rhs2)
    _, g1, d1 = u1.reshape(P.shape)
    _, g2, d2 = u2.reshape(P.shape)
    G1, D1, G2, D2 = g1[-1], d1[-1], g2[-1], d2[-1]
    R2 = np.mean(0.5 * (G2 - D2) - G1**2 / 8 + 3 * D1**2 / 8 - G1 * D1 / 4)
    transfer = 2 * np.mean(D1 * c)
    # The boundary is isotropic, so this combination must vanish there
    B2 = np.mean(
        0.5 * (g2[0] - d2[0]) - g1[0] ** 2 / 8 + 3 * d1[0] ** 2 / 8 - g1[0] * d1[0] / 4
    )
    return {
        "R2": R2,
        "transfer": transfer,
        "res1": res1,
        "res2": res2,
        "boundary_check": B2,
        "g2_mean": np.mean(G2),
        "d2_mean": np.mean(D2),
        "g1": 2 * np.mean(G1 * c),
    }


def main():
    """Run the requested Weyl check."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--kT", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0])
    ap.add_argument("--Nz", type=int, nargs="+", default=[16, 22])
    ap.add_argument("--Mx", type=int, default=6)
    ap.add_argument("--perturbative", action="store_true")
    a = ap.parse_args()
    if a.perturbative:
        for kT in a.kT:
            for Nz in a.Nz:
                r = perturbative(Nz, a.Mx, kT)
                print(
                    f"k/T={kT} Nz={Nz} Mx={a.Mx}: lstsq resid {r['res1']:.1e}/{r['res2']:.1e}  transfer d1={r['transfer']:.6f} g1={r['g1']:.6f}"
                    f"  boundary check {r['boundary_check']:+.1e}  R2 = {r['R2']:+.6e}",
                    flush=True,
                )
        return
    bg = Problem(16, a.Mx, 1.0, 0.0)
    _, res0, _ = bg.solve()
    print(f"background check (eps=0): rms equation residual {res0:.2e}")
    for kT in a.kT:
        for Nz in a.Nz:
            out = []
            for eps in (0.02, 0.04):
                P = Problem(Nz, a.Mx, kT, eps)
                U, res, _ = P.solve()
                R, d1 = P.observables(U)
                out.append((eps, R, d1, res))
            (e1, R1, d11, r1), (e2, R2_, _, r2) = out
            c1, c2 = (R1 - 1) / e1**2, (R2_ - 1) / e2**2
            # A half-period shift reverses eps, so the first correction to R2 is quadratic
            R2 = (4 * c1 - c2) / 3
            print(
                f"k/T={kT} Nz={Nz} Mx={a.Mx}: resid {r1:.1e},{r2:.1e}  horizon transfer d1={d11:.5f}"
                f"  (R-1)/eps^2 = {c1:+.4e}, {c2:+.4e} -> R2 = {R2:+.4e}",
                flush=True,
            )


if __name__ == "__main__":
    main()
