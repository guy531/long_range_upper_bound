"""Numbers for lr_upper_bound.tex: Schulman's lower bound, the upper bound of Corollary 2 (single sites) and the
upper bound of Theorem 3 (blocks), on a grid of sigma. Writes bounds_corollary.txt and bounds_blocks.txt, which
fig_bounds.py plots.

Every series is summed up to r = R and the rest is bounded from above with
    pi(r) <= pi(R) (R/r)^(1+a)   for r >= R,
so each number printed here is a true upper bound on C_c, up to rounding."""
import sys
import numpy as np
from multiprocessing import Pool
from scipy.special import gammaln, zeta
from scipy.optimize import minimize_scalar, brentq

R = 200_000
rr = np.arange(1, R + 1, dtype=float)
R1 = 200            # block distances r <= R1 use the exact sum D_r, larger ones the Jensen bound
L_LIST = [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192, 256, 320, 400, 500, 600,
          800, 1000, 1500, 2000, 3000, 5000]


def pi_sib(a):
    """Sibuya step law, pi(r) = a Gamma(r-a) / (Gamma(1-a) r!)"""
    return np.exp(np.log(a) + gammaln(rr - a) - gammaln(1 - a) - gammaln(rr + 1))


def W(a):
    return np.exp(gammaln(1 - 2*a) - 2*gammaln(1 - a))


def S2(a):
    return np.exp(gammaln(1 + 2*a) - 2*gammaln(1 + a)) - 1


def tail(pi, a, sig):
    """upper bound on sum_{r>R} pi(r)^2 r^(1+sig)"""
    return pi[-1]**2 * R**(2 + sig) / (2*a - sig)


# ---------------------------------------------------------------- Corollary 2 (single sites)
def CU_alpha(a, sig):
    pi = pi_sib(a)
    return (np.sum(pi**2 * rr**(1 + sig)) + tail(pi, a, sig)) / (1/W(a) + S2(a))


def closed_alpha(a, sig):
    return a**2 * zeta(1 + 2*a - sig) / (1/W(a) + S2(a))


def corollary(sig):
    lo, hi = sig/2 + 1e-6, 0.5 - 1e-6
    res = minimize_scalar(CU_alpha, bounds=(lo, hi), args=(sig,), method='bounded', options={'xatol': 1e-7})
    cf = minimize_scalar(closed_alpha, bounds=(lo, hi), args=(sig,), method='bounded', options={'xatol': 1e-7})
    return sig, res.fun, res.x, cf.fun, cf.x


# ---------------------------------------------------------------- Theorem 3 (blocks)
def D_r(sig, L):
    """D_r = sum over x in B_0, y in B_r of (y-x)^-(1+sig), or a lower bound on it"""
    s = 1 + sig
    D = L**(1 - sig) * rr**(-s)
    k = np.arange(-(L - 1), L, dtype=float)
    mult = L - np.abs(k)
    for i in range(R1):
        D[i] = np.sum(mult * (rr[i]*L + k)**(-s))
    return D


def log_g(C, sig, L):
    """log of a lower bound on g_L: every site of the block has an open bond to an earlier site of the block"""
    t = np.arange(1, L, dtype=float)
    return float(np.sum(np.log1p(-np.exp(np.cumsum(np.log1p(-C * t**(-1 - sig)))))))


def block_C(a, sig, L, D):
    """smallest C at which the bound of Theorem 3 is positive (1 if there is none)"""
    pi = pi_sib(a)
    pi2 = pi**2
    Wa = W(a)
    t = tail(pi, a, sig) / L**(1 - sig)

    def f(C):
        return Wa * (-np.expm1(log_g(C, sig, L)) + np.sum(pi2 / np.expm1(C * D)) + t / C) - 1
    if f(1 - 1e-12) >= 0:
        return 1.0
    return brentq(f, 1e-4, 1 - 1e-12, xtol=1e-13)


def blocks(sig):
    best = (1.0, 0, 0.0)
    worse = 0
    for L in L_LIST:
        D = D_r(sig, L)
        grid = np.linspace(sig/2 + 0.004, 0.496, 14)
        vals = [block_C(a, sig, L, D) for a in grid]
        j = int(np.argmin(vals))
        c, a = vals[j], grid[j]
        if c < 1:
            lo, hi = grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)]
            res = minimize_scalar(block_C, bounds=(lo, hi), args=(sig, L, D), method='bounded',
                                  options={'xatol': 1e-5})
            if res.fun < c:
                c, a = res.fun, res.x
        if c < best[0]:
            best = (c, L, a)
            worse = 0
        else:
            worse += 1
            if worse >= 4 and best[0] < 1:
                break
    return sig, best[0], best[1], best[2]


if __name__ == "__main__":
    np.seterr(all='ignore')
    sig_cor = np.round(np.concatenate([[0.002, 0.005], np.arange(0.01, 0.6701, 0.01)]), 4)
    sig_blk = np.round(np.unique(np.concatenate([np.arange(0.50, 0.8401, 0.02), [0.65, 0.75]])), 4)
    with Pool(6) as pool:
        cor = pool.map(corollary, sig_cor)
        np.savetxt("bounds_corollary.txt", np.array(cor), fmt="%.8f",
                   header="sigma  C_U(Corollary 2)  alpha  closed_form  alpha_closed")
        print("corollary done", flush=True)
        blk = []
        for row in pool.imap(blocks, sig_blk):
            blk.append(row)
            print("sigma=%.2f  C=%.8f  L=%d  alpha=%.4f" % row, flush=True)
            np.savetxt("bounds_blocks.txt", np.array(blk), fmt="%.10f", header="sigma  C_U(Theorem 3)  L  alpha")
