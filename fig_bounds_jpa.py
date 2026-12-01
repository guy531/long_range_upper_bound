"""Fig. 1 of the J. Phys. A manuscript: bounds on the threshold of one-dimensional long-range percolation and of
its oriented version, with the Monte Carlo thresholds of Gori et al. (2017).
Reads bounds_corollary.txt and bounds_blocks.txt (written by bounds_data.py) from the folder given as the first
argument (default: the parent folder).
Shaded: an infinite cluster exists. Stripes: there is no infinite cluster. The threshold lies in between."""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import zeta
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

DATA = sys.argv[1] if len(sys.argv) > 1 else ".."

# Table I of Gori, Michelangeli, Defenu, Trombettoni, Phys. Rev. E 96, 012108 (2017)
GORI = {0.05: 0.0243486, 0.1: 0.047685, 0.15: 0.070482, 0.2: 0.093211, 0.25: 0.11638, 0.3: 0.140546,
        1/3: 0.15736, 0.35: 0.16610, 0.4: 0.193471, 0.45: 0.22293, 0.5: 0.25482, 0.55: 0.289410,
        0.6: 0.327098, 0.65: 0.368333, 0.7: 0.413752, 0.75: 0.464202, 0.8: 0.521001, 0.85: 0.586264,
        0.9: 0.66408, 0.95: 0.76501, 0.975: 0.83536}

BLUE, ORANGE, INK = "#2a78d6", "#eb6834", "#0b0b0b"
GRAY, STRIPE = "#ecebe7", "#c9c7c0"

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "font.size": 10.5, "axes.labelsize": 14,
                     "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.linewidth": 0.6,
                     "legend.frameon": False, "xtick.direction": "in", "ytick.direction": "in",
                     "savefig.bbox": "tight", "pdf.fonttype": 42, "hatch.linewidth": 0.6})

cor = np.loadtxt(os.path.join(DATA, "bounds_corollary.txt"))
blk = np.loadtxt(os.path.join(DATA, "bounds_blocks.txt"))
blk = blk[blk[:, 1] < 1]                              # sigma for which a bound below 1 was found
f_cor = PchipInterpolator(cor[:, 0], cor[:, 1])
f_blk = PchipInterpolator(blk[:, 0], blk[:, 1])
s_x = brentq(lambda s: f_cor(s) - f_blk(s), 0.60, 0.66)      # blocks win for sigma > s_x
s_one = brentq(lambda s: f_cor(s) - 1, 0.66, 0.67)           # the single-site bound reaches 1
print("blocks take over at sigma = %.3f; C^U = 1 at sigma = %.3f" % (s_x, s_one))

s_lo = np.linspace(0.0, 1.0, 401)
zt = zeta(1 + np.maximum(s_lo, 1e-9))
schulman = np.where(s_lo > 0, 1/(2*zt), 0.0)
oriented_lo = np.where(s_lo > 0, 1/zt, 0.0)
s1 = np.concatenate([[0.0], np.linspace(cor[0, 0], s_x, 300)])
u1 = np.concatenate([[0.0], f_cor(s1[1:])])
s1b = np.linspace(s_x, s_one, 40)                     # single-site bound beyond the crossing: oriented model only
u1b = f_cor(s1b)
s2 = np.linspace(s_x, blk[-1, 0], 200)
u2 = f_blk(s2)
s2 = np.concatenate([s2, [1.0]])                      # beyond the computed range the bound is within 1e-4 of 1
u2 = np.concatenate([u2, [1.0]])

fig, ax = plt.subplots(figsize=(5.9, 4.2))
s_up = np.concatenate([s1, s2[1:]])
u_up = np.concatenate([u1, u2[1:]])
ax.fill_between(s_up, u_up, np.maximum(u_up, 1.0), color=GRAY, lw=0, zorder=0)
ax.fill_between(s_lo, 0, schulman, hatch="////", facecolor="none", edgecolor=STRIPE, linewidth=0.0, zorder=0)
ax.plot(s1, u1, color=ORANGE, lw=1.8, label=r"Upper bound $C^U$, Corollary 4")
ax.plot(s1b, u1b, color=ORANGE, lw=1.0)
ax.plot(s2, u2, color=ORANGE, lw=1.8, ls=(0, (4, 1.6)), label="Upper bound, Theorem 5 (blocks)",
        clip_on=False, zorder=2.7)               # it runs along the top of the frame: not cut at the frame
ax.plot(s_lo, oriented_lo, color=BLUE, lw=1.3, ls=(0, (1, 1.4)),
        label=r"Oriented lower bound $1/\zeta(1+\sigma)$")
gs = np.array(sorted(GORI))
ax.plot(gs, [GORI[s] for s in gs], ls="none", marker="o", ms=4.4, mfc="white", mec=INK, mew=1.0,
        label="Monte Carlo, Gori et al.", zorder=3)
ax.plot(s_lo, schulman, color=BLUE, lw=1.8, label=r"Lower bound $1/2\zeta(1+\sigma)$, Schulman")

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_axisbelow(False)
ax.set_xlabel(r"$\sigma$")
ax.set_ylabel(r"$C$")
ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=8.7, handlelength=2.6, borderaxespad=0.6,
          labelspacing=0.35)
lab = dict(ha="center", va="center", fontsize=9.6, color=INK)
ax.text(0.22, 0.60, "infinite cluster", **lab)
ax.text(0.76, 0.10, "no infinite cluster", bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="none"), **lab)
fig.savefig("fig_bounds_jpa.pdf")
fig.savefig("fig_bounds_jpa.png", dpi=200)
