"""Attempt to reproduce the rule-based rows of Table 4 of Kuhl et al. (arXiv:2501.02667).

Inputs are published, fitted to their Table 3, or (the burn step and how costs are averaged)
guessed from Table 4. Units: km, s, km/s; costs are printed in
m/s, as in the paper. See validation/kuhl_replication.md. Takes about 20 seconds.
"""

from itertools import pairwise

import numpy as np
from scipy.optimize import minimize

from dilution_audit.pc import pc_circle_many
from dilution_audit.policy import burn_size

MU = 398600.4418
THRESHOLD = 1e-5
HOURS = np.arange(8.0, 73.0, 8.0)
# Radial, along-track and cross-track variances (km^2) of the example in the Conjunction Summary
# Message Guide, which the paper cites for the magnitude of its covariances.
CHIEF = np.array([41.42, 2533.0, 70.98]) * 1e-6
DEPUTY = np.array([1337.0, 2.492e6, 71.05]) * 1e-6
STEP = 1e-5  # 0.01 m/s: a guess from Table 4, see the report

TABLE_3 = np.array([2.2e-5, 0.009, 0.262, 0.157, 0.056, 0.516])
# Table 4, cutoffs from 8 h to 72 h
SUCCESS = np.array([0.939, 0.978, 0.989, 0.993, 0.996, 0.998, 0.999, 0.999, 1.0])
SAFE = np.array([0.01842, 0.01691, 0.01471, 0.01332, 0.01252, 0.01213, 0.01166, 0.01134, 0.01109])
UNSAFE = np.array([0.03656, 0.02383, 0.01844, 0.01626, 0.01539, 0.01428, 0.01333, 0.01244, 0.01173])


class Encounters:
    """Algorithms 6 and 7: true miss, covariances at TCA, and the encounter plane."""

    def __init__(self, x, n, seed):
        """``x``: log10 of the radial and horizontal spread of the misses (km) and of a factor on
        the covariances, and the relative spread of the variances."""
        self.rng = rng = np.random.default_rng(seed)
        self.n, self.hbr = n, (rng.uniform(5, 10, n) + rng.uniform(5, 10, n)) * 1e-3
        self.axis = 6378.137 + rng.uniform(400, 600, n)
        spread = np.clip(x[3], 0.0, 0.6)
        factor = [np.maximum(1 + spread * rng.standard_normal((n, 3)), 0.05) for _ in range(2)]
        self.chief, self.deputy = 10 ** x[2] * CHIEF * factor[0], 10 ** x[2] * DEPUTY * factor[1]
        miss = np.array([10 ** x[0], 10 ** x[1], 10 ** x[1]]) * rng.standard_normal((n, 3))
        # The deputy flies horizontally, at right angles to the miss, as fast as the chief.
        flat = np.hypot(miss[:, 1], miss[:, 2]) * np.where(rng.random(n) < 0.5, 1.0, -1.0)
        zero, one = np.zeros(n), np.ones(n)
        along = np.c_[zero, -miss[:, 2] / flat, miss[:, 1] / flat]
        relative = along - np.array([0.0, 1.0, 0.0])
        relative /= np.linalg.norm(relative, axis=1)[:, None]
        up = np.c_[one, zero, zero]
        self.plane = np.stack([up, np.cross(relative, up)], axis=1)
        self.frame = np.stack([up, along, np.c_[zero, -along[:, 2], along[:, 1]]], axis=2)
        self.miss = self.project(miss)

    def project(self, v):
        return np.einsum("nai,ni->na", self.plane, v)

    def cov(self):
        both = np.einsum("nij,nj,nkj->nik", self.frame, self.deputy, self.frame)
        both[:, [0, 1, 2], [0, 1, 2]] += self.chief
        flat = np.einsum("nai,nij,nbj->nab", self.plane, both, self.plane)
        return 0.5 * (flat + flat.transpose(0, 2, 1))

    def earlier(self):
        """One update further back in time: the covariances grow."""
        self.chief = self.chief * 1.05
        seen = self.rng.random(self.n) < 0.5
        growth = np.where(seen, self.rng.uniform(0.05, 0.3, self.n), 0.0)
        self.deputy = self.deputy * (1 + growth)[:, None]


def table_3(pc):
    edges = [1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 0.0]
    return np.array([((pc < a) & (pc >= b)).mean() for a, b in pairwise(edges)])


def misfit(x, n=12_000):
    """Largest error of a share in Table 3. Uses the small-target Pc, which is fast."""
    e = Encounters(x, n, 1)
    g = e.cov() + (e.hbr**2 / 4)[:, None, None] * np.eye(2)
    d2 = np.einsum("ni,nij,nj->n", e.miss, np.linalg.inv(g), e.miss)
    pc = np.minimum(e.hbr**2 / (2 * np.sqrt(np.linalg.det(g))) * np.exp(-d2 / 2), 1 - 1e-12)
    return np.abs(table_3(pc) - TABLE_3).max() + 10 * max(0.0, abs(x[2]) - 1)


def cost(e, miss, cov, hours, risky):
    """Smallest along-track velocity change (km/s) that brings Pc down to the threshold."""
    t, rate = hours * 3600.0, np.sqrt(MU / e.axis**3)
    shift = np.c_[
        2 / rate * (1 - np.cos(rate * t)), 4 / rate * np.sin(rate * t) - 3 * t, np.zeros(e.n)
    ]
    way = e.project(shift)[risky]
    length = np.linalg.norm(way, axis=1)
    c, s = way.T / length
    turn = np.stack([np.stack([c, s], 1), np.stack([-s, c], 1)], 1)  # the shift becomes the x axis
    turned = np.einsum("nij,njk,nlk->nil", turn, cov[risky], turn)
    turned = 0.5 * (turned + turned.transpose(0, 2, 1))
    move = burn_size(np.einsum("nij,nj->ni", turn, miss[risky]), turned, e.hbr[risky], THRESHOLD)
    out = np.zeros(e.n)
    out[risky] = np.abs(move) / length
    return out


def main():
    rng = np.random.default_rng(1)
    low, high = [-3.0, -1.5, -1.0, 0.0], [0.0, 1.0, 0.5, 0.6]
    starts = sorted(rng.uniform(low, high, (1_500, 4)), key=lambda x: misfit(x, 3_000))[:6]
    options = {"maxfev": 160, "xatol": 1e-3, "fatol": 1e-4}
    fits = [minimize(misfit, x, method="Nelder-Mead", options=options) for x in starts]
    x = min(fits, key=lambda fit: fit.fun).x

    e = Encounters(x, 100_000, 2)
    final = pc_circle_many(e.miss, e.cov(), e.hbr)
    pc, price = [], []
    for hours in HOURS:
        e.earlier()
        cov = e.cov()
        miss = e.miss + np.einsum(
            "nij,nj->ni", np.linalg.cholesky(cov), e.rng.standard_normal((e.n, 2))
        )
        pc.append(pc_circle_many(miss, cov, e.hbr))
        price.append(cost(e, miss, cov, hours, pc[-1] > THRESHOLD))
    alarm = np.array(pc) > THRESHOLD
    unsafe, seen = final >= THRESHOLD, alarm.any(axis=0)

    rows = []
    for i in range(len(HOURS)):  # the first alarm at or after the cutoff
        paid, burned = np.zeros(e.n), np.zeros(e.n, dtype=bool)
        for j in range(i + 1):
            paid, burned = np.where(alarm[j], price[j], paid), burned | alarm[j]
        paid = np.ceil(paid / STEP) * STEP * 1e3
        rows.append(
            [burned[seen & unsafe].mean()]
            + [paid[seen & group & burned].mean() for group in (~unsafe, unsafe)]
        )
    ours = np.array(rows)

    print(
        f"fitted: spread of the misses {1e3 * 10 ** x[0]:.0f} m radial and "
        f"{1e3 * 10 ** x[1]:.0f} m horizontal, covariances x {10 ** x[2]:.2f}, "
        f"spread of the variances {np.clip(x[3], 0, 0.6):.2f}"
    )
    print("Table 3, paper:", TABLE_3)
    print("Table 3, ours: ", table_3(final).round(4))
    print("\n| Cutoff (h) | Success, paper | ours | Safe cost, paper | ours |"
          " Unsafe cost, paper | ours |\n|---|---|---|---|---|---|---|")  # fmt: skip
    for hours, a, b, c, o in zip(HOURS, SUCCESS, SAFE, UNSAFE, ours, strict=True):
        print(
            f"| {hours:.0f} | {a:.3f} | {o[0]:.3f} | {b:.5f} | {o[1]:.5f} | {c:.5f} | {o[2]:.5f} |"
        )
    ratio = [o / o[-1] / (p / p[-1]) - 1 for o, p in ((ours[:, 1], SAFE), (ours[:, 2], UNSAFE))]
    gap = np.abs(ours[:, 0] - SUCCESS)
    print(
        f"\nlargest errors: share of Table 3 {np.abs(table_3(final) - TABLE_3).max():.3f}, "
        f"success {gap[1:].max():.3f} from 16 h on and {gap[0]:.3f} at 8 h, "
        f"cost relative to 72 h {np.abs(ratio[0]).max():.0%} safe "
        f"and {np.abs(ratio[1]).max():.0%} unsafe"
    )


if __name__ == "__main__":
    main()
