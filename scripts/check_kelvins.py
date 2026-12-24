"""Check the generator inputs against the ESA Kelvins data (prereg/HYPOTHESES.md, section 8).

Source: Collision Avoidance Challenge dataset, https://zenodo.org/records/4463683 (CC-BY-4.0).
Inputs only: no policy is run on this data, and it is never used for the miscalibration k.
Units: metres and seconds, as in the dataset (the study itself uses km).

Usage: python scripts/check_kelvins.py <train_data.csv>
"""

from __future__ import annotations

import csv
import sys

import numpy as np
from feasibility import FLOOR, half_axes, region
from scipy.stats import norm, spearmanr

from dilution_audit.pc import pc_circle_many

MU = 3.986004418e14  # m^3/s^2
AXES = "rtn"
COLUMNS = [
    "event_id", "mission_id", "time_to_tca", "risk", "mahalanobis_distance", "t_j2k_sma",
    "t_span", "c_span",
    *[f"relative_{q}_{a}" for q in ("position", "velocity") for a in AXES],
    *[f"{o}_{c}" for o in "tc" for c in ("sigma_r", "sigma_t", "sigma_n", "ct_r", "cn_r", "cn_t")],
]  # fmt: skip
# Section 8 starting values: (low, high) of each log-uniform range.
PRIOR = {
    "secondary long axis (m)": (100.0, 5000.0),
    "short/long axis ratio": (0.05, 1.0),
    "primary sigma (m)": (10.0, 100.0),
}
# The ranges it set for the long axis and the ratio.
NEW = ((370.0, 75_000.0), (0.0017, 0.19))


def load(path: str) -> dict[str, np.ndarray]:
    with open(path, newline="") as f:
        rows = csv.reader(f)
        header = next(rows)
        index = [header.index(c) for c in COLUMNS]
        data = np.array([[float(row[i] or "nan") for i in index] for row in rows])
    data = data[np.isfinite(data).all(axis=1)]
    return dict(zip(COLUMNS, data.T, strict=True))


def covariance(d: dict[str, np.ndarray], obj: str) -> np.ndarray:
    s = np.stack([d[f"{obj}_sigma_{a}"] for a in AXES], -1)
    corr = np.ones((len(s), 3, 3))
    for (i, j), name in {(0, 1): "ct_r", (0, 2): "cn_r", (1, 2): "cn_t"}.items():
        corr[:, i, j] = corr[:, j, i] = d[f"{obj}_{name}"]
    return corr * s[:, :, None] * s[:, None, :]


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1)[:, None]


def geometry(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Project both covariances onto the encounter plane.

    Each covariance is in its own object's RTN frame. The target is taken to be on a circular orbit.
    """
    rel = np.stack([d[f"relative_position_{a}"] for a in AXES], -1)
    vel = np.stack([d[f"relative_velocity_{a}"] for a in AXES], -1)
    sma = d["t_j2k_sma"] * 1e3
    zero = np.zeros_like(sma)
    pos_c = np.stack([sma, zero, zero], -1) + rel
    vel_c = np.stack([zero, np.sqrt(MU / sma), zero], -1) + vel
    radial, normal = unit(pos_c), unit(np.cross(pos_c, vel_c))
    to_target = np.stack([radial, np.cross(normal, radial), normal], -1)
    cov_t = covariance(d, "t")
    cov_c = to_target @ covariance(d, "c") @ to_target.transpose(0, 2, 1)
    solved = np.linalg.solve(cov_t + cov_c, rel[..., None])[..., 0]
    along = unit(vel)
    x = unit(np.cross(along, np.eye(3)[np.abs(along).argmin(axis=1)]))
    plane = np.stack([x, np.cross(along, x)], 1)
    return {
        "maha3": np.sqrt(np.maximum((rel * solved).sum(1), 0)),
        "miss": np.einsum("nij,nj->ni", plane, rel),
        "along_track": plane[:, :, 1],
        "primary": plane @ cov_t @ plane.transpose(0, 2, 1),
        "secondary": plane @ cov_c @ plane.transpose(0, 2, 1),
    }


def pick(d: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows of the CDM nearest 72 h (64-80 h), and of the last CDM at <= 16 h where there is one."""
    hours = d["time_to_tca"] * 24
    first, last, has_last = [], [], []
    order = np.argsort(d["event_id"], kind="stable")
    for rows in np.split(order, np.flatnonzero(np.diff(d["event_id"][order])) + 1):
        near = rows[(hours[rows] >= 64) & (hours[rows] <= 80)]
        if not len(near):
            continue
        row = near[np.abs(hours[near] - 72).argmin()]
        if d["risk"][row] < -7:
            continue
        end = rows[hours[rows].argmin()]
        first.append(row)
        last.append(end)
        has_last.append(hours[end] <= 16)
    return np.array(first), np.array(last), np.array(has_last)


def ring(d: dict[str, np.ndarray], g: dict[str, np.ndarray]) -> None:
    """Passes between the floor and the region of section 8, against a uniform miss. One CDM per
    event, the one nearest 72 h (64-80 h), with any Pc."""
    hours = d["time_to_tca"] * 24
    rows = np.flatnonzero((hours >= 64) & (hours <= 80))
    rows = rows[np.lexsort((np.abs(hours[rows] - 72), d["event_id"][rows]))]
    rows = rows[np.unique(d["event_id"][rows], return_index=True)[1]]
    vals, axes = np.linalg.eigh((g["primary"] + g["secondary"])[rows])
    rows, vals, axes = (x[vals[:, 0] > 0] for x in (rows, vals, axes))
    hbr = (d["t_span"] + d["c_span"])[rows] / 2
    miss = np.einsum("nji,nj->ni", axes, g["miss"][rows])
    floor = half_axes(vals, hbr, 1, FLOOR)
    size = np.maximum(floor, 1e-9)  # events that cannot reach the floor count as outside it
    inside = ((miss / size) ** 2).sum(1) <= 1
    for reach in (4, 8):
        wide = region(vals, hbr, reach)
        seen = (((miss / np.maximum(wide, 1e-9)) ** 2).sum(1) <= 1) & ~inside & (floor[:, 0] > 0)
        expected = np.where(inside, wide.prod(1) / size.prod(1) - 1, 0)
        pick = np.random.default_rng(0).integers(0, len(rows), (2000, len(rows)))
        spread = seen[pick].sum(1) / expected[pick].sum(1)
        print(
            f"ring at reach {reach}: {seen.sum()} passes, {expected.sum():.0f} if uniform, ", end=""
        )
        print(
            f"ratio {seen.sum() / expected.sum():.2f}",
            np.round(np.percentile(spread, [2.5, 97.5]), 2),
        )


def main(path: str) -> None:
    d = load(path)
    g = geometry(d)
    match = np.abs(g["maha3"] / d["mahalanobis_distance"] - 1)
    print(f"CDMs {len(match)}, events {len(np.unique(d['event_id']))}")
    print(f"projection: {np.mean(match < 0.05):.1%} of CDMs within 5% (need 90%)")

    first, last, has_last = pick(d)
    print(f"sample: {len(first)} events, {has_last.sum()} with a CDM at <= 16 h, ", end="")
    print(f"{len(np.unique(d['mission_id'][first]))} missions")
    hbr = (d["t_span"] + d["c_span"])[first] / 2
    cov = (g["primary"] + g["secondary"])[first]
    pc = pc_circle_many(g["miss"][first], cov, hbr)
    gap = np.log10(np.maximum(pc, 1e-300)) - d["risk"][first]
    print(f"our Pc / reported Pc: median {10 ** np.median(gap):.2f}, ", end="")
    print(f"within a factor of 2 for {np.mean(np.abs(gap) < np.log10(2)):.1%}")

    eig = np.sqrt(np.linalg.eigvalsh(g["secondary"][first]))
    primary = np.linalg.det(g["primary"][first]) ** 0.25
    values = dict(zip(PRIOR, (eig[:, 1], eig[:, 0] / eig[:, 1], primary), strict=True))
    for name, x in values.items():
        low, high = PRIOR[name]
        p5, p50, p95 = np.percentile(x, [5, 50, 95])
        ok = 0.5 <= p50 / np.sqrt(low * high) <= 2
        print(f"{name}: 5/50/95% = {p5:.4g} / {p50:.4g} / {p95:.4g}; ", end="")
        print(f"prior median {np.sqrt(low * high):.4g} -> {'PASS' if ok else 'FAIL'}")

    def shrink(which: str) -> np.ndarray:
        a, b = first[has_last], last[has_last]
        c = g["primary"] + g["secondary"] if which == "combined" else g[which]
        drop = 0.25 * np.log10(np.linalg.det(c[a]) / np.linalg.det(c[b]))
        return drop * 64 / ((d["time_to_tca"][a] - d["time_to_tca"][b]) * 24)

    for which in ("combined", "secondary", "primary"):
        q = np.percentile(shrink(which), [5, 25, 50, 75, 95])
        print(f"{which} shrink over 64 h, decades of sigma, 5/25/50/75/95%:", np.round(q, 3))

    drop = shrink("combined")
    rng = np.random.default_rng(0)
    medians = [np.median(rng.choice(drop, len(drop))) for _ in range(2000)]
    print("bootstrap 95% interval of the median combined shrink:", end=" ")
    print(np.round(np.percentile(medians, [2.5, 97.5]), 2))
    mission = d["mission_id"][first[has_last]]
    large = [m for m in np.unique(mission) if (mission == m).sum() >= 30]
    print("median shrink by mission (30 events or more):", end=" ")
    print(sorted(round(float(np.median(drop[mission == m])), 2) for m in large))

    long, ratio, _ = values.values()
    bands = [np.mean(long < 1e3), np.mean((long >= 1e3) & (long < 1e4)), np.mean(long >= 1e4)]
    print("long axis < 1 km, 1-10 km, > 10 km:", " ".join(f"{b:.0%}" for b in bands))
    print(f"rank correlation of long axis and ratio: {spearmanr(long, ratio)[0]:.2f}")
    # Generator: log-uniform margins (5th to 95th percentile), joined by a normal copula.
    print("short axis, 5/50/95%:", np.round(np.percentile(eig[:, 0], [5, 50, 95]), 1), end="")
    for r in (0.0, -0.66):
        z = rng.multivariate_normal([0, 0], [[1, r], [r, 1]], 400_000)
        short = np.prod([a * (b / a) ** norm.cdf(z[:, i]) for i, (a, b) in enumerate(NEW)], 0)
        print(f"; copula {r}", np.round(np.percentile(short, [5, 50, 95]), 1), end="")
    print()
    print(f"hard-body radius: median {np.median(hbr):.2f} m")

    long_axis = np.linalg.eigh(g["secondary"][first])[1][:, :, 1]
    cosine = np.abs((long_axis * unit(g["along_track"][first])).sum(1))
    angle = np.degrees(np.arccos(np.minimum(cosine, 1)))
    print("angle between the target's along-track and the secondary's long axis, degrees,", end=" ")
    print("50/90/95/99%:", np.round(np.percentile(angle, [50, 90, 95, 99]), 2))

    d2 = np.einsum(
        "ni,ni->n", g["miss"][first], np.linalg.solve(cov, g["miss"][first][..., None])[..., 0]
    )
    share = d2 / (d2 + 2 * np.log(10) * (d["risk"][first] + 7))
    print(f"miss share: median {np.median(share):.3f} (0.5 if uniform; pass 0.35-0.65)")
    ring(d, g)


if __name__ == "__main__":
    main(sys.argv[1])
