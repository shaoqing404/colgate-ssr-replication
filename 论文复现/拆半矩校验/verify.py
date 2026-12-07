# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.5"]
# ///
"""Compare exact finite-population moments with independent random split draws."""

import csv
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
SIZES = REPRO / "图表重算/真人拆半敏感性.json"
PMFS = REPRO / "分布重算/五档分布.csv"
allocation = runpy.run_path(str(REPRO / "图表重算/同分布不同达成率.py"))[
    "interval_allocation"
]
RATINGS = np.arange(1, 6)
SEED = 20261201
DRAWS = 20000


def cross_cov(a, b):
    """Sample covariance across concepts per iteration (denominator g-1)."""
    return (
        (a - a.mean(axis=-1, keepdims=True)) * (b - b.mean(axis=-1, keepdims=True))
    ).sum(axis=-1) / (a.shape[-1] - 1)


def check(expected, simulated):
    """Independent iterations yield the Monte Carlo SE of the average."""
    mean = float(simulated.mean())
    se = float(simulated.std(ddof=1) / np.sqrt(DRAWS))
    if abs(mean - expected) > 6 * se + 1e-12:
        raise AssertionError((expected, mean, se))
    return {"formula": float(expected), "observed": mean, "MC_SE": se}


sizes = next(
    s["sample_sizes_by_survey"]
    for s in json.loads(SIZES.read_text())["scenarios"]
    if s["n_400_survey"] == ["381177"]
)
with PMFS.open() as f:
    rows = [
        r
        for r in csv.DictReader(f)
        if (r["model"], r["method"], r["stimulus"], float(r["temperature"]))
        == ("GPT-4o", "SSR", "image", 0.5)
    ]
assert len(rows) == len(sizes) == 57 and sum(sizes.values()) == 9300
assert all(n % 2 == 0 for n in sizes.values())
a = np.empty((DRAWS, len(rows)))
b = np.empty_like(a)
polar = np.empty_like(a)
mu_x, mu_y, var_x, var_y = [], [], [], []
for col, row in enumerate(rows):
    sid = row["survey"]
    n = sizes[sid]
    h = n // 2
    p = np.array([float(row[f"human_p{i}"]) for i in RATINGS])
    q = np.array([float(row[f"synthetic_p{i}"]) for i in RATINGS])
    q = q / q.sum()
    counts = np.rint(n * p).astype(int)
    assert counts.sum() == n and np.max(abs(counts / n - p)) < 1e-5
    y_scores = allocation(q, n) @ RATINGS
    unique_y, counts_y = np.unique(y_scores, return_counts=True)
    x_scores = np.repeat(RATINGS, counts)
    mux = x_scores.mean()
    muy = y_scores.mean()
    assert abs(muy - q @ RATINGS) < 1e-12
    mu_x.append(mux)
    mu_y.append(muy)
    var_x.append((1 / h - 1 / n) * x_scores.var(ddof=1))
    var_y.append((1 / h - 1 / n) * y_scores.var(ddof=1))
    rx = np.random.default_rng([SEED, int(sid), 0])
    ry = np.random.default_rng([SEED, int(sid), 1])
    first = rx.multivariate_hypergeometric(counts, h, size=DRAWS)
    second = ry.multivariate_hypergeometric(counts_y, h, size=DRAWS)
    a[:, col] = first @ RATINGS / h
    b[:, col] = (counts - first) @ RATINGS / h
    polar[:, col] = second @ unique_y / h

mu_x = np.array(mu_x)
mu_y = np.array(mu_y)
flat = np.broadcast_to(mu_y, a.shape)
vx = np.mean(var_x)
vy = np.mean(var_y)
between_x = cross_cov(mu_x, mu_x)
between_y = cross_cov(mu_y, mu_y)
between_xy = cross_cov(mu_x, mu_y)
xx = cross_cov(a, b)
va = cross_cov(a, a)
vb = cross_cov(b, b)
rxx = xx / np.sqrt(va * vb)
exact_xx = between_x - vx
exact_var_a = between_x + vx
result = {
    "seed": SEED,
    "iterations": DRAWS,
    "concepts": len(rows),
    "conditional_n": sum(sizes.values()),
    "input_size_scenario": "Only survey 381177 has n=400; these are compatible sizes, not verified original sizes.",
    "source_hashes": {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (PMFS, SIZES)
    },
    "within_survey_average": {
        "Var(human_A_mean)": check(vx, ((a - mu_x) ** 2).mean(axis=1)),
        "Cov(human_A_mean,human_B_mean)": check(
            -vx, ((a - mu_x) * (b - mu_x)).mean(axis=1)
        ),
        "Var(homogeneous_synthetic_mean)": check(
            0.0, ((flat - mu_y) ** 2).mean(axis=1)
        ),
        "Var(polarized_synthetic_mean)": check(vy, ((polar - mu_y) ** 2).mean(axis=1)),
    },
    "across_survey_moments": {
        "E[Cov(A,B)]": check(exact_xx, xx),
        "E[Var(A)]": check(exact_var_a, va),
        "E[Var(B)]": check(exact_var_a, vb),
    },
    "ratio_of_moments_xx": float(exact_xx / exact_var_a),
    "MC_mean_Pearson_xx": float(rxx.mean()),
    "simulated_rho_by_construction": {},
}
for name, y, within_y in [("homogeneous", flat, 0.0), ("polarized", polar, vy)]:
    xy = cross_cov(a, y)
    vyy = cross_cov(y, y)
    rxy = xy / np.sqrt(va * vyy)
    exact_var_y = between_y + within_y
    result["across_survey_moments"][f"E[Cov(A,{name})]"] = check(between_xy, xy)
    result["across_survey_moments"][f"E[Var({name})]"] = check(exact_var_y, vyy)
    result["simulated_rho_by_construction"][name] = {
        "ratio_of_moments_xy": float(between_xy / np.sqrt(exact_var_a * exact_var_y)),
        "MC_mean_Pearson_xy": float(rxy.mean()),
        "MC_rho": float(rxy.mean() / rxx.mean()),
        "MC_rho_SE": float(
            (rxy - (rxy.mean() / rxx.mean()) * rxx).std(ddof=1)
            / (rxx.mean() * np.sqrt(DRAWS))
        ),
    }
(HERE / "results.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2) + "\n"
)
print(json.dumps(result, ensure_ascii=False, indent=2))
