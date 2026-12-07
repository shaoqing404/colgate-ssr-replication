# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.5"]
# ///
"""用公开五档真人边际分布和论文的样本量约束，估计随机拆半相关的分母 E[Rxx]。"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TOTAL = 9300
PMF_TOL = 1e-7
RATINGS = np.arange(1, 6)


def size_candidates(proportions):
    sizes = []
    for size in range(150, 401):
        counts = np.rint(proportions * size).astype(int)
        if (
            counts.sum() == size
            and np.max(np.abs(counts / size - proportions)) <= PMF_TOL
        ):
            sizes.append(size)
    if not sizes:
        raise ValueError("有调查的图示比例不能化为 150–400 人内的整数计数")
    return sizes


def valid_configurations(choices):
    # 每个调查先取最小可行人数，再枚举补足论文总人数的方式。
    deficit = TOTAL - sum(x[0] for x in choices)
    partial = {0: [()]}
    for sizes in choices:
        updated = {}
        for used, histories in partial.items():
            for n in sizes:
                extra = used + n - sizes[0]
                if extra <= deficit:
                    updated.setdefault(extra, []).extend(
                        history + (n,) for history in histories
                    )
        partial = updated
    if deficit not in partial:
        raise ValueError("没有与 9300 总人数相容的整数配置")
    return partial[deficit]


def split_means(pmf, n, iterations, seed):
    # 每调查等概率无放回抽一半。多元超几何直接抽出五档人数，另一半由总数相减。
    if n % 2:
        raise ValueError("此版本的公开样本量解应全为偶数，出现奇数需重新定义拆半")
    total = np.rint(pmf * n).astype(int)
    draw = np.random.default_rng(seed).multivariate_hypergeometric(
        total, n // 2, size=iterations
    )
    left = draw @ RATINGS / (n // 2)
    return left, (total @ RATINGS) / (n // 2) - left


def monte_carlo(pairs):
    a = np.column_stack([x for x, _ in pairs])
    b = np.column_stack([y for _, y in pairs])
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    norms = np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1))
    if not np.all(norms):
        raise ValueError("本次模拟出现无方差的拆半轮次")
    return np.sum(a * b, axis=1) / norms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "直接评分五档分布.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "真人拆半敏感性.json")
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument(
        "--iterations", type=int, default=100_000, help="每种配置的轮数，至少 2000"
    )
    args = parser.parse_args()
    if args.iterations < 2000:
        parser.error("--iterations 至少为 2000")
    with args.input.open(encoding="utf-8", newline="") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["model"] == "GPT-4o" and r["condition"] == "DLR-image"
        ]
    if len(rows) != 57 or len({r["survey_id"] for r in rows}) != 57:
        raise ValueError("需要 57 项带独立 survey_id 的真人分布")
    pmfs = [np.array([float(r[f"human_{i}"]) for i in RATINGS]) for r in rows]
    choices = [size_candidates(p) for p in pmfs]
    configurations = valid_configurations(choices)
    memo = {}
    scenarios = []
    for sizes in configurations:
        pairs = []
        for idx, (row, pmf, n) in enumerate(zip(rows, pmfs, sizes)):
            key = (idx, n)
            if key not in memo:
                # 分场景复用不变调查的随机数，便于比较配置的影响。
                memo[key] = split_means(
                    pmf, n, args.iterations, [args.seed, int(row["survey_id"]), n]
                )
            pairs.append(memo[key])
        dist = monte_carlo(pairs)
        scenario = {
            "sample_sizes_by_survey": {r["survey_id"]: n for r, n in zip(rows, sizes)},
            "n_400_survey": [r["survey_id"] for r, n in zip(rows, sizes) if n == 400],
            "mean_rxx_first_2000": float(dist[:2000].mean()),
            "mean_rxx_all_draws": float(dist.mean()),
            "monte_carlo_standard_error": float(
                dist.std(ddof=1) / np.sqrt(args.iterations)
            ),
        }
        scenarios.append(scenario)
        print(
            scenario["n_400_survey"],
            f"E[Rxx]={dist.mean():.7f}",
            f"MC SE={scenario['monte_carlo_standard_error']:.7f}",
        )
    out = {
        "human_n_total": TOTAL,
        "n_surveys": len(rows),
        "rounding_tolerance": PMF_TOL,
        "min_n_sum_before_total_constraint": sum(x[0] for x in choices),
        "n_feasible_configurations": len(configurations),
        "iterations_per_configuration": args.iterations,
        "seed": args.seed,
        "numpy_version": np.__version__,
        "scenarios": scenarios,
    }
    args.output.write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
