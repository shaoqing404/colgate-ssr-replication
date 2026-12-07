# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.5"]
# ///
"""给同一批 57 个概念构造两种逐人软评分配置，实测公开边际分布对 ρ 的可识别性。"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RATINGS = np.arange(1, 6)


def interval_allocation(pmf, n):
    # 在 [0,N] 上每位“人”占一个单位区间，各档占 N*p 的连续区间。
    # 两区间重叠的长度等于此人的对应档位概率。
    edges = np.r_[0.0, n * np.cumsum(pmf)]
    edges[-1] = n
    people = np.arange(n)[:, None]
    return np.maximum(
        0.0, np.minimum(people + 1, edges[1:]) - np.maximum(people, edges[:-1])
    )


def correlation_rows(a, b):
    a0 = a - a.mean(axis=1, keepdims=True)
    b0 = b - b.mean(axis=1, keepdims=True)
    denominator = np.sqrt(np.sum(a0 * a0, axis=1) * np.sum(b0 * b0, axis=1))
    if not np.all(denominator):
        raise ValueError("出现零方差拆半轮次")
    return np.sum(a0 * b0, axis=1) / denominator


def summarize(xy, xx):
    ratio = float(xy.mean() / xx.mean())
    # 对两个相关样本均值之比采用 delta method，保留同轮分子和分母的协方差。
    influence = (xy - ratio * xx) / xx.mean()
    return {
        "mean_xy": float(xy.mean()),
        "mean_xx": float(xx.mean()),
        "attainment_ratio": ratio,
        "ratio_monte_carlo_se": float(influence.std(ddof=1) / np.sqrt(len(xx))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=ROOT.parent / "分布重算" / "五档分布.csv"
    )
    parser.add_argument("--sizes", type=Path, default=ROOT / "真人拆半敏感性.json")
    parser.add_argument("--output", type=Path, default=ROOT / "同分布不同达成率.json")
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--iterations", type=int, default=100_000)
    args = parser.parse_args()
    if args.iterations < 2000:
        parser.error("至少运行 2000 轮")
    with args.input.open(encoding="utf-8", newline="") as file:
        rows = [
            r
            for r in csv.DictReader(file)
            if r["model"] == "GPT-4o"
            and r["method"] == "SSR"
            and r["stimulus"] == "image"
            and float(r["temperature"]) == 0.5
        ]
    sizes = next(
        s["sample_sizes_by_survey"]
        for s in json.loads(args.sizes.read_text())["scenarios"]
        if s["n_400_survey"] == ["381177"]
    )
    if (
        len(rows) != 57
        or set(sizes) != {r["survey"] for r in rows}
        or sum(sizes.values()) != 9300
    ):
        raise ValueError("概念 ID、概念数或样本量与指定场景不符")
    cohorts = []
    human_means = []
    pmf_error = 0.0
    human_rounding = 0.0
    max_sum_deviation = 0.0
    for row in rows:
        survey = row["survey"]
        n = sizes[survey]
        p = np.array([float(row[f"human_p{i}"]) for i in RATINGS])
        q = np.array([float(row[f"synthetic_p{i}"]) for i in RATINGS])
        max_sum_deviation = max(max_sum_deviation, abs(q.sum() - 1))
        if min(min(p), min(q)) < 0 or max(abs(p.sum() - 1), abs(q.sum() - 1)) > 1e-5:
            raise ValueError(f"{survey} 五档分布不合规")
        q /= q.sum()
        human_counts = np.rint(n * p).astype(int)
        human_rounding = max(
            human_rounding, float(np.max(np.abs(human_counts / n - p)))
        )
        if human_counts.sum() != n or human_rounding > 1e-5 or n % 2:
            raise ValueError(f"{survey} 无法还原偶数的真人整数计数")
        allocated = interval_allocation(q, n)
        pmf_error = max(pmf_error, float(np.max(np.abs(allocated.mean(axis=0) - q))))
        if np.max(np.abs(allocated.sum(axis=1) - 1)) > 1e-12 or pmf_error > 1e-12:
            raise ValueError(f"{survey} 构造未保留边际分布或逐人概率和")
        scores, counts = np.unique(allocated @ RATINGS, return_counts=True)
        human_means.append(float(human_counts @ RATINGS / n))
        cohorts.append(
            (
                n,
                human_counts,
                float(q @ RATINGS),
                scores,
                counts,
                np.random.default_rng([args.seed, int(survey), 0]),
                np.random.default_rng([args.seed, int(survey), 1]),
            )
        )
    correlations = np.empty((args.iterations, 3))
    constant_ai = np.array([c[2] for c in cohorts])[None, :]
    for start in range(0, args.iterations, 5000):
        count = min(args.iterations - start, 5000)
        human_test = np.empty((count, len(cohorts)))
        human_control = np.empty_like(human_test)
        polar_ai = np.empty_like(human_test)
        for col, (n, pop, _, values, distribution, human_rng, ai_rng) in enumerate(
            cohorts
        ):
            half = n // 2
            draw = human_rng.multivariate_hypergeometric(pop, half, size=count)
            human_test[:, col] = draw @ RATINGS / half
            human_control[:, col] = (pop @ RATINGS) / half - human_test[:, col]
            ai_draw = ai_rng.multivariate_hypergeometric(distribution, half, size=count)
            polar_ai[:, col] = ai_draw @ values / half
        block = correlations[start : start + count]
        block[:, 0] = correlation_rows(human_test, human_control)
        # 抽取半数相同行向量时，任何一个半样本都有相同的均值。
        block[:, 1] = correlation_rows(human_test, constant_ai)
        block[:, 2] = correlation_rows(human_test, polar_ai)
    xx, same, polar = correlations.T
    report = {
        "interpretation": "Constructed individual soft scores; these are not original respondent outputs, confidence bounds or extrema.",
        "n_concepts": 57,
        "n_people": 9300,
        "n_400_survey": "381177",
        "iterations": args.iterations,
        "seed": args.seed,
        "max_human_pmf_rounding_difference": human_rounding,
        "max_source_synthetic_row_sum_deviation_before_normalization": max_sum_deviation,
        "max_abs_difference_between_constructed_pooled_pmfs": pmf_error,
        "full_pearson_common": float(np.corrcoef(human_means, constant_ai[0])[0, 1]),
        "uniform_within_survey": summarize(same, xx),
        "polarized_within_survey": summarize(polar, xx),
        "paired_difference_uniform_minus_polarized": summarize(same - polar, xx),
    }
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
