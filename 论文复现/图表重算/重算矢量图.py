# /// script
# requires-python = ">=3.11"
# dependencies = ["pypdf==7.2.0"]
# ///
"""从 Maier 等人 arXiv v3 的原始矢量图重算概念平均分的 Pearson 相关系数。"""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics as st
import tarfile
from itertools import accumulate, combinations
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "原件" / "arXiv-2510.08338v3-source.tar.gz"
SOURCE_HASH = "5140e87d137080fb3dde42429852c635a42ac3e6cb2e272c68c4096a73a106e3"
MODELS = {
    2: "GPT-4o",
    6: "Gemini-2.0-Flash",
    9: "GPT-4o",
    11: "Gemini-2.0-Flash",
    13: "GPT-4o",
    15: "Gemini-2.0-Flash",
    21: "GPT-4o",
    22: "Gemini-2.0-Flash",
}
PANELS = {
    2: ("DLR-image", "FLR-image", "SSR-image"),
    6: ("DLR-image", "FLR-image", "SSR-image"),
    13: ("DLR-text", "DLR-image"),
    15: ("DLR-text", "DLR-image"),
    21: ("SSR-image", "FLR-image"),
    22: ("SSR-image", "FLR-image"),
}
NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
CLIP = re.compile(rf"q ({NUM}) ({NUM}) ({NUM}) ({NUM}) re W n")
TICK = re.compile(
    rf"({NUM}) ({NUM}) m\s+({NUM}) ({NUM}) l\s+B\s+1 w\s+q\s+"
    rf"1 0 -?0 1 {NUM} {NUM} cm\s+BT\s+/F\d+ {NUM} Tf\s+0 0 Td\s+"
    rf"\[\s*\(({NUM})\)\s*\] TJ\s+ET\s+Q"
)
MOVE = re.compile(rf"1 0 0 1 ({NUM}) ({NUM}) cm (/M\d+) Do")
VERTEX = re.compile(rf"^({NUM}) ({NUM}) ([ml])$", re.MULTILINE)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def page_stream(archive, number):
    member = archive.extractfile(f"Fig{number:02}.pdf")
    pdf = PdfReader(io.BytesIO(member.read()))
    return pdf.pages[0].get_contents().get_data().decode("latin1").replace("\x00", "")


def clips(stream):
    groups = list(CLIP.finditer(stream))
    for i, match in enumerate(groups):
        end = groups[i + 1].start() if i + 1 < len(groups) else len(stream)
        yield tuple(map(float, match.groups())), stream[match.end() : end]


def axes(stream, rect):
    x, y, w, h = rect
    xticks, yticks = {}, {}
    for tick in TICK.finditer(stream):
        a, b, c, d, label = map(float, tick.groups())
        if (
            a == c
            and d < b
            and abs(b - y) < 0.00001
            and x - 0.00001 <= a <= x + w + 0.00001
        ):
            xticks[a] = label
        if (
            b == d
            and c < a
            and abs(a - x) < 0.00001
            and y - 0.00001 <= b <= y + h + 0.00001
        ):
            yticks[b] = label
    result = []
    for ticks in (xticks, yticks):
        check(len(ticks) >= 3, f"坐标轴至少需要三个带值刻度，实际为 {ticks}")
        slope, intercept = st.linear_regression(ticks.keys(), ticks.values())
        residual = max(
            abs(slope * pt + intercept - value) for pt, value in ticks.items()
        )
        check(slope > 0 and residual < 1e-6, "非线性刻度或刻度识别错误")
        result.append(
            {
                "slope": slope,
                "intercept": intercept,
                "max_tick_residual": residual,
                "n_ticks": len(ticks),
            }
        )
    return result


def scatter(stream, fig, names):
    rows, summaries = [], []
    for j, (rect, clip_stream) in enumerate(clips(stream)):
        if j >= len(names):
            break
        # 仅识别该剪裁区内、q/Q 栈内连续的平移+符号调用，不计文本字形与图例。
        scope = re.search(r"\nq\n((?:1 0 0 1 [^\n]+ cm /M\d+ Do\n)+)Q", clip_stream)
        check(scope, f"图 {fig} 未找到散点图形指令")
        moves = MOVE.findall(scope[1])
        check(
            len(moves) == 57 and len({m[2] for m in moves}) == 1,
            f"图 {fig} 符号数或类型异常",
        )
        x_axis, y_axis = axes(stream, rect)
        points = []
        x, y = 0.0, 0.0
        for i, (dx, dy, _) in enumerate(moves, start=1):
            x += float(dx)
            y += float(dy)
            hx = x_axis["slope"] * x + x_axis["intercept"]
            sy = y_axis["slope"] * y + y_axis["intercept"]
            row = {
                "figure": fig,
                "panel": j + 1,
                "model": MODELS[fig],
                "condition": names[j],
                "draw_index": i,
                "pdf_x_pt": x,
                "pdf_y_pt": y,
                "human_mean": hx,
                "synthetic_mean": sy,
            }
            rows.append(row)
            points.append(row)
        centers = [(p["pdf_x_pt"], p["pdf_y_pt"]) for p in points]
        outside = sum(
            not (
                rect[0] <= x <= rect[0] + rect[2] and rect[1] <= y <= rect[1] + rect[3]
            )
            for x, y in centers
        )
        r = st.correlation(
            [p["human_mean"] for p in points], [p["synthetic_mean"] for p in points]
        )
        r_pdf = st.correlation(*zip(*centers))
        check(abs(r_pdf - r) < 1e-12, "从 PDF 到量表坐标的相关系数发生变化")
        summaries.append(
            {
                "figure": fig,
                "panel": j + 1,
                "model": MODELS[fig],
                "condition": names[j],
                "n_markers": len(points),
                "r": r,
                "pdf_r": r_pdf,
                "synthetic_mean": st.fmean(p["synthetic_mean"] for p in points),
                "outside_axis": outside,
                "coincident_pairs": sum(
                    math.dist(a, b) < 1e-7 for a, b in combinations(centers, 2)
                ),
                "pairs_with_centers_within_6pt": sum(
                    math.dist(a, b) < 6 for a, b in combinations(centers, 2)
                ),
                "clip": rect,
                "x_axis": x_axis,
                "y_axis": y_axis,
            }
        )
    check(len(summaries) == len(names), f"图 {fig} 缺面板")
    return rows, summaries


def direct_histograms(stream, fig):
    # 图 9/11 的每个概念有三次同区剪裁：真人阶梯、Text 折线、Image 折线。
    groups = list(clips(stream))
    # 381177 被 Matplotlib 的字距指令拆成 (Survey: 381) 73.4375 (177)。
    survey_text = re.findall(r"\[ (\(Survey: [^\]]+) \] TJ", stream)
    surveys = [
        "".join(re.findall(r"\(([^()]*)\)", text)).removeprefix("Survey: ")
        for text in survey_text
    ]
    check(all(survey.isdigit() for survey in surveys), "概念 ID 中存在非数字")
    check(
        len(surveys) == len(set(surveys)) == 57 and len(groups) == 3 * 57,
        f"图 {fig} 概念数量异常",
    )
    rows = []
    for i, survey in enumerate(surveys):
        triplet = groups[3 * i : 3 * i + 3]
        rect = triplet[0][0]
        check(all(r == rect for r, _ in triplet), "三条曲线不属于同一子图")
        # 纵轴使用真实刻度拟合；横轴有些面板隐藏标签，直接核对曲线几何位置。
        left, bottom, _width, height = rect
        yticks = {}
        for tick in TICK.finditer(stream):
            a, b, c, d, value = map(float, tick.groups())
            if (
                b == d
                and c < a
                and abs(left - a) < 1e-5
                and bottom - 1e-5 <= b <= bottom + height + 1e-5
            ):
                yticks[b] = value
        check(len(yticks) >= 3, "DLR 图缺少刻度")
        slope, intercept = st.linear_regression(yticks.keys(), yticks.values())
        check(
            max(abs(slope * p + intercept - v) for p, v in yticks.items()) < 1e-6,
            "DLR 刻度非线性",
        )
        pmfs = []
        for k, (_, body) in enumerate(triplet):
            path = body.split("\nS\n", 1)[0]
            vertices = [(float(a), float(b)) for a, b, _ in VERTEX.findall(path)]
            if k == 0:
                check(len(vertices) == 12, "真人阶梯顶点数异常")
                intervals = [(vertices[m], vertices[m + 1]) for m in (1, 3, 5, 7, 9)]
                check(
                    all(a[1] == b[1] and a[0] < b[0] for a, b in intervals),
                    "真人阶梯几何形状异常",
                )
                xs = [(a[0] + b[0]) / 2 for a, b in intervals]
                ys = [a[1] for a, b in intervals]
            else:
                check(
                    len(vertices) == 5
                    and max(abs(x - v[0]) for x, v in zip(xs, vertices)) < 1e-5,
                    "合成折线的五档与真人阶梯未对齐",
                )
                ys = [y for x, y in vertices]
            masses = [slope * y + intercept for y in ys]
            check(min(masses) > -1e-7 and abs(sum(masses) - 1) < 2e-6, "五档概率和异常")
            # 清除绘图坐标小数截断带来的零以下尾数，总量归一。
            positive = [max(0, m) for m in masses]
            pmfs.append([m / sum(positive) for m in positive])
        for name, synthetic in zip(("DLR-text", "DLR-image"), pmfs[1:]):
            human = pmfs[0]
            row = {
                "figure": fig,
                "survey_id": survey,
                "model": MODELS[fig],
                "condition": name,
                "human_mean": sum(i * x for i, x in enumerate(human, 1)),
                "synthetic_mean": sum(i * x for i, x in enumerate(synthetic, 1)),
                "ks_similarity": 1
                - max(
                    abs(a - b) for a, b in zip(accumulate(human), accumulate(synthetic))
                ),
            }
            row.update({f"human_{i}": p for i, p in enumerate(human, 1)})
            row.update({f"synthetic_{i}": p for i, p in enumerate(synthetic, 1)})
            rows.append(row)
    return rows


def csv_file(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=SOURCE, help="arXiv v3 原始 TeX 压缩包"
    )
    parser.add_argument("--output", type=Path, default=ROOT, help="输出目录")
    args = parser.parse_args()
    digest = hashlib.sha256(args.source.read_bytes()).hexdigest()
    check(digest == SOURCE_HASH, "来源文件 SHA-256 与固定的 arXiv v3 源包不符")
    points, panels, distributions = [], [], []
    with tarfile.open(args.source, "r:gz") as archive:
        for fig, names in PANELS.items():
            found, summaries = scatter(page_stream(archive, fig), fig, names)
            points.extend(found)
            panels.extend(summaries)
        for fig in (9, 11):
            distributions.extend(direct_histograms(page_stream(archive, fig), fig))

    replicas = []
    for model, condition in sorted({(p["model"], p["condition"]) for p in panels}):
        group = [
            p for p in panels if p["model"] == model and p["condition"] == condition
        ]
        vectors = [
            [
                q
                for q in points
                if q["figure"] == p["figure"] and q["panel"] == p["panel"]
            ]
            for p in group
        ]
        hist = [
            d
            for d in distributions
            if d["model"] == model and d["condition"] == condition
        ]
        result = {
            "model": model,
            "condition": condition,
            "figures": [p["figure"] for p in group],
            "r": group[0]["r"],
        }
        if len(vectors) == 2:
            result["max_abs_score_difference_between_scatter_figures"] = max(
                abs(a[k] - b[k])
                for a, b in zip(*vectors)
                for k in ("human_mean", "synthetic_mean")
            )
            check(
                result["max_abs_score_difference_between_scatter_figures"] < 1e-6,
                "同条件两版散点图坐标不一致",
            )
        if hist:
            result["histogram_n"] = len(hist)
            result["histogram_r"] = st.correlation(
                [r["human_mean"] for r in hist], [r["synthetic_mean"] for r in hist]
            )
            result["histogram_mean_ks_similarity"] = st.fmean(
                r["ks_similarity"] for r in hist
            )
            result["max_abs_scatter_vs_histogram_score_difference"] = max(
                abs(a[k] - b[k])
                for a, b in zip(vectors[0], hist)
                for k in ("human_mean", "synthetic_mean")
            )
            check(
                result["max_abs_scatter_vs_histogram_score_difference"] < 1e-6,
                "散点与独立分布提取不一致",
            )
        replicas.append(result)
    args.output.mkdir(parents=True, exist_ok=True)
    csv_file(args.output / "散点坐标.csv", points)
    csv_file(args.output / "直接评分五档分布.csv", distributions)
    human_means = [
        p["human_mean"]
        for p in points
        if p["figure"] == 2 and p["condition"] == "SSR-image"
    ]
    real_panel = {
        "n_concepts": len(human_means),
        "grand_mean": st.fmean(human_means),
        "population_sd": st.pstdev(human_means),
        "sample_sd": st.stdev(human_means),
    }
    results = {
        "source": "https://arxiv.org/src/2510.08338v3",
        "sha256": digest,
        "human_concept_means": real_panel,
        "panels": panels,
        "checks": replicas,
    }
    (args.output / "图表重算结果.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for row in replicas:
        print(
            row["model"],
            row["condition"],
            f"R={row['r']:.8f}",
            f"K={row['histogram_mean_ks_similarity']:.8f}"
            if "histogram_r" in row
            else "",
        )


if __name__ == "__main__":
    main()
