# /// script
# requires-python = ">=3.11"
# dependencies = ["pypdf==7.2.0"]
# ///
"""从 Fig23–28 提取文本概念卡在完整人口画像与未提供画像时的结果，无模型调用。"""

import argparse
import csv
import hashlib
import io
import json
import re
import statistics as st
import tarfile
from itertools import accumulate
from pathlib import Path

from pypdf import PdfReader

DIR = Path(__file__).resolve().parent
SOURCE = DIR.parent.parent / "原件" / "arXiv-2510.08338v3-source.tar.gz"
SHA = "5140e87d137080fb3dde42429852c635a42ac3e6cb2e272c68c4096a73a106e3"
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
CLIP = re.compile(rf"q ({NUMBER}) ({NUMBER}) ({NUMBER}) ({NUMBER}) re W n")
VERTEX = re.compile(rf"^({NUMBER}) ({NUMBER}) [ml]$", re.MULTILINE)
SYMBOL = re.compile(rf"1 0 0 1 ({NUMBER}) ({NUMBER}) cm (/M\d+) Do")
ORDER = [("SSR", "full"), ("SSR", "zero"), ("FLR", "full"), ("FLR", "zero")]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def get_figure(archive, index):
    pdf = PdfReader(io.BytesIO(archive.extractfile(f"Fig{index}.pdf").read()))
    return pdf.pages[0].get_contents().get_data().decode("latin1").replace("\x00", "")


def regions(stream):
    starts = list(CLIP.finditer(stream))
    result = []
    for i, m in enumerate(starts):
        stop = starts[i + 1].start() if i + 1 < len(starts) else len(stream)
        result.append((tuple(map(float, m.groups())), stream[m.end() : stop]))
    return result


def five_pmf(triplet):
    _x, baseline, _, _ = triplet[0][0]
    pmfs = []
    scale = None
    for n, (rect, body) in enumerate(triplet):
        require(rect == triplet[0][0], "同一子图的三条曲线不在同一坐标系")
        path = body.split("\nS\n", 1)[0]
        vertices = [(float(a), float(b)) for a, b in VERTEX.findall(path)]
        if n == 0:
            require(
                len(vertices) == 12
                and abs(vertices[0][1] - baseline) < 1e-5
                and abs(vertices[-1][1] - baseline) < 1e-5,
                "真人阶梯起止或顶点数异常",
            )
            flats = [(vertices[i], vertices[i + 1]) for i in (1, 3, 5, 7, 9)]
            require(
                all(a[0] < b[0] and a[1] == b[1] for a, b in flats), "真人阶梯形态异常"
            )
            xs = [(a[0] + b[0]) / 2 for a, b in flats]
            ys = [a[1] for a, _ in flats]
        else:
            require(
                len(vertices) == 5
                and max(abs(a[0] - b) for a, b in zip(vertices, xs)) < 1e-5,
                "五档位置没有对齐",
            )
            ys = [y for _, y in vertices]
            # 前景线的颜色及图例确认顺序。将换行折叠为单空格。
            command = " ".join(path.split())
            color = (
                "0.9019607843 0.6235294118 0 RG",
                "0 0.6196078431 0.4509803922 RG",
            )[n - 1]
            require(color in command, f"与图例对应的颜色编码未匹配：{color}")
        heights = [y - baseline for y in ys]
        require(min(heights) > -1e-5 and sum(heights) > 0, "五档高度异常")
        heights = [max(0, x) for x in heights]
        if n == 0:
            scale = sum(heights)
        require(abs(sum(heights) / scale - 1) < 1e-6, "人机概率为1时的绘图高度不一致")
        pmfs.append([h / sum(heights) for h in heights])
    return pmfs


def histograms(archive, fig):
    model = "GPT-4o" if fig in (23, 24) else "Gemini-2.0-Flash"
    clips = regions(get_figure(archive, fig))
    expected = 32 if fig in (23, 25) else 25
    require(len(clips) == expected * 6, "面板总数异常")
    above = {}
    rows = []
    for i in range(0, len(clips), 3):
        triplet = clips[i : i + 3]
        (x, y, _, _), body = triplet[-1]
        labels = re.findall(r"\[ (\(Survey: [^\]]+) \] TJ", body)
        if labels:
            require(len(labels) == 1, "同一子图找到多个概念 ID")
            survey = "".join(re.findall(r"\(([^()]*)\)", labels[0])).removeprefix(
                "Survey: "
            )
            require(survey.isdigit(), "无效概念 ID")
            above[x] = (survey, y)
            method = "SSR"
        else:
            survey, upper = above[x]
            require(0 < upper - y < 100, "下一行与其上方概念标题不对应")
            method = "FLR"
        human, full, zero = five_pmf(triplet)
        for persona, synthetic in [("full", full), ("zero", zero)]:
            row = {
                "figure": fig,
                "survey_id": survey,
                "model": model,
                "method": method,
                "demographics": persona,
                "stimulus": "text",
                "temperature": 0.5,
                "anchor_sets": "avg. (six)" if method == "SSR" else "n/a",
                "human_mean": sum(r * p for r, p in enumerate(human, 1)),
                "synthetic_mean": sum(r * p for r, p in enumerate(synthetic, 1)),
                "ks_similarity": 1
                - max(
                    abs(a - b) for a, b in zip(accumulate(human), accumulate(synthetic))
                ),
            }
            row.update({f"human_p{i}": p for i, p in enumerate(human, 1)})
            row.update({f"synthetic_p{i}": p for i, p in enumerate(synthetic, 1)})
            rows.append(row)
    return rows


def scatter_correlation(stream):
    panel = re.search(r"\nq\n((?:1 0 0 1 [^\n]+ cm /M\d+ Do\n)+)Q", stream)
    require(panel, "散点 PDF 无连续矢量符号")
    draws = SYMBOL.findall(panel[1])
    require(
        len(draws) == 57 and len({m for _, _, m in draws}) == 1, "散点面板符号数不为 57"
    )
    x = list(accumulate(float(a) for a, _, _ in draws))
    y = list(accumulate(float(b) for _, b, _ in draws))
    return st.correlation(x, y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DIR)
    args = parser.parse_args()
    require(
        hashlib.sha256(args.source.read_bytes()).hexdigest() == SHA,
        "源包 SHA-256 不匹配",
    )
    rows = []
    results = []
    with tarfile.open(args.source, "r:gz") as archive:
        for fig in (23, 24, 25, 26):
            rows.extend(histograms(archive, fig))
        for fig, model in [(27, "GPT-4o"), (28, "Gemini-2.0-Flash")]:
            plots = regions(get_figure(archive, fig))
            require(len(plots) == 8, "散点/分布面板总数异常")
            for (method, persona), (_, body) in zip(ORDER, plots[:4]):
                group = [
                    r
                    for r in rows
                    if r["model"] == model
                    and r["method"] == method
                    and r["demographics"] == persona
                ]
                require(
                    len(group) == len({r["survey_id"] for r in group}) == 57,
                    "概念不全或重复",
                )
                r = st.correlation(
                    [p["human_mean"] for p in group],
                    [p["synthetic_mean"] for p in group],
                )
                independent = scatter_correlation(body)
                require(
                    abs(r - independent) < 1e-6, "直方图与散点图的独立重算结果不一致"
                )
                result = {
                    "model": model,
                    "method": method,
                    "demographics": persona,
                    "concepts": len(group),
                    "histogram_r": r,
                    "scatter_r": independent,
                    "scatter_figure": fig,
                    "mean_ks_similarity": st.fmean(p["ks_similarity"] for p in group),
                    "mean_synthetic_pi": st.fmean(p["synthetic_mean"] for p in group),
                }
                print(
                    model,
                    method,
                    persona,
                    f"R={r:.8f}",
                    f"K={result['mean_ks_similarity']:.8f}",
                )
                results.append(result)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "文本刺激五档分布.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "文本消融结果.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
