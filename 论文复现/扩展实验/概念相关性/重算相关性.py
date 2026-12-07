# /// script
# requires-python = ">=3.11"
# dependencies = ["pymupdf==2.2"]
# ///
"""从 arXiv v3 图33和34读取五档相关性分布，用图35的散点和印刷值复核。"""
import csv
import hashlib
import json
import math
import re
import runpy
import statistics
import tarfile
from collections import defaultdict
from itertools import accumulate
from pathlib import Path

import pymupdf


HERE = Path(__file__).resolve().parent
common = runpy.run_path(str(HERE.parents[1] / "分布重算" / "重算分布.py"))
SOURCE = common["SOURCE"]
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != common["SHA256"]:
    raise ValueError("arXiv 源包 SHA-256 不符")


def mean_rating(pmf):
    return sum(i * p for i, p in enumerate(pmf, 1))


def compare_scatter(page, rows):
    # 图35两个上方面板的纵轴量程不同。线性映射对应其真实印刷端点。
    paths = page.get_drawings()
    frames = sorted((p["rect"] for p in paths if p["type"] == "f" and
                     p["items"][0][0] == "re" and
                     0 < p["rect"].y0 < page.rect.height / 3),
                    key=lambda r: r.x0)
    assert len(frames) == 2
    words = page.get_text("words")
    markers = [p["rect"] for p in paths if p["type"] == "fs" and len(p["items"]) == 8
               and p["fill"] and p["fill"][0] > 0.8 and p["fill"][2] == 0]
    assert len(markers) == 114
    res = {}
    for frame, method in zip(frames, ["SSR", "FLR"], strict=True):
        x_ticks, y_ticks = [], []
        for x0, y0, x1, y1, token, *_ in words:
            if not re.fullmatch(r"[0-9]\.[0-9]", token):
                continue
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            if frame.x0-1 < x < frame.x1+1 and 4 < y0-frame.y1 < 7:
                x_ticks.append(float(token))
            if 5 < frame.x0-x1 < 9 and frame.y0-1 < y < frame.y1+1:
                y_ticks.append(float(token))
        assert set(x_ticks) == {3.5, 4.0, 4.5}
        assert min(y_ticks) == (2.5 if method == "SSR" else 2) and max(y_ticks) == 4.5
        points = []
        for r in markers:
            x, y = (r.x0 + r.x1)/2, (r.y0 + r.y1)/2
            if frame.x0 <= x <= frame.x1 and frame.y0 <= y <= frame.y1:
                points.append((min(x_ticks)+(x-frame.x0)/frame.width*(max(x_ticks)-min(x_ticks)),
                               min(y_ticks)+(frame.y1-y)/frame.height*(max(y_ticks)-min(y_ticks))))
        source_points = [(row["human_mean"], row["synthetic_mean"]) for row in rows if row["method"] == method]
        assert len(points) == len(source_points) == 57
        # 散点没有调查编号，用坐标集合的一对一匹配交叉核验直方图均分。
        available = set(range(57))
        errors = []
        for pair in source_points:
            j = min(available, key=lambda k: math.dist(pair, points[k]))
            errors.append(max(abs(a-b) for a,b in zip(pair, points[j], strict=True)))
            available.remove(j)
        if max(errors) > 0.00005:
            raise ValueError(f"{method} 图35散点与直方图均分不符")
        res[method] = {"matched_points": 57, "max_axis_error": max(errors),
                       "scatter_pearson_R": statistics.correlation(*zip(*points))}
    return res


rows, groups = [], defaultdict(dict)
with tarfile.open(SOURCE) as tar:
    for fig in (33, 34):
        with pymupdf.open(stream=tar.extractfile(f"Fig{fig}.pdf").read(), filetype="pdf") as doc:
            page = doc[0]
            legends = page.get_text()
            for label in ["Embeddings", "LLM-Likert", "real", "w/ demographics"]:
                assert label in legends
            for concept, method, stimulus, human, synthetic in common["read_panels"](page, fig):
                assert concept not in groups[method] and stimulus == "image"
                groups[method][concept] = (human, synthetic)
                rows.append({
                    "figure": fig, "survey": concept, "method": method,
                    **{f"human_p{i}": v for i,v in enumerate(human,1)},
                    **{f"synthetic_p{i}": v for i,v in enumerate(synthetic,1)},
                    "human_mean": mean_rating(human), "synthetic_mean": mean_rating(synthetic),
                    "ks_similarity": 1 - max(abs(h-s) for h,s in zip(accumulate(human), accumulate(synthetic))),
                })
    assert len(rows) == 114 and set(groups["SSR"]) == set(groups["FLR"])
    assert all(max(abs(x-y) for x,y in zip(groups["SSR"][i][0],groups["FLR"][i][0])) < 1e-5 for i in groups["SSR"])
    with pymupdf.open(stream=tar.extractfile("Fig35.pdf").read(), filetype="pdf") as doc:
        scatter = compare_scatter(doc[0], rows)
        annotations = doc[0].get_text()
        printed_r = list(map(float, re.findall(r"R=([0-9.]+)", annotations)))
        printed_k = list(map(float, re.findall(r"mean=([0-9.]+)", annotations)))
        assert printed_r == [0.66, 0.70] and printed_k == [0.81, 0.62]

summary = []
for i, method in enumerate(["SSR", "FLR"]):
    group = [row for row in rows if row["method"] == method]
    assert len(group) == 57
    R = statistics.correlation([r["human_mean"] for r in group],[r["synthetic_mean"] for r in group])
    K = statistics.fmean(r["ks_similarity"] for r in group)
    assert round(R, 2) == printed_r[i] and round(K, 2) == printed_k[i]
    summary.append({"method": method, "concepts": len(group), "R_recomputed": R, "K_recomputed": K,
                    "human_mean_equal_concepts": statistics.fmean(r["human_mean"] for r in group),
                    "synthetic_mean_equal_concepts": statistics.fmean(r["synthetic_mean"] for r in group),
                    "fig35_R_printed": printed_r[i], "fig35_K_printed": printed_k[i],
                    **scatter[method], "paper_rho_percent": (82,91)[i], "rho_recomputed": None})
with (HERE / "五档分布及均分.csv").open("w", encoding="utf-8", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
output = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
(HERE / "重算与交叉验证.json").write_text(output + "\n", encoding="utf-8")
print(output)
