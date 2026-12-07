# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib==3.11.2"]
# ///
"""用已保存的 DeepSeek 汇总结果绘制三种办法的五档分布。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parent
data = json.loads((root / "observed/summary.json").read_text(encoding="utf-8"))
methods = [
    ("dlr", "Direct rating", "#507389"),
    ("flr", "Follow-up rating", "#547e6c"),
    ("ssr", "Semantic similarity", "#3157a4"),
]

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), sharey=True)
fig.subplots_adjust(left=0.07, right=0.985, bottom=0.24, top=0.71, wspace=0.19)
fig.text(0.07, 0.925, "How the same eight profiles rated AURAFOAM",
         fontsize=17, weight="bold", color="#1f2f42")
fig.text(0.07, 0.84, "DeepSeek    /    2 trials per profile    /    1 product concept",
         fontsize=10, color="#465a6d")

for axis, (key, label, color) in zip(axes, methods):
    values = data[key]["pmf"]
    bars = axis.bar(data["ordered_scale"], values, color=color, width=0.73)
    axis.set(xlim=(0.4, 5.6), ylim=(0, 1), xticks=data["ordered_scale"], yticks=[0, 0.5, 1])
    axis.set_title(f"{label}   ·   {data[key]['mean']:.2f}/5", loc="left", fontsize=11)
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.bar_label(bars, labels=[f"{x:.0%}" if x else "" for x in values],
                   fontsize=9, padding=2, color="#273548")
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#b8c3cb")
    axis.tick_params(length=0, labelcolor="#425264")
    axis.grid(axis="y", color="#e4e9ee")
    axis.set_axisbelow(True)

fig.text(0.07, 0.094, "Purchase intent:  1 = definitely would not buy  /  5 = definitely would buy",
         fontsize=10, color="#34485b")
fig.text(0.07, 0.028, "Direct and follow-up bars count ratings. Semantic similarity bars show mean weights across free answers.",
         fontsize=9, color="#465a6d")
fig.savefig(root / "三种评分对照.png", dpi=160, facecolor="white",
            metadata={"Software": "Matplotlib"})
