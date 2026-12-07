# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib==3.11.2"]
# ///
"""每个点是一项调查，从已恢复的五档比例计算其真人与模型均分。"""
import csv
import statistics
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
with (root/"五档分布.csv").open() as source:
    rows=[r for r in csv.DictReader(source) if r["model"]=="GPT-4o" and
          r["stimulus"]=="image" and float(r["temperature"])==0.5]
fig, axes=plt.subplots(1,3,figsize=(11.2,4.5),sharex=True,sharey=True)
fig.subplots_adjust(left=.07,right=.985,top=.74,bottom=.19,wspace=.12)
fig.suptitle("Purchase intent across 57 US personal-care concepts",x=.07,y=.974,
             ha="left",fontweight="bold",fontsize=18)
fig.text(.07,.848,"GPT-4o with demographics and concept cards  |  Temperature 0.5  |  One dot per concept",color="#465961")
for axis,method,title in zip(axes,["DLR","FLR","SSR"],["Direct rating","Follow-up rating","Semantic similarity"]):
    subset=[r for r in rows if r["method"]==method]
    assert len(subset)==57
    x=[sum(i*float(r[f"human_p{i}"]) for i in range(1,6)) for r in subset]
    y=[sum(i*float(r[f"synthetic_p{i}"]) for i in range(1,6)) for r in subset]
    r=statistics.correlation(x,y)
    axis.set_title(f"{title}   ·   r = {r:.3f}",loc="left",fontsize=11)
    axis.plot([2.6,4.7],[2.6,4.7],"--",color="#838e91",linewidth=1)
    axis.scatter(x,y,s=25,color="#14695e",alpha=.68,edgecolor="white",linewidth=.45)
    axis.set(xlim=(2.6,4.7),ylim=(1,5.05),xticks=[3,3.5,4,4.5],yticks=[1,2,3,4,5])
    axis.spines[["top","right"]].set_visible(False)
    axis.grid(axis="y",color="#e3e8e7")
    axis.set_axisbelow(True)
axes[0].set_ylabel("Model mean (1–5)")
fig.text(.516,.085,"Human mean (1–5)",ha="center")
fig.text(.07,.012,"Data recovered from the vector paths in Maier et al., arXiv:2510.08338v3, Figs. 9, 17–18. Dashed line: equal means.",fontsize=8,color="#465961")
fig.savefig(root/"57个概念-均分对照.png",dpi=175,facecolor="white")
