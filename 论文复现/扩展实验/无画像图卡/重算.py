# /// script
# requires-python = ">=3.11"
# dependencies = ["pypdf==7.2.0", "pymupdf==2.2"]
# ///
"""从作者图 29–31 读出两个无人口画像条件，保留图注冲突；附录 D 只重算可识别的参照。"""
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import statistics as st
import sys
import tarfile
from itertools import accumulate

import pymupdf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "原件/arXiv-2510.08338v3-source.tar.gz"
TABLE = {
    "SSR_best4": {"R": .414, "K": .91, "PI": 4.09, "rho_percent": 50.1},
    "SSR_avg": {"R": .143, "K": .91, "PI": 3.94, "rho_percent": 15.5},
    "FLR": {"R": .530, "K": .67, "PI": 4.25, "rho_percent": 64.3},
}


def load_reader(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    return reader


def ks(human, synthetic):
    return 1 - max(abs(h-s) for h,s in zip(accumulate(human), accumulate(synthetic),strict=True))


def mean_pi(pmf):
    return sum(i*p for i,p in enumerate(pmf,1))


def appendix_d():
    # 附录 D 的 GPT-4o 预测与测试集划分相互独立。给定随机 29/57 项，
    # 均值的期望为全 57 项 K 均值；无法据此恢复作者的树、折号或逐人预测。
    path = ROOT / "分布重算/五档分布.csv"
    with path.open(encoding="utf-8",newline="") as f:
        inputs = [r for r in csv.DictReader(f) if r["model"]=="GPT-4o" and
                  r["stimulus"]=="image" and r["temperature"]=="0.5"]
    stats = {}
    for method in ("SSR","FLR"):
        values = []
        for row in sorted((r for r in inputs if r["method"]==method), key=lambda r:r["survey"]):
            h,s = ([float(row[f"{prefix}_p{i}"]) for i in range(1,6)] for prefix in ("human","synthetic"))
            values.append(ks(h,s))
        if len(values)!=57:
            raise ValueError("Expected all 57 GPT-4o concepts")
        rng = random.Random(20261129)
        simulated = [st.mean(rng.sample(values,29)) for _ in range(300)]
        stats[method] = {"paper_K":.883 if method=="SSR" else .716,
                         "expected_K_over_random_29_of_57":st.mean(values),
                         "SE_of_300_split_mean_under_independent_uniform_splits":st.stdev(values)*math.sqrt((1-29/57)/(29*300)),
                         "alternative_300_splits_seed_20261129_K":st.mean(simulated)}
    return {"GPT4o_comparators":stats,"LightGBM_K_reported_only":.797,
            "LightGBM_rho_percent_reported_only":64.6,
            "original_split_membership_and_trained_tree_data_available":False}


def main():
    sys.dont_write_bytecode = True
    hist = load_reader("distribution_reader",ROOT/"分布重算/重算分布.py")
    scatter = load_reader("scatter_reader",ROOT/"图表重算/重算矢量图.py")
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if digest != hist.SHA256:
        raise ValueError("arXiv v3 archive hash differs")
    scatter.MODELS[29] = "Gemini-2.0-Flash"
    records = {"SSR":{},"FLR":{}}
    with tarfile.open(SOURCE) as archive:
        tex = archive.extractfile("main_for_arxiv.tex").read().decode()
        for fig in (29,30,31):
            caption_area = tex.split(f"{{Fig{fig}.pdf}}",1)[1].split(r"\end{figure",1)[0]
            if "best reference set (4)" not in caption_area:
                raise ValueError(f"Figure {fig} caption changed")
        points,plots = scatter.scatter(scatter.page_stream(archive,29),29,["SSR","FLR"])
        # 这两个参数只选择现有读取器的两种版式（32 项 / 25 项）；
        # 实际读取并输出的图号为 30 与 31。
        for figure, layout in ((30,17),(31,18)):
            with pymupdf.open(stream=archive.extractfile(f"Fig{figure}.pdf").read(),filetype="pdf") as doc:
                rows=hist.read_panels(doc[0],layout)
                for survey,method,stimulus,human,synthetic in rows:
                    if survey in records[method] or stimulus!="image":
                        raise ValueError("Repeated survey or wrong stimulus")
                    records[method][survey]=(figure,human,synthetic)
    rows, results = [], {}
    for method, plot in zip(("SSR","FLR"),plots,strict=True):
        group = records[method]
        if len(group)!=57 or set(group)!=set(records["SSR"]):
            raise ValueError("Missing survey ID")
        # 根据绘制顺序尝试关联编号，再逐点核验真人均分，以排除错位。
        differences=[]
        for survey,point in zip(sorted(group),[p for p in points if p["condition"]==method],strict=True):
            figure,h,s = group[survey]
            mx,my = mean_pi(h),mean_pi(s)
            if abs(mx-point["human_mean"])>1e-5:
                raise ValueError("Scatter order differs from survey order")
            differences.append(abs(my-point["synthetic_mean"]))
            rows.append([survey,figure,method,*h,*s,mx,my,ks(h,s),
                         point["draw_index"],point["human_mean"],point["synthetic_mean"]])
        result=hist.summarize([(h,s) for _,h,s in group.values()])
        target=TABLE["SSR_avg" if method=="SSR" else "FLR"]
        for metric, key, digits in (("pearson_R","R",3),("mean_KS_similarity","K",2),("mean_synthetic_PI","PI",2)):
            if round(result[metric],digits)!=target[key]:
                raise ValueError(f"{metric} does not round to reference")
        results[method]={"Fig30_31_histograms":result, "Fig29_scatter_R":plot["r"],
                         "Fig29_scatter_mean_synthetic_PI":plot["synthetic_mean"],
                         "max_abs_difference_in_paired_synthetic_PI_between_plots":max(differences),
                         "rho_recomputed":None}
    with (HERE/"五档与散点.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["survey","histogram_figure","method",*[f"human_p{i}" for i in range(1,6)],
                         *[f"synthetic_p{i}" for i in range(1,6)],"human_mean","synthetic_mean","ks_similarity",
                         "fig29_draw_index","fig29_human_mean","fig29_synthetic_mean"])
        writer.writerows(rows)
    summary={"sha256":digest,"model":"Gemini 2.0 Flash","demographics":"none","stimulus":"image",
             "generation_temperature":.5,"figure_captions_for_SSR":"best reference set (4)",
             "Table1_published":TABLE,"recomputed":results,"appendix_D":appendix_d()}
    (HERE/"结果.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
