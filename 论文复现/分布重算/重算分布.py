# /// script
# requires-python = ">=3.11"
# dependencies = ["pymupdf==2.2"]
# ///
"""从 arXiv v3 的矢量绘图路径读取五档评分分布，重算表 1 的可识别指标。"""
import csv
import hashlib
import json
import math
import re
import statistics
import tarfile
from collections import defaultdict
from itertools import accumulate
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "原件/arXiv-2510.08338v3-source.tar.gz"
SHA256 = "5140e87d137080fb3dde42429852c635a42ac3e6cb2e272c68c4096a73a106e3"
FIGURES = (9, 10, 11, 12, 17, 18, 19, 20)
POINT_TOL = 0.003


def assert_near(a, b, tolerance):
    if abs(a - b) > tolerance:
        raise ValueError(f"校验不符: {a}, {b} (容差 {tolerance})")


def read_panels(page, figure):
    words = page.get_text("words")
    labels = [w for w in words if re.fullmatch(r"\d{6}", w[4])]
    paths = page.get_drawings()
    steps = [p for p in paths if p["type"] == "s" and 8 <= len(p["items"]) <= 11]
    lines = [p for p in paths if p["type"] == "s" and len(p["items"]) == 4]
    paired_rows = figure >= 17
    expected_labels = 57 if not paired_rows else (32 if figure % 2 else 25)
    assert len(labels) == expected_labels
    assert len(steps) == len(labels) * (2 if paired_rows else 1)
    assigned = defaultdict(list)
    for step in steps:
        segments = step["items"]
        # 连续两个档位高度相等时，Matplotlib 可省略中间的零长竖线。
        bars = [(a,b) for kind,a,b in segments if kind == "l" and b.x > a.x and a.y == b.y]
        if len(bars) != 5:
            raise ValueError("真人阶梯图没有五个可辨认的横段")
        centers = [(a.x+b.x)/2 for a,b in bars]
        nearest_labels = [w for w in labels if bars[0][0].x < (w[0]+w[2])/2 < bars[-1][1].x and w[3] < step["rect"].y0]
        label = max(nearest_labels, key=lambda w: w[3])
        assigned[label[4]].append((step,bars,centers))
    assert set(assigned) == {w[4] for w in labels}
    for survey, panels in assigned.items():
        panels.sort(key=lambda item:item[0]["rect"].y1)
        assert len(panels) == (2 if paired_rows else 1)
        for i,(step,bars,centers) in enumerate(panels):
            baseline = step["rect"].y1
            human_height = [baseline-a.y for a,b in bars]
            scale = sum(human_height)  # 五个概率之和为 1，共用同一零点及轴尺度。
            human = [h/scale for h in human_height]
            frames = [p["rect"] for p in paths if p["type"]=="f" and len(p["items"])==1 and
                      p["items"][0][0]=="re" and abs(p["rect"].y1-baseline)<POINT_TOL and
                      p["rect"].x0 < centers[0] < centers[-1] < p["rect"].x1]
            assert len(frames)==1
            frame=frames[0]
            # 用本面板印刷的纵轴刻度差独立核验由总概率得到的坐标比例。
            ticks=[w for w in words if re.fullmatch(r"\d\.\d+", w[4]) and
                   2 < frame.x0-w[2] < 9 and frame.y0-2 < (w[1]+w[3])/2 < baseline+2]
            assert len(ticks)>=2
            ticks.sort(key=lambda w:float(w[4]))
            low,high=ticks[0],ticks[-1]
            tick_scale=(low[1]-high[1])/(float(high[4])-float(low[4]))
            assert_near(scale,tick_scale,0.01)
            curves=[p for p in lines if abs(p["rect"].x0-centers[0])<POINT_TOL and
                    frame.y0-POINT_TOL<=p["rect"].y0<=p["rect"].y1<=baseline+POINT_TOL]
            assert len(curves)==(1 if paired_rows else 2)
            for curve in curves:
                points=[curve["items"][0][1]]+[item[2] for item in curve["items"]]
                for point,x in zip(points,centers,strict=True):
                    assert_near(point.x,x,POINT_TOL)
                synthetic=[(baseline-p.y)/scale for p in points]
                assert_near(sum(synthetic),1,0.00001)
                if min(synthetic)<-0.00001:raise ValueError("负概率")
                if paired_rows:
                    method=("SSR","FLR")[i]
                    stimulus="image"
                else:
                    method="DLR"
                    # Fig09–12 图例：橙线 Text、灰线 Image，均与真人阶梯轮廓叠画。
                    stimulus="text" if curve["color"][0]>0.5 else "image"
                yield survey,method,stimulus,human,synthetic


def summarize(pairs):
    h_means, s_means, ks, cos = [],[],[],[]
    for h,s in pairs:
        h_means.append(sum(i*v for i,v in enumerate(h,1)))
        s_means.append(sum(i*v for i,v in enumerate(s,1)))
        ks.append(1-max(abs(a-b) for a,b in zip(accumulate(h),accumulate(s))))
        cos.append(sum(a*b for a,b in zip(h,s))/(math.hypot(*h)*math.hypot(*s)))
    return {"concepts":len(pairs),"pearson_R":statistics.correlation(h_means,s_means),
            "mean_KS_similarity":statistics.mean(ks),"mean_cosine_similarity":statistics.mean(cos),
            "mean_human_PI":statistics.mean(h_means),"mean_synthetic_PI":statistics.mean(s_means)}

def shortlist(pairs,k=10):
    """补充分析：完整 57 项中，两边各取均分最高的十项，报告入围重合数。"""
    selections=[]
    margins=[]
    for side in (0,1):
        means={survey:sum(i*p for i,p in enumerate(distributions[side],1))
               for survey,distributions in pairs.items()}
        order=sorted(means,key=means.get,reverse=True)
        margin=means[order[k-1]]-means[order[k]]
        if margin<=0.00005:raise ValueError("名单边界存在并列或小于数字化精度")
        selections.append(order[:k])
        margins.append(margin)
    return {"k":k,"human":selections[0],"synthetic":selections[1],
            "overlap":sorted(set(selections[0])&set(selections[1])),
            "cutoff_score_gaps":margins}


def main():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==SHA256
    rows,groups,human_by_id=[],defaultdict(dict),{}
    with tarfile.open(SOURCE) as archive:
        for fig in FIGURES:
            filename=f"Fig{fig:02d}.pdf"
            with pymupdf.open(stream=archive.extractfile(filename).read(),filetype="pdf") as doc:
                for survey,method,stimulus,h,s in read_panels(doc[0],fig):
                    model="GPT-4o" if fig in (9,10,17,18) else "Gemini-2.0-Flash"
                    temp=1.5 if fig in (10,12) else 0.5
                    key=(model,method,stimulus,temp)
                    if survey in groups[key]:raise ValueError("重复概念")
                    groups[key][survey]=(h,s)
                    reference=human_by_id.setdefault(survey,h)
                    for a,b in zip(reference,h):assert_near(a,b,0.00001)
                    rows.append([filename,survey,*key,*h,*s])
    assert len(groups)==12 and len(human_by_id)==57
    assert all(set(g)==set(human_by_id) for g in groups.values())
    with (HERE/"五档分布.csv").open("w",newline="") as fp:
        w=csv.writer(fp)
        w.writerow(["figure","survey","model","method","stimulus","temperature",
                    *[f"human_p{i}" for i in range(1,6)],*[f"synthetic_p{i}" for i in range(1,6)]])
        w.writerows(rows)
    metrics=[]
    for key,pairs in sorted(groups.items()):
        result=dict(zip(("model","method","stimulus","temperature"),key),**summarize(pairs.values()))
        if key[1:] == ("SSR","image",0.5):
            result["exploratory_top10"]=shortlist(pairs)
        metrics.append(result)
    (HERE/"重算指标.json").write_text(json.dumps(metrics,indent=2)+"\n")
    for m in metrics:
        print(m["model"],m["method"],m["stimulus"],m["temperature"],
              f'R={m["pearson_R"]:.6f} K={m["mean_KS_similarity"]:.6f}')


if __name__=="__main__":
    main()
