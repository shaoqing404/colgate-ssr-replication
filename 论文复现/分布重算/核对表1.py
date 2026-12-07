# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""用公开图中五档比例重算表 1 的统计量，并对照原 TeX 的印刷精度。"""
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
from itertools import accumulate
import json
import math
from pathlib import Path
import re
import statistics
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARCHIVE = ROOT / "原件/arXiv-2510.08338v3-source.tar.gz"
ARCHIVE_SHA = "5140e87d137080fb3dde42429852c635a42ac3e6cb2e272c68c4096a73a106e3"
SOURCES = {
    "primary": HERE / "五档分布.csv",
    "text_ablation": ROOT / "图表重算/文本消融/文本刺激五档分布.csv",
    "image_no_demographics": ROOT / "扩展实验/无画像图卡/五档与散点.csv",
}
KEY_FIELDS = ("model","demographics","stimulus","temperature","method","anchor")


def parse_table():
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Unexpected arXiv archive")
    with tarfile.open(ARCHIVE) as archive:
        source = archive.extractfile("main_for_arxiv.tex").read().decode()
    table = source.split(r"\label{tab:model_metrics_all_experiments}",1)[1].split(r"\end{tabular}",1)[0]
    entries = {}
    physical_rows = 0
    for line in table.splitlines():
        if not re.match(r"\s*(Direct|Textual)\s*&",line):
            continue
        physical_rows += 1
        cells = [c.strip() for c in line.strip().removesuffix(r"\\").split("&")]
        if len(cells) != 16:
            raise ValueError(f"Unexpected TeX column count in row {physical_rows}")
        elicit, dem, macro, stim, temp, basis = cells[:6]
        model = {r"\gem{}":"Gemini-2.0-Flash",r"\gpt{}":"GPT-4o"}[macro]
        for i,method in enumerate(("SSR","DLR" if elicit=="Direct" else "FLR")):
            if not cells[6+i]:
                continue
            anchor = basis if method=="SSR" else "n/a"
            key=(model,dem.lower(),stim.lower(),float(temp),method,anchor)
            if key in entries:
                raise ValueError(f"Duplicate TeX condition: {key}")
            pi,sd = [s.strip() for s in cells[14+i].split(r"$\pm$")]
            entries[key] = {"source_row": physical_rows, "rho_percent":cells[6+i],
                            "K":cells[8+i],"R":cells[10+i],"C":cells[12+i],"mean_PI":pi,"sd_PI":sd}
    if not entries or physical_rows==0:
        raise ValueError("Empty TeX extraction")
    return physical_rows, entries


def read_distributions():
    grouped, origins = defaultdict(dict),defaultdict(set)
    for kind,path in SOURCES.items():
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                method=row["method"]
                if kind=="image_no_demographics":
                    model,dem,stim,temp="Gemini-2.0-Flash","none","image",0.5
                else:
                    model,stim,temp=row["model"],row["stimulus"],float(row["temperature"])
                    dem={"full":"full","zero":"none"}[row.get("demographics","full")]
                # For this ambiguous SSR figure pair, this is a comparison candidate, not a recovered run label.
                key=(model,dem,stim,temp,method,"avg." if method=="SSR" else "n/a")
                survey=row.get("survey") or row["survey_id"]
                pair=tuple(tuple(float(row[f"{who}_p{i}"]) for i in range(1,6))
                           for who in ("human","synthetic"))
                for pmf in pair:
                    if min(pmf)<-1e-5 or abs(sum(pmf)-1)>1e-5:
                        raise ValueError(f"Invalid PMF for {key}: {survey}")
                existing=grouped[key].get(survey)
                if existing is not None and max(abs(x-y) for a,b in zip(existing,pair)
                                                 for x,y in zip(a,b))>1e-5:
                    raise ValueError(f"Inconsistent duplicate: {key} {survey}")
                grouped[key].setdefault(survey,pair)
                origins[key].add(kind)
    common=set(next(iter(grouped.values())))
    if len(common)!=57 or any(set(v)!=common for v in grouped.values()):
        raise ValueError("Concept IDs differ by condition")
    return grouped,origins


def compute(pairs):
    x,y,ks,cs=[],[],[],[]
    for human,synthetic in pairs:
        x.append(sum(i*p for i,p in enumerate(human,1)))
        y.append(sum(i*p for i,p in enumerate(synthetic,1)))
        ks.append(1-max(abs(a-b) for a,b in zip(accumulate(human),accumulate(synthetic))))
        cs.append(sum(a*b for a,b in zip(human,synthetic))/(math.hypot(*human)*math.hypot(*synthetic)))
    return {"R":statistics.correlation(x,y),"K":statistics.fmean(ks),"C":statistics.fmean(cs),
            "mean_PI":statistics.fmean(y),"sd_PI":statistics.pstdev(y)}


def compare(calculated,published):
    result={}
    for name,value in calculated.items():
        printed=published[name]
        quantum=Decimal(1).scaleb(Decimal(printed).as_tuple().exponent)
        rounded=Decimal(str(value)).quantize(quantum)
        result[name]={"calculated":value,"published":printed,"rounded":str(rounded),
                      "at_published_precision":rounded==Decimal(printed),
                      "distance_to_nearest_rounding_boundary":float(abs(quantum/2-abs(rounded-Decimal(str(value)))))}
    return result


def main():
    n_rows,entries=parse_table()
    groups,origins=read_distributions()
    if set(groups)-set(entries):
        raise ValueError("A reconstructed condition is missing in the table")
    ambiguous=("Gemini-2.0-Flash","none","image",0.5,"SSR","avg.")
    best=(*ambiguous[:-1],"4")
    actual={key:compute(g.values()) for key,g in groups.items()}
    output=[]
    for key,pub in entries.items():
        row=dict(zip(KEY_FIELDS,key),published_tex=pub,rho_status="published_only")
        if key not in actual:
            row["status"]="published_only"
        else:
            checks=compare(actual[key],pub)
            row.update(n_concepts=len(groups[key]),sources=sorted(origins[key]),checks=checks)
            if key==ambiguous:
                row["status"]="ambiguous_figure_ownership"
            elif all(c["at_published_precision"] for c in checks.values()):
                row["status"]="verified_at_print_precision"
            else:
                row["status"]="some_metrics_mismatch"
        if key==best:
            row["figure_caption_claim"]="Figures 29–31 claim this best set; their plotted distribution disagrees with this row."
            row["caption_attribution_test_only"]=compare(actual[ambiguous],pub)
        output.append(row)
    count=Counter(r["status"] for r in output)
    counters={}
    for label,subset in (("all_comparison_candidates",output),
                         ("unambiguous_figure_conditions",[r for r in output if r["status"]!="ambiguous_figure_ownership"]),
                         ("primary_12",[r for r in output if "primary" in r.get("sources",[])])):
        checks=[c for r in subset for c in r.get("checks",{}).values()]
        counters[label]={"metric_values_compared":len(checks),
                         "match_print_precision":sum(c["at_published_precision"] for c in checks)}
    report={"source_tex":"main_for_arxiv.tex / tab:model_metrics_all_experiments",
            "source_sha256":ARCHIVE_SHA,"input_CSV_sha256":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES.values()},
            "table_physical_rows":n_rows,"nonempty_method_conditions":len(entries),
            "reconstructed_condition_candidates":len(groups),"unique_survey_distribution_pairs":sum(map(len,groups.values())),
            "condition_status_counts":dict(count),"cell_counts":counters,
            "scope":"R, K, C (mean per-concept cosine), mean PI and population SD across 57 equally weighted synthetic concept means. Original TeX strings retain published precision. All rho values are transcribed only. Fig30–31 are compared with both candidate rows; no double counting.",
            "rows":output}
    destination=HERE/"表1独立核对.json"
    destination.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:report[k]for k in ("table_physical_rows","nonempty_method_conditions","condition_status_counts","cell_counts")},indent=2))


if __name__=="__main__":
    main()
