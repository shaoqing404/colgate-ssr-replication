# /// script
# requires-python = ">=3.11"
# dependencies = ["pypdf==7.2.0"]
# ///
"""用图33/34黑阶梯的原始PDF操作数检验购买意愿题推断的五套人数。"""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import runpy
import tarfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
OTHER = BASE / "图表重算"
graphics = runpy.run_path(str(OTHER / "重算矢量图.py"))
source = graphics["SOURCE"]
assert hashlib.sha256(source.read_bytes()).hexdigest() == graphics["SOURCE_HASH"]


def pmf_by_survey(tar, figure):
    stream = graphics["page_stream"](tar, figure)
    labels = ["".join(re.findall(r"\(([^()]*)\)", text)).removeprefix("Survey: ")
              for text in re.findall(r"\[ (\(Survey: [^\]]+) \] TJ", stream)]
    assert all(re.fullmatch(r"\d{6}", label) for label in labels)
    panel_rows = defaultdict(list)
    for rect, clip in graphics["clips"](stream):
        path = clip.split("\nS\n", 1)[0]
        if "0.2 G" not in path:
            continue
        vertices = [(float(x), float(y)) for x,y,_ in graphics["VERTEX"].findall(path)]
        baseline = rect[1]
        bars = [y1-baseline for (x0,y0),(x1,y1) in zip(vertices, vertices[1:])
                if y0 == y1 and x1 > x0]
        assert len(bars) == 5 and min(bars) >= -1e-6
        panel_rows[baseline].append((rect[0], [p / sum(bars) for p in bars]))
    ordered = [sorted(items) for _, items in sorted(panel_rows.items(), reverse=True)]
    panels = {}
    offset = 0
    for upper, lower in zip(ordered[::2], ordered[1::2], strict=True):
        ids = labels[offset:offset+len(upper)]
        for label, (x1, a), (x2, b) in zip(ids, upper, lower, strict=True):
            assert x1 == x2 and max(abs(u-v) for u,v in zip(a,b)) < 3e-8
            panels[label] = a
        offset += len(upper)
    assert len(panels) == offset == len(labels)
    return panels


with tarfile.open(source) as tar:
    relevance = pmf_by_survey(tar, 33) | pmf_by_survey(tar, 34)
with (HERE / "五档分布及均分.csv").open(encoding="utf-8") as f:
    for row in csv.DictReader(f):
        assert max(abs(relevance[row["survey"]][i-1]-float(row[f"human_p{i}"])) for i in range(1,6)) < 1e-5
with (OTHER / "直接评分五档分布.csv").open(encoding="utf-8") as f:
    purchase = {
        r["survey_id"]: [float(r[f"human_{i}"]) for i in range(1,6)]
        for r in csv.DictReader(f) if r["model"] == "GPT-4o" and r["condition"] == "DLR-image"
    }
scenarios = json.loads((OTHER / "真人拆半敏感性.json").read_text())["scenarios"]
assert len(purchase) == len(relevance) == 57 and purchase.keys() == relevance.keys()


def possible_denominators(pmf, tolerance):
    result = []
    for n in range(1, 401):
        counts = [round(v*n) for v in pmf]
        if sum(counts) == n and max(abs(k/n-v) for k,v in zip(counts,pmf)) <= tolerance:
            result.append(n)
    return result


def check_scenarios(tolerance):
    valid = {}
    for key in sorted(relevance):
        r = possible_denominators(relevance[key], tolerance)
        p = possible_denominators(purchase[key], tolerance)
        joint = sorted(n for n in set(r).intersection(p) if n >= 150)
        assert r and p and joint
        valid[key] = {"purchase_possible_answer_counts": p, "relevance_possible_answer_counts": r,
                      "joint_no_missing_possible_sizes": joint, "n_min_allow_missing": max(150, min(p), min(r))}
    tested = []
    for s in scenarios:
        n_by_survey = s["sample_sizes_by_survey"]
        assert set(n_by_survey) == set(valid) and sum(n_by_survey.values()) == 9300
        no_missing, with_missing = [], []
        for key, n in n_by_survey.items():
            opts = valid[key]["relevance_possible_answer_counts"]
            if n not in opts:
                no_missing.append(key)
            if min(opts) > n:
                with_missing.append(key)
        tested.append({"purchase_condition_n400": s["n_400_survey"],
                       "incompatible_no_missing": no_missing,
                       "incompatible_allow_missing": with_missing})
    min_complete = sum(min(o["joint_no_missing_possible_sizes"]) for o in valid.values())
    min_incomplete = sum(o["n_min_allow_missing"] for o in valid.values())
    return {
        "tolerance": tolerance, "scenarios_from_purchase": tested,
        "min_total_if_complete": min_complete, "min_total_allow_item_missing": min_incomplete,
        "min_total_if_complete_and_some_n400": min_complete + min(
             400-min(o["joint_no_missing_possible_sizes"]) for o in valid.values() if 400 in o["joint_no_missing_possible_sizes"]),
        "min_total_allow_item_missing_and_some_n400": min_incomplete + 400 - max(o["n_min_allow_missing"] for o in valid.values()),
    }, valid


checks = []
for tol in [3e-8, 1e-7, 1e-6]:
    check, valid = check_scenarios(tol)
    checks.append(check)
    if tol == 1e-7:
        main = valid
assert all({k:v for k,v in c.items() if k != "tolerance"} ==
           {k:v for k,v in checks[0].items() if k != "tolerance"} for c in checks)
data = {"source_sha256": graphics["SOURCE_HASH"], "assumptions": [
        "Integer equal-weight human responses, at most one response per participant per item.",
        "Matched six-digit survey IDs across figures; recruited size 150 to 400; reported total 9300.",
        "In the missingness case, both items can have any positive number of completers up to that survey's recruited size."],
        "checks": checks, "possible_counts_tolerance_1e-7": main,
        "relevance_human_pmf_from_pdf_operators": relevance}
(HERE / "两题整数人数核查.json").write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n")
print(json.dumps(checks[1], ensure_ascii=False, indent=2))
