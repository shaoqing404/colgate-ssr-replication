"""从仓库公开 CSV/JSON 生成可离线阅读的静态页面。
在仓库根目录运行 uv run --offline --no-project python docs/_source/build.py。
输入文件、概念选样规则和数值格式均在本脚本中指定。
"""
import csv
import itertools
import json
import re
from html import escape
from pathlib import Path

repo = Path(__file__).resolve().parents[2]
experiment = repo / "论文复现/公开概念实验"
config = json.loads((experiment / "experiment.json").read_text())
summary = json.loads((experiment / "observed/summary.json").read_text())
responses = {
    (r["profile"], r["repeat"]): r["answer"] for r in
    map(json.loads, (experiment / "observed/raw.jsonl").read_text().splitlines())
    if r["mode"] == "free" and r["finish_reason"] == "stop"
}
base = "https://github.com/shaoqing404/colgate-ssr-replication"
blob = base + "/blob/main/"
links = {
    "guide":"论文复现/我们如何复现.md", "report":"论文复现/复现结论.md",
    "data":"论文复现/公开概念实验/experiment.json", "response":"论文复现/公开概念实验/observed/raw.jsonl",
    "scores":"论文复现/公开概念实验/observed/summary.json", "sample":"论文复现/公开概念实验/实验说明.md",
    "csv":"论文复现/分布重算/五档分布.csv","audit":"论文复现/分布重算/表1独立核对.json",
    "counter":"论文复现/图表重算/同分布不同达成率.json","lic":"LICENSE","third":"THIRD_PARTY_NOTICES.md"
}
methods = {"dlr":"直接给分","flr":"回答后判分","ssr":"语义评分"}
method_controls = ""
method_charts = ""
for code, name in methods.items():
    checked = " checked" if code == "ssr" else ""
    method_controls += f'<label class="method-option"><input type="radio" name="score-method" value="{code}"{checked}><span>{name}</span></label>'
    record = summary[code]
    cols = ''.join(f'<div class="column"><b>{100*p:.1f}%</b><span class="bar" style="--level:{100*p:.5f}%"></span></div>' for p in record["pmf"])
    text = {"dlr":"直接向模型收集的 16 个整数。","flr":"将 16 条自由回答逐条交给模型判为整数。","ssr":"16 条自由回答的五档平均概率权重。"}[code]
    mean = f'{record["mean"]:.4f}'
    method_charts += f'''<figure class="method-chart" data-method="{code}">
      <figcaption class="fig-lead"><span>{name}均分</span><strong>{mean}<small> / 5</small></strong></figcaption>
      <div class="chart">{cols}</div><div class="xlabels"><span>1 分</span><span>2 分</span><span>3 分</span><span>4 分</span><span>5 分</span></div>
      <p class="small">{text}</p>
    </figure>'''
region = {"Northeast":"东北部","Midwest":"中西部","South":"南部","West":"西部"}
gender = {"woman":"女","man":"男"}
profile_options = ""
profiles = ""
for code, desc in config["profiles"].items():
    age, sex, zone, income = desc.split("; ")
    label = f'{code}　{age.split()[1]} 岁，{gender[sex]}，美国{region[zone]}'
    selected = " selected" if code == "P06" else ""
    profile_options += f'<option value="{code}"{selected}>{label}</option>'
    answers = ""
    for row in (r for r in summary["per_trial"] if r["profile"] == code):
        repeat = row["repeat"]
        answers += f'''<div class="answer"><small>第 {repeat} 次自由回答</small><blockquote lang="en">{escape(responses[code, repeat])}</blockquote>
        <p class="small">回答后判分 {row["flr"]} / 5　·　SSR 期望分 {row["ssr_mean"]:.2f} / 5</p></div>'''
    profiles += f'''<article data-profile="{code}"><h4 class="profile-meta">{label}，家庭年收入 {income.split("USD ")[1]} 美元</h4>{answers}</article>'''
records = list(csv.DictReader((repo / "论文复现/分布重算/五档分布.csv").open()))
concepts = []
for row in records:
    if (row["model"],row["method"],row["stimulus"],row["temperature"])!=("GPT-4o","SSR","image","0.5"): continue
    human, model = [[float(row[f"{group}_p{i}"]) for i in range(1,6)] for group in ["human","synthetic"]]
    distance = max(abs(a-b) for a,b in zip(itertools.accumulate(human), itertools.accumulate(model)))
    concepts.append((1-distance, row["survey"], human, model))
assert len(concepts) == 57
concepts.sort()
example_options = ""
examples = ""
for i, name in [(56,"最像"),(28,"中位"),(0,"最不像")]:
    k, survey, human, model = concepts[i]
    selected = " selected" if i == 28 else ""
    example_options += f'<option value="{survey}"{selected}>{name}　调查 {survey}</option>'
    bars = ""
    for j,(a,b) in enumerate(zip(human,model),1):
        bars += f'''<tr><th scope="row">{j} 分</th>
        <td>{100*a:.1f}%<div class="mini" aria-hidden="true"><i style="--value:{100*a:.5f}%"></i></div></td>
        <td>{100*b:.1f}%<div class="mini model" aria-hidden="true"><i style="--value:{100*b:.5f}%"></i></div></td></tr>'''
    examples += f'''<figure data-survey="{survey}"><figcaption class="kline"><span>{name}　调查 {survey}</span><strong>K = {k:.3f}</strong></figcaption>
    <table class="compare-table"><thead><tr><th scope="col">档位</th><th scope="col">真人比例</th><th scope="col">GPT-4o 权重</th></tr></thead>
    <tbody>{bars}</tbody></table></figure>'''
page = Path(__file__).with_name("template.html.in").read_text()
values = {
    "method_controls": method_controls, "method_charts": method_charts,
    "profile_options": profile_options, "profiles": profiles,
    "example_options": example_options, "examples": examples, "repo": base,
    **{key: blob + target for key, target in links.items()}
}
page = re.sub(r"@([a-z_]+)", lambda match: values[match[1]], page)
(repo / "docs/index.html").write_text(page)
