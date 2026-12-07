#!/usr/bin/env bash
# 从固定的论文源包及已保存模型输出重算。首次运行由 uv 准备脚本依赖。
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
uv run --script 分布重算/重算分布.py
uv run --script 图表重算/重算矢量图.py
uv run --script 图表重算/重算真人拆半.py
uv run --script 图表重算/同分布不同达成率.py
uv run --script 图表重算/文本消融/复算画像消融.py
uv run --script 扩展实验/无画像图卡/重算.py
uv run --script 扩展实验/概念相关性/重算相关性.py
uv run --script 扩展实验/概念相关性/两题人数约束.py
uv run --script 公开概念实验/score.py
uv run --script 分布重算/画概念对照图.py
uv run --script 分布重算/核对表1.py
uv run --no-project python - <<'PY'
import json
from pathlib import Path

rows = json.loads(Path("分布重算/重算指标.json").read_text())
# 论文表 1 相应条件，按刊载精度核对；数值抽取脚本不读本表。
expected = {
    ("GPT-4o", "DLR", "image", .5): (.661, .26),
    ("GPT-4o", "DLR", "image", 1.5): (.648, .29),
    ("GPT-4o", "DLR", "text", .5): (.720, .36),
    ("GPT-4o", "DLR", "text", 1.5): (.717, .37),
    ("GPT-4o", "FLR", "image", .5): (.687, .72),
    ("GPT-4o", "SSR", "image", .5): (.724, .88),
    ("Gemini-2.0-Flash", "DLR", "image", .5): (.640, .39),
    ("Gemini-2.0-Flash", "DLR", "image", 1.5): (.660, .41),
    ("Gemini-2.0-Flash", "DLR", "text", .5): (.541, .45),
    ("Gemini-2.0-Flash", "DLR", "text", 1.5): (.546, .46),
    ("Gemini-2.0-Flash", "FLR", "image", .5): (.736, .59),
    ("Gemini-2.0-Flash", "SSR", "image", .5): (.720, .80),
}
seen = set()
for row in rows:
    key = tuple(row[k] for k in ("model", "method", "stimulus", "temperature"))
    calculated = (round(row["pearson_R"], 3), round(row["mean_KS_similarity"], 2))
    if row["concepts"] != 57 or calculated != expected[key] or key in seen:
        raise ValueError((key, calculated))
    seen.add(key)
if seen != expected.keys():
    raise ValueError("实验条件未完整覆盖。")
print("表 1 已核对：12 个条件，每个 57 项调查，12 项 R 和 12 项 K 均吻合刊载精度。")
audit = json.loads(Path("分布重算/表1独立核对.json").read_text())
unambiguous = audit["cell_counts"]["unambiguous_figure_conditions"]
if unambiguous["match_print_precision"] != unambiguous["metric_values_compared"] or unambiguous["metric_values_compared"] != 105:
    raise ValueError(f"表 1 有归属明确的数值未通过核对：{unambiguous}")
print("表 1 扩展核验通过：21 个归属明确的条件，105 个非拆半指标数值与作者 TeX 一致。")
PY
