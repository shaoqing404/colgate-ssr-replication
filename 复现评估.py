# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""离线评估五档购买意愿，参考 Maier 等 arXiv:2510.08338v3 附录 A。"""

import argparse
import json
import math
import operator
import random
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path


HELP = """
运行
  uv run --script 复现评估.py anchors.json respondents.jsonl > report.json
  uv run --script 复现评估.py --split-input counts-and-means.jsonl > split-report.json
  uv run --script 复现评估.py --demo
  uv run --script 复现评估.py --example anchors > demo-anchors.json
  uv run --script 复现评估.py --example respondents > demo-respondents.jsonl

输入均为 UTF-8，使用已去标识的 ID。文件由调用方保存在本机。
  anchors.json 对象含 embedding_model（非空字符串）和 anchor_sets（对象）。
    每组为五个等维数组，依次对应 1 至 5 档。原研究用六组，本工具支持一组以上。
  respondents.jsonl 每行一个对象，含 concept_id、respondent_id（非空字符串）、
    human_rating（整数 1 至 5）和 response_embeddings（至少一个向量）。
    一个概念内每人一行。同人的多次模型输出均放在 response_embeddings 中，
    先按锚组平均，再按重复平均，最后每人等权。一个模型/题目/版本一次评估。
    所有锚句与回答必须来自同一嵌入模型和同一维度，逐人保存真实模型输出
    生成的向量；embedding_model 是输入方的声明。原文用 text-embedding-3-small。
  --example 导出完整的虚构数学算例，以坐标向量代替文本嵌入。
  --split-input 每个概念一行 JSON，字段为 concept_id、human_counts（从 1 至 5 档的真人整数人数）、
    synthetic_means（每个模拟受访者一个 1–5 之间的最终期望分，须先在其内部平均重复回答）。
    此模式计算全样本 R、真人拆半分母、人机拆半分子及其比值，并给出重复抽样计算的 Monte Carlo
    标准误；计算 K 还需要合成五档分布。接口不要求真人与模拟受访者一一配对。

指标
  各概念输出五档分布、均分、1-KS；跨概念等权计算全样本 Pearson 和平均 1-KS。
  各概念内真人随机均分两半；AI 独立抽同等人数。每轮跨概念算人机、人人相关，
  最终相除的是两个相关均值。奇数人数时每轮随机轮空一个真人，整组仍用于全样本指标。
  全部调用离线，固定随机种子。相关无法定义时输出 null；不把失效的轮次选择性剔除。
  默认输出聚合结果，--individuals 另含每人的软分数。该分布表示量表评分。
"""

N_RATINGS = 5
NUMERIC_TOLERANCE = 1e-12


@dataclass
class Respondent:
    identifier: str
    human: int
    pmf: list
    repeats: int


def unit_vector(values, dimension, label):
    if not isinstance(values, list) or not values:
        raise ValueError(f"{label} 必须是非空数值数组")
    if dimension is not None and len(values) != dimension:
        raise ValueError(f"{label} 应有 {dimension} 维，实际 {len(values)} 维")
    if not all(type(x) in (float, int) and math.isfinite(x) for x in values):
        raise ValueError(f"{label} 包含非有限数值或非数值")
    norm = math.hypot(*values)
    if not norm or not math.isfinite(norm):
        raise ValueError(f"{label} 的向量范数为零或溢出")
    return [x / norm for x in values]


def decode_anchors(data):
    if not isinstance(data, dict):
        raise ValueError("锚句文件应为 JSON 对象")
    model = data.get("embedding_model")
    sets = data.get("anchor_sets")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("缺少有效 embedding_model")
    if not isinstance(sets, dict) or not sets:
        raise ValueError("anchor_sets 至少需要一组锚句")
    result = {}
    dimension = None
    for name, rows in sets.items():
        if not name.strip() or not isinstance(rows, list) or len(rows) != N_RATINGS:
            raise ValueError(f"锚组 {name!r} 应具名且含五个有序向量")
        vectors = []
        for i, values in enumerate(rows, start=1):
            vector = unit_vector(values, dimension, f"锚组 {name} 第 {i} 档")
            dimension = len(vector)
            vectors.append(vector)
        result[name] = vectors
    return model, result, dimension


def rate_response(vector, anchors):
    # 论文式 (7)－(9)，epsilon=0、SSR 温度=1。先组内归一，再跨组平均。
    distributions = []
    for name, basis in anchors.items():
        cosines = [sum(map(operator.mul, vector, anchor)) for anchor in basis]
        minimum = min(cosines)
        weights = [value - minimum for value in cosines]
        total = sum(weights)
        if total <= NUMERIC_TOLERANCE:
            raise ValueError(f"回答对锚组 {name} 的五档相似度无可辨差异，无法归一")
        distributions.append([w / total for w in weights])
    return list(map(statistics.fmean, zip(*distributions)))


def read_panels(rows, anchors, dimension):
    panels = defaultdict(list)
    seen = set()
    for line_number, row in rows:
        try:
            if not isinstance(row, dict):
                raise ValueError("应为 JSON 对象")
            concept, person = row.get("concept_id"), row.get("respondent_id")
            if not all(isinstance(k, str) and k.strip() for k in (concept, person)):
                raise ValueError("concept_id 与 respondent_id 均须为非空字符串")
            if (concept, person) in seen:
                raise ValueError("概念内的 respondent_id 重复，请合并同一人的重复回答")
            rating = row.get("human_rating")
            if type(rating) is not int or not 1 <= rating <= N_RATINGS:
                raise ValueError("human_rating 必须是整数 1 至 5")
            repeats = row.get("response_embeddings")
            if not isinstance(repeats, list) or not repeats:
                raise ValueError("response_embeddings 缺失或为空")
            pmfs = []
            for i, values in enumerate(repeats, start=1):
                vector = unit_vector(values, dimension, f"第 {i} 次回答")
                pmfs.append(rate_response(vector, anchors))
            mean_pmf = list(map(statistics.fmean, zip(*pmfs)))
            panels[concept].append(Respondent(person, rating, mean_pmf, len(repeats)))
            seen.add((concept, person))
        except ValueError as error:
            raise ValueError(f"受访者文件第 {line_number} 行：{error}") from error
    if len(panels) < 2 or any(len(panel) < 2 for panel in panels.values()):
        raise ValueError("评估至少需要两个概念，且每概念至少有两位匹配受访者")
    return {k: sorted(panels[k], key=lambda p: p.identifier) for k in sorted(panels)}


def expected_rating(pmf):
    return sum(rating * mass for rating, mass in enumerate(pmf, start=1))


def pearson(left, right):
    try:
        return statistics.correlation(left, right)
    except statistics.StatisticsError:
        return None


def evaluate(panels, iterations, seed, include_people):
    cohorts = []
    concepts = []
    for name, people in panels.items():
        human = [p.human for p in people]
        simulated = [expected_rating(p.pmf) for p in people]
        cohorts.append((human, simulated))
        human_pmf = [human.count(r) / len(people) for r in range(1, N_RATINGS + 1)]
        simulated_pmf = list(map(statistics.fmean, zip(*(p.pmf for p in people))))
        ks_distance = max(abs(x - y) for x, y in zip(accumulate(human_pmf), accumulate(simulated_pmf)))
        item = dict(concept_id=name, people=len(people), llm_responses=sum(p.repeats for p in people),
                    human_pmf=human_pmf, synthetic_pmf=simulated_pmf,
                    human_mean=statistics.fmean(human), synthetic_mean=statistics.fmean(simulated),
                    ks_similarity=1 - ks_distance)
        if include_people:
            item["respondents"] = [dict(respondent_id=p.identifier, repeats=p.repeats, human_rating=p.human,
                                        synthetic_pmf=p.pmf, synthetic_mean=score)
                                   for p, score in zip(people, simulated)]
        concepts.append(item)

    full_pearson, split, warnings = split_half_metrics(cohorts, concepts, iterations, seed)
    return dict(concepts=concepts, full_pearson=full_pearson,
                mean_ks_similarity=statistics.fmean(c["ks_similarity"] for c in concepts),
                split_half=split, warnings=warnings)


def split_half_metrics(cohorts, concepts, iterations, seed, include_mcse=False):
    rng = random.Random(seed)
    correlations_xx, correlations_xy = [], []
    for _ in range(iterations):
        test, control, synthetic = [], [], []
        for human, simulated in cohorts:
            half = len(human) // 2
            shuffled = human.copy()
            rng.shuffle(shuffled)
            test.append(statistics.fmean(shuffled[:half]))
            control.append(statistics.fmean(shuffled[half:2 * half]))
            synthetic.append(statistics.fmean(rng.sample(simulated, half)))
        xx, xy = pearson(test, control), pearson(test, synthetic)
        if xx is not None:
            correlations_xx.append(xx)
        if xy is not None:
            correlations_xy.append(xy)
    xx = statistics.fmean(correlations_xx) if len(correlations_xx) == iterations else None
    xy = statistics.fmean(correlations_xy) if len(correlations_xy) == iterations else None
    ratio = None
    warnings = []
    full_pearson = pearson([c["human_mean"] for c in concepts], [c["synthetic_mean"] for c in concepts])
    if len(concepts) == 2:
        warnings.append("只有两个概念，非退化 Pearson 的绝对值恒为 1。")
    if full_pearson is None:
        warnings.append("全样本的真人或合成概念均分没有变异，Pearson 无法定义。")
    if xx is None or xy is None:
        warnings.append("存在概念均分为常数的拆半轮次，对应相关均值和达成率未定义。")
    elif abs(xx) <= NUMERIC_TOLERANCE:
        warnings.append("真人拆半相关均值接近零，达成率未定义。")
    else:
        ratio = xy / xx
        if xx <= 0:
            warnings.append("真人拆半基准为负，报告公式比值，不宜解释为达成率。")
    split = dict(iterations=iterations, seed=seed, valid_xx=len(correlations_xx),
                 valid_xy=len(correlations_xy), mean_xx=xx, mean_xy=xy, attainment_ratio=ratio)
    if include_mcse:
        root_n = math.sqrt(iterations)
        split["mean_xx_mcse"] = statistics.stdev(correlations_xx)/root_n if iterations > 1 and xx is not None else None
        split["mean_xy_mcse"] = statistics.stdev(correlations_xy)/root_n if iterations > 1 and xy is not None else None
        split["attainment_ratio_mcse"] = None
        if iterations > 1 and ratio is not None:
            # 配对的 delta 方法保留同轮 Rxy 和 Rxx 的协方差。
            residuals = [y-ratio*x for x,y in zip(correlations_xx, correlations_xy, strict=True)]
            split["attainment_ratio_mcse"] = statistics.stdev(residuals)/(abs(xx)*root_n)
    return full_pearson, split, warnings


def evaluate_counts_and_means(path, iterations, seed):
    records = {}
    for line, row in jsonl_rows(path):
        if not isinstance(row, dict):
            raise ValueError(f"拆半输入第 {line} 行应为 JSON 对象")
        name = row.get("concept_id")
        if not isinstance(name, str) or not name.strip() or name in records:
            raise ValueError(f"拆半输入第 {line} 行的 concept_id 为空、无效或已重复")
        counts = row.get("human_counts")
        if (not isinstance(counts, list) or len(counts) != N_RATINGS
                or any(type(n) is not int or n < 0 for n in counts) or sum(counts) < 2):
            raise ValueError(f"拆半输入第 {line} 行的 human_counts 需要五个非负整数，总数至少为 2")
        simulated = row.get("synthetic_means")
        if (not isinstance(simulated, list) or len(simulated) < sum(counts)//2
                or any(type(v) not in (int, float) or not 1 <= v <= N_RATINGS for v in simulated)):
            raise ValueError(f"拆半输入第 {line} 行的 synthetic_means 需要每人一个 1–5 的有限期望分，人数须够抽一个真人半组")
        human = [rating for rating, n in enumerate(counts, 1) for _ in range(n)]
        records[name] = (human, simulated)
    if len(records) < 2:
        raise ValueError("至少需要两个独立概念")
    cohorts, concepts = [], []
    for name in sorted(records):
        human, simulated = records[name]
        cohorts.append((human, simulated))
        concepts.append(dict(concept_id=name, human_n=len(human), synthetic_n=len(simulated),
                             half_n=len(human)//2, human_mean=statistics.fmean(human),
                             synthetic_mean=statistics.fmean(simulated)))
    full_pearson, split, warnings = split_half_metrics(cohorts, concepts, iterations, seed, include_mcse=True)
    if any(c["human_n"] % 2 for c in concepts):
        warnings.append("遇到奇数真人样本，每轮随机轮空一人，使两组等大；论文未说明奇数约定。")
    if any(c["human_n"] != c["synthetic_n"] for c in concepts):
        warnings.append("有概念的真人与模拟样本总数不同；仍从模拟群体独立抽取与真人半组相同的人数。")
    return dict(data_mode="counts_and_individual_means", concept_count=len(concepts),
                human_total=sum(c["human_n"] for c in concepts), synthetic_total=sum(c["synthetic_n"] for c in concepts),
                concepts=concepts, full_pearson=full_pearson, split_half=split, warnings=warnings)


def demo_data():
    basis = [[int(i == j) for j in range(5)] for i in range(5)]
    anchors = {"embedding_model": "toy-unit-vectors", "anchor_sets": {"demo": basis}}
    rows = []
    for concept, human, simulated in [("A", 1, (1, 3)), ("B", 3, (3, 3)), ("C", 5, (5, 5))]:
        for i in (1, 2):
            rows.append(dict(concept_id=concept, respondent_id=f"{concept}{i}", human_rating=human,
                             response_embeddings=[basis[r - 1] for r in simulated]))
    return anchors, rows


def jsonl_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, start=1):
            if line.strip():
                try:
                    yield number, json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"受访者文件第 {number} 行：{error}") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("anchors", type=Path, nargs="?", help="五档锚向量 JSON")
    parser.add_argument("respondents", type=Path, nargs="?", help="真人评分与配对的回答向量 JSONL")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="运行内置虚构数学算例")
    mode.add_argument("--example", choices=("anchors", "respondents"), help="导出算例输入至标准输出")
    mode.add_argument("--split-input", type=Path, help="由每概念真人五档人数与逐模拟受访者期望分计算拆半指标")
    parser.add_argument("--iterations", type=int, default=2000, help="随机拆半轮数，默认 2000")
    parser.add_argument("--seed", type=int, default=42, help="随机种子，默认 42")
    parser.add_argument("--individuals", action="store_true", help="输出逐人五档软分数和期望评分")
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations 至少为 1")
    if args.split_input:
        if args.anchors or args.respondents or args.individuals:
            parser.error("--split-input 单独读取一份 JSONL，不接受锚文件、逐人向量文件或 --individuals")
        result = evaluate_counts_and_means(args.split_input, args.iterations, args.seed)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return
    if (args.demo or args.example) and (args.anchors or args.respondents):
        parser.error("示例模式与输入文件不能同时使用")
    if args.demo or args.example:
        data, example = demo_data()
        if args.example:
            for obj in ([data] if args.example == "anchors" else example):
                print(json.dumps(obj, ensure_ascii=False))
            return
        rows = enumerate(example, start=1)
    else:
        if not args.anchors or not args.respondents:
            parser.error("请提供两个输入文件，或使用 --demo")
        data = json.loads(args.anchors.read_text(encoding="utf-8-sig"))
        rows = jsonl_rows(args.respondents)
    model, anchors, dimension = decode_anchors(data)
    result = evaluate(read_panels(rows, anchors, dimension), args.iterations, args.seed, args.individuals)
    output = dict(data_mode="toy_example" if args.demo else "user_supplied", embedding_model=model,
                  embedding_dimension=dimension, anchor_sets=list(anchors), ssr_temperature=1.0, ssr_epsilon=0.0,
                  **result)
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, OverflowError) as error:
        sys.exit(f"输入错误：{error}")
