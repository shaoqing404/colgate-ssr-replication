# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.5.5", "beartype==0.23.1", "polars==2.2.0", "sentence-transformers==6.3.0", "torch==2.15.0"]
# ///
"""Compare the pinned upstream ResponseRater to arXiv v3 equations on saved vectors."""
import gzip
import hashlib
import json
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
EXPERIMENT = REPRO / "公开概念实验"
ARCHIVE = REPRO / "原件/semantic-similarity-rating-v1.1.0.tar.gz"
REV = "86dcd2597c7824e4fd6546b884c5500c43a4b022"
ARCHIVE_SHA = "487261f45a98074733534e2f1038efc4917987bcdbf216949162825042d3e0f8"


def official_class(temp):
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == ARCHIVE_SHA
    package = Path(temp) / "semantic_similarity_rating"
    package.mkdir()
    with tarfile.open(ARCHIVE) as archive:
        for name in ("__init__.py", "compute.py", "response_rater.py"):
            source = archive.extractfile(f"semantic-similarity-rating-{REV}/{package.name}/{name}")
            (package / name).write_bytes(source.read())
    sys.path.insert(0, temp)
    from semantic_similarity_rating import ResponseRater
    return ResponseRater


def read_inputs():
    plan = json.loads((EXPERIMENT / "experiment.json").read_text())
    raw = [json.loads(line) for line in (EXPERIMENT / "observed/raw.jsonl").read_text().splitlines()]
    exemplar = json.loads((EXPERIMENT / "observed/summary.json").read_text())
    with gzip.open(EXPERIMENT / "observed/embeddings.json.gz", "rt") as fd:
        data = json.load(fd)
    vectors = {item["text"]: item["vector"] for item in data["items"]}
    groups = plan["anchor_sets"]
    references = [{"id":str(g), "int_response":r, "sentence":s, "embedding":vectors[s]}
                  for g, group in enumerate(groups) for r, s in enumerate(group, 1)]
    free = sorted([r for r in raw if r["mode"] == "free"], key=lambda r:(r["profile"],r["repeat"]))
    scores = {(r["profile"], r["repeat"]):r["ssr"] for r in exemplar["per_trial"]}
    assert len(free) == 16 and len(groups) == 6 and len(vectors) == 46
    return (pl.DataFrame(references), np.array([[vectors[s] for s in group] for group in groups]),
            np.array([vectors[r["answer"]] for r in free]),
            np.array([scores[r["profile"],r["repeat"]] for r in free]))


def normalized(array):
    return array / array.sum(axis=-1, keepdims=True)


def paper_pmf(cosine, eps=0., temperature=1.):
    closest_to_zero = cosine.argmin(axis=-1, keepdims=True)
    shifted = cosine - cosine.min(axis=-1, keepdims=True)
    floor = np.zeros_like(shifted)
    np.put_along_axis(floor, closest_to_zero, eps, axis=-1)
    initial = normalized(shifted + floor)
    return normalized(initial ** (1. / temperature))


def dist(a, b):
    return float(np.max(abs(a-b)))


def mean_score(pmfs):
    return float(pmfs.mean(axis=0) @ np.arange(1, 6))


def audit(rater_class):
    df, sets, answers, saved = read_inputs()
    rater = rater_class(df)
    unit_answers = answers / np.linalg.norm(answers, axis=1, keepdims=True)
    unit_sets = sets / np.linalg.norm(sets, axis=2, keepdims=True)
    cosines = np.einsum("ad,grd->agr", unit_answers, unit_sets)
    native = rater.get_response_pmfs("mean", answers)
    default = paper_pmf(cosines).mean(axis=1)
    assert dist(native, default) < 1e-10 and dist(native, saved) < 1e-10
    cases = []
    for temperature, eps in [(1., 0.), (.5, 0.), (2., 0.), (1., .01)]:
        expected = paper_pmf(cosines, eps, temperature).mean(axis=1)
        observed = rater.get_response_pmfs("mean", answers, temperature=temperature, epsilon=eps)
        cases.append({"scoring_temperature":temperature, "epsilon":eps, "paper_per_set_then_average_pi":mean_score(expected),
                      "official_mean_pi":mean_score(observed), "max_single_response_rating_prob_gap":dist(expected, observed)})
    small_epsilon = rater.get_response_pmfs("mean", answers, epsilon=.005)
    eps_equivalence = dist(small_epsilon, paper_pmf(cosines, .01).mean(axis=1))
    assert eps_equivalence < 1e-10
    # The following two procedures are counterexamples, separate from the paper.
    pooled_cosines = paper_pmf(cosines.mean(axis=1))
    averaged_repeats = paper_pmf(cosines.reshape(8,2,6,5).mean(axis=1)).mean(axis=1)
    expected_profiles = default.reshape(8,2,5).mean(axis=1)
    return {"version":REV, "n_free_texts":16, "n_people":8, "n_anchor_sets":6, "real_human_rows":0,
            "grid":cases, "max_saved_vs_official_probability_gap":dist(native, saved),
            "max_equivalent_eps_paper_0.01_package_0.005":eps_equivalence,
            "mean_anchor_cosine_before_scoring":{"pi":mean_score(pooled_cosines),"max_single_response_prob_gap":dist(pooled_cosines, default)},
            "mean_repeat_cosine_before_scoring":{"pi":mean_score(averaged_repeats),"max_profile_prob_gap":dist(averaged_repeats,expected_profiles)},
            "notes":"全部使用已有 DeepSeek 生成回答与 Qwen 向量，无真人评分。温度与 ε 的变化仅作数值敏感性验证。所有概率差的单位均为 0–1 概率。"}

if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        results = audit(official_class(temp))
    (HERE / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(results, ensure_ascii=False, indent=2))
