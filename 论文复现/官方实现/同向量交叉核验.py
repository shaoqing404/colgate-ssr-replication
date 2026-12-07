"""用同一批 MiniLM 向量比较官方 ResponseRater 与项目评估器的五档评分。"""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from semantic_similarity_rating import ResponseRater
from sentence_transformers import SentenceTransformer


project = Path(__file__).resolve().parents[2]
model_path = sys.argv[1]
model = SentenceTransformer(model_path, device="cpu", local_files_only=True)
anchor_texts = {
    "intend": ["I definitely will not buy it.", "I probably will not buy it.",
               "I am undecided.", "I probably will buy it.", "I definitely will buy it."],
    "likely": ["Buying it is out of the question.", "I am unlikely to choose this.",
               "I might buy this, or I might not.", "I am likely to choose this.",
               "I am certain to choose this."],
}
# 人工构造的对照语句及数字仅用来检查接口。每两个相邻语句视作同个算例的两次回答。
texts = [
    "I already have a better option.", "I would skip this.",
    "It sounds useful if the price is low.", "I need to know the price first.",
    "I would try one pack.", "I might give it a go.",
    "My current product works fine.", "I would prefer to keep my usual brand.",
    "I would definitely choose this.", "I would buy it tomorrow.",
    "I am curious, but not sold yet.", "I would wait for a sample.",
]
sets = {key: model.encode(values).astype(float).tolist() for key, values in anchor_texts.items()}
vectors = model.encode(texts).astype(float)
reference = pl.DataFrame([
    {"id": name, "int_response": i + 1, "sentence": sentence, "embedding": sets[name][i]}
    for name, statements in anchor_texts.items() for i, sentence in enumerate(statements)
])
official = ResponseRater(reference)
per_text = official.get_response_pmfs("mean", vectors, epsilon=0, temperature=1)
per_person = per_text.reshape(6, 2, 5).mean(axis=1)
per_concept = np.stack([official.get_survey_response_pmf(group) for group in per_person.reshape(3, 2, 5)])

with TemporaryDirectory() as temp:
    folder = Path(temp)
    anchor_file, answers_file = folder / "anchors.json", folder / "respondents.jsonl"
    anchor_file.write_text(json.dumps({"embedding_model": "all-MiniLM-L6-v2", "anchor_sets": sets}))
    respondents = [
        {"concept_id": str(i // 2), "respondent_id": str(i), "human_rating": [1, 3, 4, 2, 5, 3][i],
         "response_embeddings": vectors[2 * i:2 * i + 2].tolist()}
        for i in range(6)
    ]
    answers_file.write_text("".join(json.dumps(row) + "\n" for row in respondents))
    completed = subprocess.run(
        [sys.executable, str(project / "复现评估.py"), str(anchor_file), str(answers_file),
         "--individuals", "--iterations", "20"],
        capture_output=True, text=True, check=True,
    )
    result = json.loads(completed.stdout)

    # 第六轴与前五个单位锚向量均正交，检查式(7)在分母为 0 时的处理。
    axes = np.eye(6)
    equal_reference = pl.DataFrame([
        {"id": "equal", "int_response": i + 1, "sentence": str(i + 1), "embedding": axes[i].tolist()}
        for i in range(5)
    ])
    with np.errstate(invalid="ignore"):
        equal_official = ResponseRater(equal_reference).get_response_pmfs("mean", axes[5:6])
    anchor_file.write_text(json.dumps({"embedding_model": "unit-axes", "anchor_sets": {"equal": axes[:5].tolist()}}))
    answers_file.write_text("".join(
        json.dumps({**row, "response_embeddings": [axes[5].tolist()]}) + "\n" for row in respondents
    ))
    equal_local = subprocess.run(
        [sys.executable, str(project / "复现评估.py"), str(anchor_file), str(answers_file)],
        capture_output=True, text=True,
    )
    if not (np.isnan(equal_official).all() and equal_local.returncode != 0 and "无法归一" in equal_local.stderr):
        raise AssertionError("等相似度边界的实际行为与记录不符")

other_people = [r["synthetic_pmf"] for c in result["concepts"] for r in c["respondents"]]
other_concepts = [c["synthetic_pmf"] for c in result["concepts"]]
np.testing.assert_allclose(other_people, per_person, rtol=0, atol=1e-10)
np.testing.assert_allclose(other_concepts, per_concept, rtol=0, atol=1e-10)
print(json.dumps({
    "text_examples": len(texts), "distinct_anchors": sum(map(len, anchor_texts.values())),
    "embedding_dimension": vectors.shape[1], "embedding_model": "all-MiniLM-L6-v2",
    "embedding_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "input_provenance": "handwritten integration-check sentences and artificial integer ratings",
    "compared_person_pmfs": len(other_people), "compared_concept_pmfs": len(other_concepts),
    "max_abs_error_person_pmf": float(np.max(np.abs(other_people - per_person))),
    "max_abs_error_concept_pmf": float(np.max(np.abs(other_concepts - per_concept))),
    "equal_cosine_input": {"official": "five NaNs", "local": "rejects unnormalizable input"},
    "atol": 1e-10, "passed": True,
}, ensure_ascii=False, indent=2))
