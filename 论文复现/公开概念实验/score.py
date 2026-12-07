# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Offline replay of captured embeddings, or create embeddings in a private local process."""
from contextlib import contextmanager
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import statistics
import subprocess
import tempfile
import time
import urllib.request

HERE = Path(__file__).resolve().parent
PLAN_PATH = HERE / "experiment.json"
PLAN = json.loads(PLAN_PATH.read_text())
MODEL_FILE = "Qwen3-Embedding-8B-Q4_K_M.gguf"
EXPECTED_SHA = "3fcd3febec8b3fd64435204db75bf0dd73b91e8d0661e0331acfe7e7c3120b85"


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def collect(trial_dir):
    raw = trial_dir / "raw.jsonl"
    trials = {}
    for line in raw.read_text().splitlines():
        r = json.loads(line)
        if r["plan_sha256"] != digest(PLAN_PATH):
            raise ValueError("Unexpected plan")
        if r["finish_reason"] == "length" and not r["answer"]:
            continue
        if r["finish_reason"] != "stop":
            raise ValueError("Incomplete response")
        item = trials.setdefault((r["profile"], r["repeat"]), {})
        if r["mode"] in item:
            raise ValueError("Duplicate trial")
        item[r["mode"]] = r["answer"].strip()
    expected = {(p, i) for p in PLAN["profiles"] for i in range(1, PLAN["replicates_per_profile"]+1)}
    if set(trials) != expected or any(set(r) != {"free", "dlr", "flr"} for r in trials.values()):
        raise ValueError("Incomplete check-point")
    for r in trials.values():
        if any(r[k] not in {"1","2","3","4","5"} for k in ["dlr","flr"]):
            raise ValueError("Invalid Likert score")
    return dict(sorted(trials.items()))


@contextmanager
def embedding_process(binary, model):
    # Use a fresh loopback port and task-scoped process. No external server or proxies.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with tempfile.TemporaryFile() as log:
        cmd = [str(binary), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
               "--embeddings", "--pooling", "last", "--ctx-size", "2048", "--parallel", "1"]
        proc = subprocess.Popen(cmd, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 100
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read().decode(errors="replace")[-1500:])
                try:
                    with opener.open(base + "/health", timeout=1) as response:
                        if json.load(response).get("status") == "ok":
                            break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("Isolated embedding server did not become ready")
            yield opener, base
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def create_embeddings(texts, raw, target, binary, model):
    if digest(model) != EXPECTED_SHA:
        raise ValueError(f"Expected embedding weights sha256 {EXPECTED_SHA}")
    pairs = []
    with embedding_process(binary, model) as (opener, base):
        for text in texts:
            payload = json.dumps({"input": text, "model": MODEL_FILE}).encode()
            request = urllib.request.Request(base + "/v1/embeddings", data=payload,
                                             headers={"Content-Type":"application/json"})
            with opener.open(request, timeout=90) as response:
                vector = json.load(response)["data"][0]["embedding"]
            pairs.append({"text": text, "vector": vector})
    data = {"embedding_model": MODEL_FILE, "weight_sha256": EXPECTED_SHA,
            "pooling": "last", "instruction": None, "raw_sha256": digest(raw),
            "plan_sha256": digest(PLAN_PATH), "items": pairs}
    tmp = target.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",",":"), allow_nan=False)
    os.replace(tmp, target)


def norm(vector):
    length = math.hypot(*vector)
    if not length or not math.isfinite(length):
        raise ValueError("Invalid embedding norm")
    return [v/length for v in vector]


def soft_score(answer, anchors):
    cosine = [sum(a*b for a,b in zip(answer, ref, strict=True)) for ref in anchors]
    low = min(cosine)
    weights = [s-low for s in cosine]
    denominator = sum(weights)
    if denominator <= 1e-12:
        raise ValueError("Indistinguishable anchor vectors")
    return [w/denominator for w in weights]


def expectation(pmf):
    return sum(i*p for i,p in enumerate(pmf,1))


def column_means(rows):
    return [statistics.fmean(col) for col in zip(*rows, strict=True)]


def summarize(trials, embed):
    vectors = {row["text"]:norm(row["vector"]) for row in embed["items"]}
    anchors = [[vectors[text] for text in group] for group in PLAN["anchor_sets"]]
    per_trial = []
    for (profile, repeat), row in trials.items():
        by_set = [soft_score(vectors[row["free"]], refs) for refs in anchors]
        ssr = column_means(by_set)
        per_trial.append({"profile":profile, "repeat":repeat, "dlr":int(row["dlr"]),
                          "flr":int(row["flr"]), "ssr":ssr, "ssr_mean":expectation(ssr),
                          "ssr_by_anchor_set":by_set})
    def summarize_hard(mode):
        counts = Counter(t[mode] for t in per_trial)
        histogram = [counts[i] for i in range(1,6)]
        pmf = [c/len(per_trial) for c in histogram]
        return {"counts":histogram, "pmf":pmf, "mean":expectation(pmf)}
    by_set = [column_means([r["ssr_by_anchor_set"][j] for r in per_trial])
              for j in range(len(anchors))]
    ssr = column_means([r["ssr"] for r in per_trial])
    return {"independent_human_respondents":0, "constructed_profiles":len(PLAN["profiles"]),
            "repeats_per_profile":PLAN["replicates_per_profile"], "concepts":1,
            "trials":len(per_trial), "ordered_scale":[1,2,3,4,5],
            "dlr":summarize_hard("dlr"), "flr":summarize_hard("flr"),
            "ssr":{"pmf":ssr, "mean":expectation(ssr),
                   "mean_by_anchor_set":[expectation(pmf) for pmf in by_set]},
            "human_comparison":{"K":None,"R":None,"rho":None}, "per_trial":per_trial}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE/"observed")
    p.add_argument("--embed", action="store_true", help="Recompute local embeddings before scoring")
    p.add_argument("--model", type=Path, help="GGUF file matching the recorded weight hash")
    p.add_argument("--server", type=Path, help="Path to a compatible llama-server binary")
    args = p.parse_args()
    if args.embed and (args.server is None or args.model is None):
        p.error("--embed requires both --model and --server")
    trials = collect(args.out)
    texts = list(dict.fromkeys([t for s in PLAN["anchor_sets"] for t in s]+
                               [r["free"] for r in trials.values()]))
    raw = args.out / "raw.jsonl"
    vector_path = args.out / "embeddings.json.gz"
    if args.embed:
        create_embeddings(texts, raw, vector_path, args.server, args.model)
    with gzip.open(vector_path,"rt",encoding="utf-8") as f:
        embed = json.load(f)
    if (embed["weight_sha256"] != EXPECTED_SHA or embed["raw_sha256"] != digest(raw)
            or embed["plan_sha256"] != digest(PLAN_PATH)
            or [r["text"] for r in embed["items"]] != texts):
        raise ValueError("Embedding evidence does not match trial inputs")
    summary = summarize(trials,embed)
    snapshot = args.out/"summary.json"
    tmp = snapshot.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    os.replace(tmp,snapshot)
    print(json.dumps({k:v for k,v in summary.items() if k!="per_trial"},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
