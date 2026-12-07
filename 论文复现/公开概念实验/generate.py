# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Collect new responses from a user-configured, OpenAI-compatible HTTPS endpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import urllib.error
import urllib.request
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "experiment.json").read_text())
PLAN_ID = hashlib.sha256((HERE / "experiment.json").read_bytes()).hexdigest()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def make_request(endpoint, key, profile_id, repeat, mode, answer, retry):
    if mode == "flr":
        system = PLAN["rater_system"]
        prompt = PLAN["rater_question"].format(answer=answer)
        settings = PLAN["followup"]
    else:
        system = PLAN["persona_system"].format(profile=PLAN["profiles"][profile_id])
        question = PLAN["free_question" if mode == "free" else "direct_question"]
        prompt = PLAN["stimulus"] + "\n\n" + question
        settings = PLAN["generation"]
    settings = dict(settings)
    if retry:
        settings["max_tokens"] = 1536
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    payload = {"model": PLAN["model"], "messages": messages, **settings}
    request = urllib.request.Request(endpoint, data=json.dumps(payload).encode(), headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + key})
    try:
        with urllib.request.build_opener(NoRedirect()).open(request, timeout=150) as res:
            result = json.load(res)
    except urllib.error.HTTPError as exc:
        # Never print headers or error bodies from a relay.
        raise RuntimeError(f"HTTP {exc.code}; no automatic retry") from None
    except (OSError, TimeoutError, ValueError):
        raise RuntimeError("transport_or_response_error") from None
    choice = result["choices"][0]
    content = choice["message"].get("content")
    record = {"plan_sha256": PLAN_ID, "profile": profile_id, "repeat": repeat, "mode": mode,
              "requested_model": PLAN["model"], "response_model": result.get("model"),
              "finish_reason": choice.get("finish_reason"),
              "settings": settings, "messages": messages, "answer": content}
    return record


def validate(record):
    if record["plan_sha256"] != PLAN_ID:
        raise ValueError("Checkpoint belongs to a different experiment.json")
    content = record["answer"]
    if record["finish_reason"] != "stop" or not isinstance(content, str) or not content.strip():
        raise ValueError("Incomplete answer")
    if record["mode"] != "free" and not re.fullmatch(r"[1-5]", content.strip()):
        raise ValueError("Non-integer rating")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "rerun")
    parser.add_argument("--probe", action="store_true", help="Only P01/free/rep1")
    parser.add_argument("--retry-incomplete", action="store_true",
                        help="Retry incomplete records only once with a larger output allowance")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    log = args.out / "raw.jsonl"
    seen = {}
    incomplete = set()
    if log.exists():
        for line in log.read_text().splitlines():
            rec = json.loads(line)
            uid = (rec["profile"], rec["repeat"], rec["mode"])
            if uid in seen:
                raise ValueError("Duplicate trial in checkpoint")
            if rec["plan_sha256"] != PLAN_ID:
                raise ValueError("Checkpoint belongs to another plan")
            if rec["finish_reason"] == "length" and not rec["answer"] and args.retry_incomplete:
                if uid in incomplete:
                    raise ValueError("Retry also failed; inspect the log")
                incomplete.add(uid)
                continue
            validate(rec)
            seen[uid] = rec
    trials = [(p, i) for p in PLAN["profiles"] for i in range(1, PLAN["replicates_per_profile"]+1)]
    for modes in (("free", "dlr"), ("flr",)):
        pending = [(p, i, m) for p,i in trials for m in modes if (p,i,m) not in seen]
        if args.probe:
            pending = [t for t in pending if t == ("P01", 1, "free")]
        if not pending:
            continue
        endpoint = os.environ.get("COLGATE_CHAT_ENDPOINT", "")
        url = urlsplit(endpoint)
        if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
            parser.error("Set COLGATE_CHAT_ENDPOINT to the full HTTPS chat-completions URL without credentials")
        key_file = os.environ.get("COLGATE_RELAY_KEY_FILE")
        if not key_file:
            parser.error("Set COLGATE_RELAY_KEY_FILE to the path of your API key file")
        key = Path(key_file).read_text().strip()
        if not key:
            parser.error("Empty API key file")
        failures = []
        with log.open("a", encoding="utf-8") as out, ThreadPoolExecutor(args.workers) as pool:
            futures = {}
            for p,i,m in pending:
                answer = seen[(p,i,"free")]["answer"] if m == "flr" else None
                futures[pool.submit(make_request, endpoint, key, p, i, m, answer,(p,i,m) in incomplete)] = (p,i,m)
            for future in as_completed(futures):
                try:
                    rec = future.result()
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out.flush()
                    validate(rec)
                    seen[futures[future]] = rec
                except Exception as exc:
                    failures.append((futures[future], str(exc)))
                    with (args.out / "failures.jsonl").open("a") as f:
                        f.write(json.dumps({"trial":futures[future],"error":str(exc)})+"\n")
            if failures:
                sys.exit(f"Stopped after current batch: {failures}")
    print(f"Completed {len(seen)} validated responses")


if __name__ == "__main__":
    main()
