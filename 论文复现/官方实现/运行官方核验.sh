#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d "${TMPDIR:-/tmp}/colgate-official-ssr.XXXXXXXX")"
trap 'rm -rf -- "$work"' EXIT

source_rev=86dcd2597c7824e4fd6546b884c5500c43a4b022
model_rev=1110a243fdf4706b3f48f1d95db1a4f5529b4d41
model=all-MiniLM-L6-v2
cd "$work"
mkdir -p source "$model/1_Pooling"
curl --fail --silent --show-error --location --retry 2 --max-time 120 \
  "https://codeload.github.com/pymc-labs/semantic-similarity-rating/tar.gz/$source_rev" -o source.tar.gz
tar -xzf source.tar.gz --strip-components 1 -C source

uv venv "$work/venv" --python 3.12.13
py="$work/venv/bin/python"
uv pip install --python "$py" -c "$here/依赖版本.txt" "$work/source[test]"
for file in model.safetensors config.json config_sentence_transformers.json modules.json \
  tokenizer.json tokenizer_config.json sentence_bert_config.json special_tokens_map.json \
  vocab.txt 1_Pooling/config.json; do
  curl --fail --silent --show-error --location --retry 2 --max-time 180 \
    "https://huggingface.co/sentence-transformers/$model/resolve/$model_rev/$file" \
    -o "$model/$file"
done
"$py" - "$model/model.safetensors" <<'PY'
import hashlib
import sys

expected = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
with open(sys.argv[1], "rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
        sys.exit("模型权重 SHA-256 校验失败")
PY
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
"$py" -m pytest -q "$work/source/tests"
"$py" "$here/同向量交叉核验.py" "$work/$model"
