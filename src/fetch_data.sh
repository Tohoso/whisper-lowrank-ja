#!/bin/zsh
# FLEURS (google/fleurs、CC-BY-4.0) の日本語 (ja_jp) の validation と test を、Hugging Face の parquet の写しから取る
set -e
cd "$(dirname $0)/.."
mkdir -p data_cache/fleurs_ja
for s in validation test; do
  [ -f data_cache/fleurs_ja/$s.parquet ] || curl -fL -o data_cache/fleurs_ja/$s.parquet "https://huggingface.co/api/datasets/google/fleurs/parquet/ja_jp/$s/0.parquet"
done
ls -la data_cache/fleurs_ja
