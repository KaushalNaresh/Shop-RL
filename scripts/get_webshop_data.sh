#!/usr/bin/env bash
# Download WebShop's small catalog (1,000 products) and check it.
# The original Google Drive links in princeton-nlp/WebShop are dead (404). These files come from
# a Hugging Face mirror; three independent mirrors had byte-identical copies (same SHA-256).
set -euo pipefail
DEST="${1:-third_party/webshop_data}"
BASE="https://huggingface.co/datasets/DJ-Research/WebShopData/resolve/main"
mkdir -p "$DEST"
check() { echo "$2  $DEST/$1" | shasum -a 256 -c - >/dev/null || { echo "checksum mismatch: $1"; exit 1; }; }
fetch() {
  [ -f "$DEST/$1" ] || curl -sfL -o "$DEST/$1" "$BASE/$1"
  check "$1" "$2"
  echo "ok  $1"
}
fetch items_shuffle_1000.json 30a4765c3a327af72d9a9a95a6b2486d516f0fa1d3ecd83681901ce82a21b269
fetch items_ins_v2_1000.json  f88a36314a397b53b3d9c3fa5878e5f7b26d35019a51ec83fbedeca61a948f6f
