#!/usr/bin/env bash
# Package the Blender host binding as an installable extension zip.
# Usage: scripts/package_extension.sh [output-dir]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/dist}"
mkdir -p "$OUT"

export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release --manifest-path "$ROOT/Cargo.toml"
"$ROOT/target/release/arp-clone" gen-data "$ROOT/blender/arp_host/data"

if command -v blender >/dev/null 2>&1; then
  blender --command extension build \
    --source-dir "$ROOT/blender/arp_host" \
    --output-filepath "$OUT/arp_host.zip"
else
  (cd "$ROOT/blender" && zip -r "$OUT/arp_host.zip" arp_host \
    -x "*/__pycache__/*" "*/__pycache__")
  echo "blender not on PATH; created plain zip at $OUT/arp_host.zip" >&2
fi
echo "package written to $OUT/arp_host.zip"
