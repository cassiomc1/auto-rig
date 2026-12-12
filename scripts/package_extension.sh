#!/usr/bin/env bash
# Package the Blender host binding as an installable extension zip.
# Usage: scripts/package_extension.sh [output-dir]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/dist}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
stage="$(mktemp -d "$OUT/.arp-package.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
host="$stage/arp_host"
mkdir -p "$host/data"
cp "$ROOT/blender/arp_host/"*.py "$ROOT/blender/arp_host/blender_manifest.toml" "$host/"
# The hand-authored R15 remap is not part of gen-data.
cp "$ROOT/blender/arp_host/data/remap_blocky_r15.json" "$host/data/"

export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release --locked --manifest-path "$ROOT/Cargo.toml"
"$ROOT/target/release/arp-clone" gen-data "$host/data"

if command -v blender >/dev/null 2>&1; then
  blender --command extension build \
    --source-dir "$host" \
    --output-filepath "$stage/arp_host.zip"
  blender --command extension validate "$stage/arp_host.zip"
else
  # Blender expects the manifest at the root of the archive.
  (cd "$host" && zip -qr "$stage/arp_host.zip" .)
fi
mv -f "$stage/arp_host.zip" "$OUT/arp_host.zip"
echo "package written to $OUT/arp_host.zip"
