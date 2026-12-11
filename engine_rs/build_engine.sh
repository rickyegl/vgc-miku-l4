#!/usr/bin/env bash
# Build the pikapro wheel with the vgc-tokens observation.
#   engine_rs/build_engine.sh [build-dir]
# Needs Rust (rustup) and Python with maturin. The wheel lands in engine_rs/dist/.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BUILD="${1:-$HERE/.build}"
URL="$(sed -n 1p "$HERE/PIKAPRO_PIN")"
REV="$(sed -n 2p "$HERE/PIKAPRO_PIN")"
mkdir -p "$BUILD"
if [ ! -d "$BUILD/pikapro-engine/.git" ]; then
  git clone --filter=blob:none "$URL" "$BUILD/pikapro-engine"
fi
git -C "$BUILD/pikapro-engine" fetch --depth 1 origin "$REV" 2>/dev/null || true
git -C "$BUILD/pikapro-engine" checkout -q --force "$REV"
git -C "$BUILD/pikapro-engine" clean -fdq crates/vgc-tokens || true
python3 "$HERE/patch_pikapro.py" "$BUILD/pikapro-engine" "$HERE/vgc-tokens"
cd "$BUILD/pikapro-engine/crates/pikapro-py"
python3 -m maturin build --out "$HERE/dist" ${MATURIN_ARGS:-}
ls -l "$HERE/dist"
