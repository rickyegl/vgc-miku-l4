#!/usr/bin/env bash
# Clone the pinned references into vendor/ (see vendor/README.md).
set -euo pipefail
cd "$(dirname "$0")"
fetch() {  # dir url commit
  if [ ! -d "$1/.git" ]; then git clone --filter=blob:none "$2" "$1"; fi
  git -C "$1" fetch --depth 1 origin "$3" 2>/dev/null || git -C "$1" fetch origin
  git -C "$1" checkout -q "$3"
}
fetch pikapro-engine   https://github.com/spedr/pikapro-engine.git      bd86e0728a719207e564e6a3e05baf08c35d5f27
fetch pokemon-showdown https://github.com/smogon/pokemon-showdown.git   7aa073fb2e466ad984fa24619312f87e42543a46
fetch pokemon-vgc-ai   https://github.com/Nolelle/pokemon-vgc-ai.git    902bcf1558d1f4cfb2751d6185382c9cd86b230c
fetch openVGCengine    https://github.com/HibikiDev/openVGCengine.git   8775ca8aeea3bb442d49e82951b78596f8fd937c
echo "vendor ready"
