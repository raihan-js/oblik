#!/usr/bin/env bash
# Reproduce the Oblik llama.cpp port and build the local-run binaries.
#
# The port adds an "oblik" model arch to llama.cpp so the shipped HF checkpoint
# (raihan-js/oblik) can run locally via llama-cli / llama-server, and can be
# quantized with llama-quantize.
#
# Usage:
#   ./apply.sh [LLAMA_CPP_DIR]
#
#   LLAMA_CPP_DIR  directory holding (or receiving) the llama.cpp clone.
#                  Defaults to ./llama.cpp next to this script.
#
# Base commit the patch was made against: 2836c22f36f803f83b7bf6804f52f3d8ace96562
# (upstream master as of 2027-01-01; same base as the oblik-support PR branch)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_COMMIT="2836c22f36f803f83b7bf6804f52f3d8ace96562"
DEST="${1:-$HERE/llama.cpp}"

if [ ! -d "$DEST/.git" ]; then
    echo "==> cloning llama.cpp into $DEST"
    git clone https://github.com/ggml-org/llama.cpp "$DEST"
fi

cd "$DEST"

# make sure the base commit is available (the clone may be shallow)
if ! git cat-file -e "$BASE_COMMIT^{commit}" 2>/dev/null; then
    echo "==> fetching base commit $BASE_COMMIT"
    git fetch --depth=1 origin "$BASE_COMMIT" || git fetch origin "$BASE_COMMIT"
fi

if [ "$(git rev-parse HEAD)" != "$BASE_COMMIT" ]; then
    echo "==> checking out base commit $BASE_COMMIT"
    git checkout -q "$BASE_COMMIT"
fi

echo "==> applying oblik-port.patch"
git apply --3way "$HERE/oblik-port.patch"

echo "==> copying new port files"
mkdir -p src/models conversion
cp "$HERE/src/models/oblik.cpp" src/models/oblik.cpp
cp "$HERE/conversion/oblik.py"  conversion/oblik.py

echo "==> configuring + building (CPU-only; add -DGGML_CUDA=ON for GPU)"
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DLLAMA_TOOLS=ON
cmake --build build -j"$(nproc)" --target llama-cli llama-quantize llama-server

cat <<'EOF'

Done. Binaries are in build/bin/.

Convert the HF checkpoint to GGUF, then quantize:
  python convert_hf_to_gguf.py /path/to/oblik --outtype f32 --outfile oblik-f32.gguf
  build/bin/llama-quantize oblik-f32.gguf oblik-q4_k_m.gguf Q4_K_M

Run locally:
  build/bin/llama-cli  -m oblik-q4_k_m.gguf -p "আমি বাংলায়" -n 64
  build/bin/llama-server -m oblik-q4_k_m.gguf --port 8080
EOF