#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Auto-detect clang++ & wasm-ld (Homebrew llvm@21 / lld@21 or system PATH)
CLANGXX="${CLANGXX:-$(command -v /opt/homebrew/opt/llvm@21/bin/clang++ || command -v /opt/homebrew/opt/llvm/bin/clang++ || command -v clang++)}"
WASMLD="${WASMLD:-$(command -v /opt/homebrew/opt/lld@21/bin/wasm-ld || command -v /opt/homebrew/opt/lld/bin/wasm-ld || command -v wasm-ld)}"

echo "Using CLANGXX=$CLANGXX"
echo "Using WASMLD=$WASMLD"

"$CLANGXX" \
  --target=wasm32 \
  -std=c++17 \
  -O3 \
  -flto \
  -nostdlib \
  -nostdinc++ \
  -fno-builtin \
  -fno-exceptions \
  -fno-rtti \
  -fno-threadsafe-statics \
  -fvisibility=hidden \
  -I"$DIR/freestanding_inc" \
  -c "$DIR/sankuai_wasm.cpp" \
  -o "$DIR/sankuai_wasm.o"

"$WASMLD" \
  --no-entry \
  --export-dynamic \
  --gc-sections \
  --strip-all \
  --initial-memory=2097152 \
  --max-memory=4194304 \
  "$DIR/sankuai_wasm.o" \
  -o "$DIR/sankuai_mouse.wasm"

rm -f "$DIR/sankuai_wasm.o"
ls -lh "$DIR/sankuai_mouse.wasm"
