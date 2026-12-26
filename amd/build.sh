#!/usr/bin/env bash
# amd/build.sh - builds build-amd/strata-nemochonk for the RX 7900 XTX (gfx1100). Downloads nothing, installs nothing.
# Needs ROCm 7.2 (hip-dev, hipblas-dev and its llvm), cmake 3.24 or newer and ninja.
# Env: ROCM_PATH (/opt/rocm)  ARCH (gfx1100)  BUILD (build-amd)  JOBS (all cores)
set -euo pipefail
cd "$(dirname "$0")/.."
R=${ROCM_PATH:-/opt/rocm} B=${BUILD:-build-amd} L=${BUILD:-build-amd}.log
for t in cmake ninja; do command -v $t >/dev/null || { echo "$t is missing"; exit 1; }; done
[ -x "$R/llvm/bin/clang++" ] || { echo "no ROCm compiler in $R/llvm/bin: set ROCM_PATH"; exit 1; }
F="--rocm-path=$R"; if [ -d "$R/amdgcn/bitcode" ]; then F+=" --rocm-device-lib-path=$R/amdgcn/bitcode"; fi
echo "configuring ..."
cmake -G Ninja -S engine/src/nemochonk/hip -B "$B" -DCMAKE_BUILD_TYPE=Release -DNC_HIP_ARCH="${ARCH:-gfx1100}" \
  -DCMAKE_C_COMPILER="$R/llvm/bin/clang" -DCMAKE_CXX_COMPILER="$R/llvm/bin/clang++" -DCMAKE_HIP_COMPILER="$R/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$R" -DCMAKE_PREFIX_PATH="$R" "-DCMAKE_HIP_FLAGS=$F" > "$L" 2>&1 || { tail -30 "$L"; exit 1; }
echo "compiling, a few minutes (log: $L) ..."
nice cmake --build "$B" --target ncx -j "${JOBS:-$(nproc)}" >> "$L" 2>&1 || { grep -m5 -A6 'error:' "$L" || tail -30 "$L"; exit 1; }
echo "ready: $PWD/$B/strata-nemochonk"
