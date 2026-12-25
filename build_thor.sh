#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd)"
CU135="${CU135:-/usr/local/cuda-13.5}"
NVCC_BIN="${CU135}/toolchain/x86_64-nvcc135u1/bin/nvcc"
CUOBJ_BIN="${CU135}/toolchain/x86_64-nvcc135u1/bin/cuobjdump"

make clean
make -j"$(nproc)" muse \
    CUDA_HOME="${CU135}/toolchain/x86_64-nvcc135u1" \
    CUOBJDUMP="${CUOBJ_BIN}" \
    CUDART_LIB="-lcudart" \
    GENCODE="-gencode arch=compute_110a,code=sm_110a" \
    NVCC="${NVCC_BIN} --cudart=shared -I${CU135}/include" \
    CXX="aarch64-linux-gnu-g++" \
    LINEINFO="-lineinfo" \
    RPATH_FLAGS="-Xlinker --disable-new-dtags -Xlinker '-rpath,\$\$ORIGIN/../cuda13/cublas/lib:\$\$ORIGIN/../cuda13/compat:\$\$ORIGIN/../cuda13/rt/lib'" \
    EXTRA_LIB="-L${CU135}/runtime/aarch64 -L${CU135}/compat/aarch64 -Xlinker --allow-shlib-undefined"

file build/pico-muse
sha256sum build/pico-muse
