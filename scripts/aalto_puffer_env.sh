#!/usr/bin/env bash
# Source on an Aalto classroom GPU host (inside an `aalto push` mirror) before ./build.sh:
#
#   aalto on whitespace '. scripts/aalto_puffer_env.sh && bash build.sh quadrotor --float'
#
# The hosts have the driver and CUDA 13.0 in /usr/local/cuda, but no system NCCL, libomp5, ccache or
# libnvidia-ml.so link, all of which PufferLib 5.0's build.sh expects. This sets up user-level stand-ins
# under the mirror's .cache (removed by `aalto clean`), then exports the variables build.sh reads.
# Safe to source repeatedly; only the first run on a host installs the NCCL wheel.

root="${AALTO_MIRROR:-$PWD}/.cache/puffer"
mkdir -p "$root/bin" "$root/lib"

# build.sh always runs "ccache nvcc"; a pass-through shim is enough.
if ! command -v ccache >/dev/null 2>&1 && [ ! -x "$root/bin/ccache" ]; then
    printf '#!/bin/sh\nexec "$@"\n' > "$root/bin/ccache"
    chmod +x "$root/bin/ccache"
fi

# build.sh links -lomp5 (LLVM OpenMP) on Linux, but nvcc's host compiler is gcc with -fopenmp,
# so GNU libgomp provides the same omp_* symbols.
ln -sf /usr/lib/x86_64-linux-gnu/libgomp.so.1 "$root/lib/libomp5.so"
# Only the versioned driver library is installed; the linker needs the plain name.
ln -sf /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1 "$root/lib/libnvidia-ml.so"

# NCCL from the pip wheel. build.sh finds its include/lib dirs via `python -c "import nvidia.nccl"`.
venv="${AALTO_MIRROR:-$PWD}/.venv"
if [ ! -x "$venv/bin/python" ]; then
    uv venv -q "$venv"
fi
if ! "$venv/bin/python" -c "import nvidia.nccl" 2>/dev/null; then
    uv pip install -q --python "$venv/bin/python" nvidia-nccl-cu13
fi
nccl_lib="$("$venv/bin/python" -c 'import nvidia.nccl, os; print(os.path.join(nvidia.nccl.__path__[0], "lib"))')"
ln -sf "$nccl_lib/libnccl.so.2" "$root/lib/libnccl.so"

export CUDA_HOME=/usr/local/cuda
export PATH="$root/bin:$venv/bin:$CUDA_HOME/bin:$PATH"
export NVCC_EXTRA="-L$root/lib -Xlinker -rpath -Xlinker $nccl_lib"
export LD_LIBRARY_PATH="$nccl_lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
