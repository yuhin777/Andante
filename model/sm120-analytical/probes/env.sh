# Source from the isolated run directory containing env/, fi/ and shared-baseline/.
source env/bin/activate
export CUDA_HOME="$PWD/env/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD/fi:$PWD/shared-baseline"
export FLASHINFER_WORKSPACE_BASE="$PWD/cache"
export TRITON_CACHE_DIR="$PWD/cache/triton"
export MAX_JOBS=6
export OMP_NUM_THREADS=4
export TMPDIR="$PWD/tmp"
