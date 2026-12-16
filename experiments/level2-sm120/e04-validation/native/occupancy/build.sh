#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
NVCC="${NVCC:-$CUDA_HOME/bin/nvcc}"
ARCH="${ARCH:-sm_120a}"
OUT_DIR="${OUT_DIR:?Set OUT_DIR to a scratch build directory}"
OUT_BIN="${OUT_BIN:-$OUT_DIR/probe}"

mkdir -p "$OUT_DIR"

REG_CAPS=(24 26 28 32 34 36 40 42 48 50 56 64 66 72 80 96 112 128 144 168 192 255)
COMMON_FLAGS=(-std=c++17 -O3 -arch="$ARCH" -Xcompiler -Wall)

OBJS=()
for R in "${REG_CAPS[@]}"; do
    OBJ="$OUT_DIR/rc_${R}.o"
    echo "[build] $NVCC ${COMMON_FLAGS[*]} -maxrregcount=$R -DREG_VARIANT_ONLY -DREG_VARIANT_KERNEL=k_reg_variant_${R} -DREG_VARIANT_FN=get_kernel_rc${R} -c $SCRIPT_DIR/probe.cu -o $OBJ"
    "$NVCC" "${COMMON_FLAGS[@]}" -maxrregcount="$R" \
        -DREG_VARIANT_ONLY -DREG_VARIANT_KERNEL="k_reg_variant_${R}" \
        -DREG_VARIANT_FN="get_kernel_rc${R}" \
        -c "$SCRIPT_DIR/probe.cu" -o "$OBJ"
    OBJS+=("$OBJ")
done

MAIN_OBJ="$OUT_DIR/probe_main.o"
echo "[build] $NVCC ${COMMON_FLAGS[*]} -DWITH_REG_VARIANTS -c $SCRIPT_DIR/probe.cu -o $MAIN_OBJ"
"$NVCC" "${COMMON_FLAGS[@]}" -DWITH_REG_VARIANTS -c "$SCRIPT_DIR/probe.cu" -o "$MAIN_OBJ"

echo "[link] $NVCC -arch=$ARCH $MAIN_OBJ ${OBJS[*]} -o $OUT_BIN"
"$NVCC" -arch="$ARCH" "$MAIN_OBJ" "${OBJS[@]}" -o "$OUT_BIN"
echo "[ok] Built $OUT_BIN"
