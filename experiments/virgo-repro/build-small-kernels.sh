#!/usr/bin/env bash
# Usage: build-small-kernels.sh /path/to/virgo-artifact-full /fresh/output [128|256]
set -eo pipefail
artifact=$(realpath "$1")
mkdir -p "$2"
out=$(realpath "$2")
gemm_size=${3:-128}
case "$gemm_size" in
    128|256) ;;
    *) echo "Expected GEMM size 128 or 256" >&2; exit 2 ;;
esac
source "$artifact/virgo-kernels/scripts/toolchain_env.sh"
set -u
for which in gemm flash; do
    if [[ $which == gemm ]]; then
        branch=ae-hopper
        kernel=sgemm_gemmini_dma
    else
        branch=ae-flash-virgo
        kernel=flash_attention
    fi
    git -C "$artifact/virgo-kernels" worktree add --detach "$out/$which" "$branch"
    make -C "$out/$which/lib"
    cd "$out/$which/kernels/$kernel"
    if [[ $which == gemm ]]; then
        python3 generate_operands.py
        cp "args/$gemm_size" args.bin
        for op in a b; do
            cp "input.$op.rand01.fp16.m${gemm_size}n${gemm_size}k${gemm_size}.row.bin" "input.$op.bin"
        done
        touch input.c.bin
    else
        python3 flash_attn.py 64 64 64
        cp input.a.row.bin input.a.bin
        ln -sfn args.seq64.headdim64.bin args.bin
    fi
    /usr/bin/time -f 'kernel compile: %e s' make kernel.radiance.elf
    # Upstream ignores objcopy update errors. Check the loadable payloads.
    objcopy="$TOOLDIR/riscv-gnu-toolchain/bin/riscv32-unknown-elf-objcopy"
    for section in args operand.a operand.b operand.c; do
        input="${section/operand/input}.bin"
        "$objcopy" --dump-section ".$section=$out/section.bin" kernel.radiance.elf "$out/verify.elf"
        cmp "$input" "$out/section.bin"
    done
    sha256sum kernel.radiance.elf
done
