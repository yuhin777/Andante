# OpenBPU4 attention kernels

Build from the repository root with Bash and GNU RISC-V bare-metal tools.
`CROSS_COMPILE` defaults to `riscv64-unknown-elf-`. The assembly and linker
inputs are self-contained under this directory. No Git metadata, simulator,
input fixture or experiment archive is required. The freestanding build
disables PIE for both assembly and linking and requests static linking.
This prevents toolchains with default PIE from inserting dynamic sections
in the padded IRAM image. Compare `code.bin` and `main.bin` when checking
identity. GCC may record random temporary object names in ELF symbols.

```sh
out=$(mktemp -d)
openbpu4/kernels/csa/assemble.sh "$out/csa" 24576 2
openbpu4/kernels/dots3/assemble.sh "$out/dots3"
```

The CSA arguments are original history and M8 batch count.
Use `24576 2` or `24576 4` for the H16 and H32 diagnostics and
`90112 8` for H64. The dots3 BF16 program uses a history of 14,336,
Top-2,048 and one M8 batch. Each workload has its own layout,
[CSA](csa/layout.h) or [dots3](dots3/layout.h), shared with its host.

Both scripts use the [shared builder](common/build-images.sh) to link
seven 32 KiB images with [kernel.ld](common/kernel.ld).
The two Native images use the [producer](common/producer.S) and
[selector](common/topk.S). The two scan images issue Folded descriptors
from [scan.S](common/scan.S). Two attention images and one mixed image
complete the set. Every consumer in a build must have byte-identical
`.attention` contents. The assembler saves the ELF, disassembly, symbol
table, padded `code.bin` and each applicable `main.bin` in the image directory.

## Program checks

```sh
checks=openbpu4/test/kernel
python3 -B "$checks/kernel_contract.py" "$out/csa" "$out/dots3"
python3 -B "$checks/check_issuer.py" "$out/csa" 2
python3 -B "$checks/check_commands.py" "$out/dots3"
CSA_SCHEDULE=combined openbpu4/kernels/csa/assemble.sh "$out/overlap" 24576 2
python3 -B "$checks/check_schedule.py" "$out/overlap" 2
```

`CSA_SCHEDULE=reference` is the default. Use the ordinary issuer check for
`exp8` and `map`, and the split-schedule check for `overlap` and `combined`.
`CSA_SCORES=smem` selects resident Native scores for 24 Ki H16/H32.
`CSA_HISTOGRAM=unroll4` requires those resident scores. Other profiles
retain DDR scores and the scalar histogram.

These checks inspect linked instructions and command order. Use the
[simulation host](../sim/README.md) for dynamic checks against
the numerical oracle.
