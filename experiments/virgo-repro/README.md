# Virgo 原版 Kernel 复现

运行结果、固定版本及验证范围见[复现记录](results.md)。 使用作者发布的 [Virgo artifact](https://zenodo.org/records/14835069) 运行原版 GEMM 和 FlashAttention，检查现有工具链是否能支持后续 Allegro-Lite 基线开发。

| Kernel | 正确性判据 |
| --- | --- |
| GEMM | 使用 artifact 自带用例，记录矩阵形状、输入精度和累加精度，按用例的校验规则比较输出矩阵与参考结果。 |
| FlashAttention | 使用 artifact 自带用例，记录序列长度、head 维度和数值精度，按用例的校验规则比较最终 attention 输出与参考结果。 |

每次运行记录 artifact 版本和文件校验和、实际命令、硬件配置、执行平台及所用工具版本。分别保存两个 Kernel 的校验结果、比较方法和误差容限。RTL 仿真在 RTX 5080 主机上执行。若完成 FPGA 实现，另记目标板卡、资源报告、布局布线后的时序结果和板上校验结果。

两个 Kernel 都通过校验后，结合工具链与 FPGA 实现条件决定是否扩展 Virgo。若某个用例受阻，记录最后成功的步骤和首个失败日志，作为评估 Vortex 路线的依据。

## 复现命令

在 Linux 运行目录先校验并解包。将 `repro` 设为本仓库的脚本目录，Python 环境需提供 NumPy、pandas 和 Matplotlib。

```bash
echo 'fae642d495ff47779d87c83607511a33  virgo-artifact-full.tar.gz' | md5sum -c - &&
    tar xzf virgo-artifact-full.tar.gz
artifact="$PWD/virgo-artifact-full"
repro=/path/to/Andante/experiments/virgo-repro
mkdir figure-replay
cp "$artifact"/scripts/{*.ipynb,*.csv,run_plots.py} figure-replay/
(cd figure-replay && python3 "$repro/replay-figures.py")
bash "$repro/build-small-kernels.sh" "$artifact" "$PWD/small-kernels"
```

在 5080 上加载 Chipyard 构建环境，将 `RISCV` 指向包含 Spike/FESVR 头文件和静态库的工具链前缀。使用 JDK、firtool、dtc、jq 和 Verilator 的版本见复现记录。

```bash
bash "$repro/build-simulator.sh" "$artifact" VirgoHopperConfig
```

运行启动用例和原版 Kernel 时，在同一 shell 中设置足够的主线程栈。下例的 `small-kernels` 是上一步的输出目录。DRAMSim2 使用 artifact 的内存配置。

```bash
ulimit -s unlimited
rvcc="$artifact/toolchain/vortex-toolchain-prebuilt/riscv-gnu-toolchain/bin/riscv32-unknown-elf-gcc"
"$rvcc" -nostdlib -march=rv32imaf -mabi=ilp32f -Wl,-n,-Ttext=0x80000000,--no-relax \
    "$repro/smoke.S" -o smoke.elf
simdir="$artifact/chipyard/sims/verilator"
ini="$artifact/chipyard/generators/testchipip/src/main/resources/dramsim2_ini"
gemm="$PWD/small-kernels/gemm/kernels/sgemm_gemmini_dma"
flash="$PWD/small-kernels/flash/kernels/flash_attention"
"$simdir/simulator-chipyard.harness-VirgoHopperConfig" +permissive +max-cycles=30000 \
    "+loadmem=$PWD/smoke.elf" +permissive-off "$PWD/smoke.elf" </dev/null > smoke.log 2>&1
run_kernel() {
    local config=$1 elf=$2
    shift 2
    "$simdir/simulator-chipyard.harness-$config" +permissive +dramsim \
        "+dramsim_ini_dir=$ini" +max-cycles=1200000 "+loadmem=$elf" +permissive-off "$@" "$elf" </dev/null
}
run_kernel VirgoHopperConfig "$gemm/kernel.radiance.elf" > gemm.log 2>&1
grep -E 'instr=(0xbe90a013|0xe0d0a013)' gemm.log > gemm-markers.log
python3 "$artifact/chipyard/sims/vcs/scripts/runtime_fast.py" gemm-markers.log
```

FlashAttention 使用自己的 FP32 配置。在相同运行目录继续执行：

```bash
bash "$repro/build-simulator.sh" "$artifact" VirgoFlashConfig
run_kernel VirgoFlashConfig "$flash/kernel.radiance.elf" > flash.log 2>&1
```

数值读回使用单独链接的 ELF。GEMM 读回完整的 FP16 输出矩阵；FlashAttention 打开作者的调试写出路径，读回第一个 64×64 tile 的 FP32 PV 中间结果。两个诊断程序在结束标记之后通过 FESVR 通知主机，读回过程与性能计时分开。

```bash
# 此脚本还会把归档中的旧 Verilator 加入 PATH。仅在编译 Kernel 的子 shell 中加载。
(source "$artifact/virgo-kernels/scripts/toolchain_env.sh" &&
    python3 "$repro/build-readback.py" "$gemm" &&
    python3 "$repro/build-readback.py" "$flash")
run_kernel VirgoHopperConfig "$gemm-readback/kernel.radiance.elf" \
    "+signature=$PWD/C.hex" +signature-granularity=2 > check-gemm.log 2>&1
run_kernel VirgoFlashConfig "$flash-readback/kernel.radiance.elf" \
    "+signature=$PWD/O.hex" +signature-granularity=4 > check-flash.log 2>&1
```

```bash
python3 "$repro/compare-signature.py" gemm C.hex "$gemm/ref128.bin"
python3 "$repro/compare-signature.py" flash-pv O.hex "$flash/O_after_PV.bin"
```

在本次复现使用的 5080 主机上，可先执行 `source ~/virgo-runs/repro-20261130-a/env-rtl.sh` 加载宿主构建工具。首次构建需要为每个配置编译完整的 C++ 仿真器；之后同配置的不同 ELF 可以直接复用。

要比较论文表 3 的第一个数据点，可用同一仿真器运行另一组输入，核对 256³ GEMM 的标记区间和 MAC 利用率。

```bash
bash "$repro/build-small-kernels.sh" "$artifact" "$PWD/table3" 256
run_kernel VirgoHopperConfig "$PWD/table3/gemm/kernels/sgemm_gemmini_dma/kernel.radiance.elf" > gemm256.log 2>&1
grep -E 'instr=(0xbe90a013|0xe0d0a013)' gemm256.log > gemm256-markers.log
python3 "$artifact/chipyard/sims/vcs/scripts/runtime_fast.py" gemm256-markers.log
```

定位 FlashAttention 中间值时，可在 `build-readback.py` 后加参数 `--flash-triage`，运行生成的 `flash_attention-triage/kernel.radiance.elf`，指定 4 字节 signature 粒度。返回的 48 个 FP32 值按 QK、P、PV 排列，每组为第 0 行的前 16 列，分别对应 `S_expected.bin`、`P_expected.bin`、`O_after_PV.bin`。
