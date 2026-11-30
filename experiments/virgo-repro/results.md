# Virgo 开源复现记录

运行 ID 为 `repro-20261130-a`。原始日志、生成的 PDF、ELF、RTL 和编译缓存在 RTX 5080 主机 ProArt 的 `~/virgo-runs/repro-20261130-a/`。所有 RTL 步骤在该主机的 CPU 上执行。

## 输入与工具

从发布包重新解压到本次运行目录。文件大小为 2,862,644,270 字节，MD5 为 `fae642d495ff47779d87c83607511a33`，与发布方记录一致。Chipyard、Radiance、Vortex 的提交分别为 `aeb45170`、`4a0b1c05`、`f1d0fac5`。Kernel 仓库入口为 `71f713b9`，GEMM 使用 `ae-hopper@0884ba6f`，FlashAttention 使用 `ae-flash-virgo@c2458557`。[Zenodo v1.0](https://zenodo.org/records/14835069)

工具链为归档中的 Vortex Clang 16.0.6（`5828d24a`）和 RV32 GNU 12.2.0。宿主为 Ubuntu 24.04.4 WSL2、G++ 13.3、Verilator 5.020。Chipyard 使用 Corretto OpenJDK 17.0.21.1、sbt 1.8.2、firtool 1.75.0、DTC 1.7.0 和 jq 1.7。FESVR 使用与 artifact 配套的 Spike 提交 `4d8651be`。

## 归档数据复算

从作者 notebook 中两次读取周期 CSV 后保存的 DataFrame 输出恢复周期表，配合归档自带的功耗与面积 CSV，运行原版 `run_plots.py`。后处理首次运行耗时 0.99 秒，成功生成图 8 至图 12。下表按作者 `utilization.sh` 的公式计算，利用率为 `100 × N³ / (256 × cycles)`。三个结果按论文精度舍入后的差值均为 0.0 个百分点。[论文表 3](https://people.eecs.berkeley.edu/~ysshao/assets/papers/virgo-asplos2025.pdf)

| Virgo FP16 GEMM | 归档周期 | 复算 MAC 利用率 | 论文 |
| --- | ---: | ---: | ---: |
| 256³ | 99,189 | 66.0718% | 66.1% |
| 512³ | 672,644 | 77.9444% | 77.9% |
| 1024³ | 4,848,144 | 86.5136% | 86.5% |

原版脚本还报告 1024³ GEMM 相对 Hopper-style 的 active SoC 能耗降低 32.5%，与论文一致。FlashAttention 相对 Ampere-style 的能耗降低 50.5%，脚本列出的论文值为 50.6%，差 −0.1 个百分点。上述周期和功耗均来自发布物。

## 小用例编译

| Kernel | 输入与配置 | 首次编译 | ELF SHA-256 |
| --- | --- | ---: | --- |
| GEMM | FP16，M=N=K=128，VirgoHopperConfig | 0.17 秒 | `d5060954304a68890de8dfaeebabd66ce1e5a512df3e088a5b16932af275944f` |
| FlashAttention | FP32，序列长度 64，head 维度 64，VirgoFlashConfig | 0.17 秒 | `6fb4a3692dfc5edefc9ed9e55baaef803f0ff47c9b58eec1f12fcaece7181158` |

两项均从源码生成 RV32 ELF，退出码为 0。计时只覆盖 Kernel 编译和链接，两个运行库分别耗时 0.30 和 0.23 秒。第二次在独立目录运行分支脚本，核对了参数段、每个输入段及两个 ELF 的哈希。GEMM 生成完整的 `ref128.bin`；FlashAttention 的 Python 脚本提供首块 `S_expected.bin`、`O_after_PV.bin` 等中间参考。归档的 Virgo FlashAttention Kernel 声明了全局输出指针 `gmem_O`，该变量在函数中没有后续引用。端到端输出校验需要另外建立结果读回。

## RTL 构建与启动

两套配置均由本次干净解包的 Chipyard 生成 RTL，并链接为 Verilator 仿真器。最小 RV32 程序从 DRAM 入口执行，向 `tohost` 写入成功码。两套配置均由 TestDriver 完成退出，VirgoHopperConfig 用时 3.82 秒，VirgoFlashConfig 用时 6.66 秒。该启动测试使用简单内存模型。

| 阶段 | 原始错误与处理 |
| --- | --- |
| 环境 | 首次 make 在 `java: command not found` 退出。补齐 JDK、DTC、jq、firtool 和 FESVR 开发文件后完成 elaboration；复用本机的 sbt 和 Maven 依赖缓存。 |
| Verilator 读入 | 原版文件表把 `fpnew_pkg` 列在使用者之后。调整 package 顺序，加入 FPnew 的 include 目录。5.020 随后在 `VX_cache_tags.sv`、`VX_cache_data.sv` 的字符串 unused 标记和 `VX_trace.vh` 的静态跟踪任务触发内部错误。移除两个诊断标记，将跟踪任务改为 automatic。 |
| 外部浮点单元 | FPnew 在同一数组的不同级使用连续赋值和时序赋值，5.020 报 BLKANDNBLK。兼容构建放宽此诊断，保留运行时断言。链接归档内的 Berkeley SoftFloat。Flash 配置所有 tile 的 `TENSOR_FP16` 为 0；将不可选的 FP16 generate 分支换成显式报错，避免 5.020 在 FP32 配置上检查不存在的 FP16 端口。 |
| 主机栈与复位 | 默认栈运行时收到 SIGSEGV。增大主线程栈后，首个时钟沿触发 FillBuffer 和 Vortex 断言，此时 TestDriver 仍在施加复位。将断言打印和启用条件与 TestDriver 复位释放对齐，复位后继续执行原断言。 |
| Boot ROM | 在 PC `0x10104`，ROM 读取旧核号 CSR `0xcc5`，`VX_csr_data` 报 invalid CSR read。两个单 cluster 配置中，核号 0–3 索引各自的 CLINT MSIP。将 ROM 中这条指令改为读取所选 Vortex 实现的 `CORE_ID`（`0xcc2`）。 |

## 原版 Kernel 的 RTL 执行

以下测量使用 400 MHz 目标时钟、Chipyard 的 DRAMSim2 参数和未加数值读回的原版 ELF。两个 Kernel 都执行到了结束标记并从归档的 Vortex wrapper 正常退出。统计区间沿用作者脚本，从第一个起始标记到最后一个结束标记。小用例的尺寸与论文性能表不同。

| Kernel | 起止标记时间（ns） | Kernel 周期 | 仿真墙钟 | 退出码 |
| --- | --- | ---: | ---: | ---: |
| FP16 GEMM 128³ | 66,053 → 108,158 | 16,842 | 304.25 秒 | 0 |
| FP32 FlashAttention，序列长 64、head 维度 64 | 68,528 → 191,058 | 49,012 | 343.56 秒 | 0 |

在远端运行目录执行 `source env-rtl.sh` 可加载本次测试的 JDK、firtool、DTC、jq 和 FESVR。原始测量日志是 `gemm-dram.log` 和 `flash-sim.log`。同一 GEMM 在快速内存模型下得到 16,304 周期，该运行单独保存在 `gemm-rom.log`。
