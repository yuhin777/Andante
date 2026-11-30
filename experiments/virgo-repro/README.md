# Virgo 原版 Kernel 复现

**状态：待复现。** 使用作者发布的 [Virgo artifact](https://zenodo.org/records/14835069) 运行原版 GEMM 和 FlashAttention，检查现有工具链是否能支持后续 Allegro-Lite 基线开发。

| Kernel | 正确性判据 |
| --- | --- |
| GEMM | 使用 artifact 自带用例，记录矩阵形状、输入精度和累加精度，按用例的校验规则比较输出矩阵与参考结果。 |
| FlashAttention | 使用 artifact 自带用例，记录序列长度、head 维度和数值精度，按用例的校验规则比较最终 attention 输出与参考结果。 |

每次运行记录 artifact 版本和文件校验和、实际命令、硬件配置、执行平台及所用工具版本。分别保存两个 Kernel 的校验结果、比较方法和误差容限。RTL 仿真在 RTX 5080 主机上执行。若完成 FPGA 实现，另记目标板卡、资源报告、布局布线后的时序结果和板上校验结果。

两个 Kernel 都通过校验后，结合工具链与 FPGA 实现条件决定是否扩展 Virgo。若某个用例受阻，记录最后成功的步骤和首个失败日志，作为评估 Vortex 路线的依据。
