# Andante 实验

本轮实验比较两套可运行同一稀疏 Attention Kernel 的可综合架构。Allegro-Lite 是 Blackwell-style 基线，共享矩阵单元执行 Indexer QK 和 Attention，SIMT Core 完成筛选。Andante 在此基础上增加独立的 Indexer QK 和流式 TopK 引擎。两者使用相同的输入、精度和 TopK 规则，基线也允许软件流水与 Warp Specialization。

## 四层实验体系

下图是拟采用的评估路线。各层跟踪同一组 Query，从最终索引可读一直追到 attention 输出写回，再用完整层耗时估算请求的首 token 延迟（TTFT）。

![四层实验体系：RTX 5080 估计收益空间，RTL 校准时序模型，算子与层的耗时用于评估服务延迟和吞吐。](evaluation-framework.svg)

## 实施阶段与判据

| 阶段 | 实验与判据 |
| --- | --- |
| 平台复现 | 优先复现 Virgo 原版 GEMM 和 FlashAttention，核对输出，记录工具版本、目标 FPGA 和资源报告。根据复现结果决定扩展 Virgo 或转向 Vortex。 |
| 基线正确性 | 在 SIMT Core 上实现软件筛选，用同一份参考结果检查入选索引及端到端 Sparse Attention 输出。 |
| Andante 对照 | 在相同工作负载下比较两套架构的周期、矩阵与 SIMT 利用率、片上流量。记录筛选与 Attention 的重叠时间线，并测量关闭重叠后的表现。 |
| FPGA 评估 | 分别记录基线与 Andante 的资源占用、布局布线后 Fmax 和板上执行时间，单列新增引擎的面积成本。 |

第一步是[复现 Virgo 的 GEMM 和 FlashAttention](virgo-repro/README.md)。RTX 5080 上的现有测量可用于分析工作负载瓶颈。模型维度和稀疏选择规则见[工作负载说明](../doc/workloads.md)。
