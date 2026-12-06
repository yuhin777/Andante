# E7. SM120 design-space exploration

Keep design-space sweep definitions and result aggregation here. Reference the [model revision](../../../model/README.md) used in E4 and E5, and record the parameter overrides for each sweep point.

Record each supported workload shape and resource setting alongside its timing, bottleneck, and any applicable precision or selection-quality result. Identify representative design points for RTL.

For the [RTX 5090 proposal](../../../doc/andante/rtx5090.md#static-performance-screen), run `python3 experiments/level2-sm120/e07-design-space/rtx5090_cae.py` from the repository root. Optional `--e3-data DIRECTORY` reads a local RTX 5090 E3 timing bundle and prints conditional operator ratios. Keep the output with the local E7 run record. This arithmetic check does not run FlashGPU-Sim.
