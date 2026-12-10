# MegaMoE Token Wave 性能分析 · 2026-12-10

打开[离线 HTML 报告](report.html)可查看性能结论、处理意见和 19 层的 Cube、AIV0、AIV1 时间线。HTML 内嵌图和数据，可以独立拷贝。

| 作业 | HyperMulticore | 调度 |
| --- | --- | --- |
| `9a4dcc40-2333-4806-89cd-d3348a208c51` | `2fa4b26` | 整专家，反向 EP AllReduce 关闭 |
| `923732d3-0076-4440-b6f5-96e688bd2740` | `2fa4b26` | 整专家，反向 EP AllReduce 开启 |
| `756bc7aa-4c6b-4f8f-bf8c-f5bc4ed53711` | `c73709a` | Token Wave，反向 EP AllReduce 开启 |

## Profiling 文件

内部流水切片保留 rank 0、训练第 12 步、microbatch 0、第 4、9、22 层的前后向事件与原始时间戳。可在兼容 Chrome Trace Event JSON 的查看器中打开。支持纯 JSON 的查看器可先用 `gzip -dk` 解压。

| 作业 | 内部流水切片 | rank 0 CANN 算子流水 |
| --- | --- | --- |
| 整专家 AR0 | [trace.json.gz](profiling/whole-expert-ar0-rank0-l4-l9-l22.trace.json.gz) | [kernel_details](profiling/whole-expert-ar0-rank0.cann.csv.gz) |
| 整专家 AR1 | [trace.json.gz](profiling/whole-expert-ar1-rank0-l4-l9-l22.trace.json.gz) | [kernel_details](profiling/whole-expert-ar1-rank0.cann.csv.gz) |
| Token Wave AR1 | [trace.json.gz](profiling/wave-ar1-rank0-l4-l9-l22.trace.json.gz) | [kernel_details](profiling/wave-ar1-rank0.cann.csv.gz) |

- [逐层 CANN 统计](profiling/kernel_by_layer.csv)包含 EP64 配对样本和 rank 0 同 AR1 对照。
- [Token Wave 512 rank 摘要](profiling/wave-ar1-cann-512-ranks.csv.gz)和[同 AR1 的 8 rank 内部阶段摘要](profiling/ar1-internal-stages-8-ranks.csv.gz)覆盖第 4–22 层。
- [rank 0 分轨覆盖率](profiling/rank0_lane_coverage.csv)、[阶段时间点](profiling/rank0_stage_milestones.csv)和[Wave 包大小](profiling/rank0_wave_packets.csv)覆盖报告中的内部指标。
- [报告取证数据](profiling/report-evidence.json.gz)保留 Metadata 与 kernel 的下发间隔、Combine owner 统计、训练步指标和 512 rank 分位数。

两种调度分别使用轻量 task 和轻量 wave 采集。时间线覆盖率表示采集到的区间覆盖，Wave 的行 GEMM 使用提交区间。
