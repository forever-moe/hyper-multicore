# MegaMoE 离线编排

RSI 在训练外回放一次已采样的执行计划，比较候选编排，用独立实测校准下次决策。训练进程只在构造 `MegaMoeExperts` 时读取策略，在建立执行计划时编译本地队列。省略 `schedule_path` 和 `schedule_dump_dir` 即沿用原有行为。

适用范围为整专家 MXFP8、索引 Push、显式队列、固定专家放置。建议先在路由负载可重复的作业使用，例如同一模型的均衡路由。不同 EP 拓扑、负载分布和重算路径要分别标定。Token Wave、Pull 和动态副本迁移不在本版范围内。

## 1. 采样

每个进程给出独立路径。相同工作区的各层传入相同参数。在创建执行器时启用计划导出，以免错过第一次构建。沿用模型的训练参数、并行组和输入。

```python
from pathlib import Path
import torch.distributed as dist
from hyper_multicore import MegaMoeExperts
from hyper_multicore.diagnostics import profiler

output = Path("baseline") / f"rank-{dist.get_rank()}"
output.mkdir(parents=True, exist_ok=True)
experts = MegaMoeExperts(**options, schedule_dump_dir=str(output))
# 按原训练流程完成预热，然后在选定的一次 MoE 正反向外使用以下上下文
with profiler.profile(capture_mode="task_unfenced") as capture:
    y = experts(x, ids, probs, expert_weights=(w1, w2))
    y.backward(dy)
capture.export_chrome_trace(output / "trace.json")
```

计划存于 `ep-<组内 rank>/<forward|backward>-<指纹>.json.gz`。已有同一图的模板重绑定时可继续使用该计划。每次采样在一条事件中记录 `args.rsi`，包括计划指纹、当次共享行数、按目标专家排列的 Dispatch 行数和按来源 rank、局部专家排列的 Combine 行数。采集复用 profiler 已有的同步与回读阶段，仅保留两份通信大小描述符的引用。常规训练无需开启导出。

已有的 `task_unfenced` 流水也可配对，无标注时只校验任务覆盖和执行核，反馈标为 `workload_verified=false`。新版快照要求匹配指纹。不要混用不同模型、采样模式或不同精度的流水。每份流水每个方向只选一次调用，有多个调用时使用 `--invocation` 指定。优先取完整 EP 组和多个独立 step。全局 rank 和组内 rank 由调用方配对。

## 2. 搜索与复核

以下命令从第一次采样的一个反向窗口开始。每次输出目录需为新目录。多卡时重复传入 `--sample PLAN TRACE`，每个窗口须覆盖相同 rank 集。使用相同命令和正向计划可独立评估正向。

```bash
rsi=hyper_multicore.modules.mega_moe.rsi
python -m "$rsi" --sample baseline/rank-0/ep-0/backward-*.json.gz baseline/rank-0/trace.json --output search
```

- `comparison.html` 在同一时间轴画出首个样本的实测与预测全核流水。两份 `.json.gz` 可用 Perfetto 查看。预测事件的 `critical` 标记沿关键前驱回溯的任务。
- `metrics.json` 列出候选、拒绝原因、各 rank 的耗时、变更任务数和 Cube、Combine 结束时刻。收益为正表示节省时间。
- `schedule.json` 只含版本、模型目标和选中的策略字段。空策略保留原编排。需要自定义候选时传入 `--proposals proposals.json`，例如 `[{"backward_lead":1},{"early_replay_quant_experts":4}]`。程序始终补入原编排作对照。

| 策略字段 | 范围与行为 |
| --- | --- |
| `forward_lead` / `backward_lead` | 从 0 到本地专家数减一。分别调整 Up 相对 Down、Da 相对 Dx 的超前专家数。0 表示同一专家先后执行两阶段 |
| `gradient_lead` | 同样的取值范围。调整 AIV0 上 dY 量化、激活重算相对 SwiGLU 梯度和输入列量化的优先级。要求主窗口完全可见 |
| `weight_order` | `default`、`dw1` 或 `dw2`。稳定调整权重梯度候选后缀，要求该窗口完全可见 |
| `cube_window` | Cube 主窗口可扩大至 256，不允许缩小 |
| `early_replay_quant_experts` | 1 至本地专家数。前 N 个专家的输入重算列量化放在 AIV0，剩余的留给 AIV1。要求已启用该机制、路由优先、输入重算、BF16 dY 和 AIV1 借核执行 SwiGLU 梯度 |

候选文件不能注入任务 ID、事件、地址、通信顺序或任意跨核迁移。输入重算列量化的实际落位由原生编排器完成。其他变换限制在同核同队列区域，依赖和就绪条件仍由设备调度器判定。窗口内位置决定多个任务同时就绪时的选择。

## 3. 导入和实测反馈

保持模型参数不变。在新的进程组中指定 `schedule_path="search/schedule.json"`，同时把 `schedule_dump_dir` 指向本次试验的新目录。所有 EP 成员必须能读取同一份有效策略。训练时无需部署离线样本。先确认策略匹配和确定性精度，再用未参与选型的数据执行两组同配置的采样。

```bash
python -m "$rsi" --schedule search/schedule.json \
  --sample holdout/rank-0/ep-0/backward-*.json.gz holdout/rank-0/trace.json \
  --trial trial/rank-0/ep-0/backward-*.json.gz trial/rank-0/trace.json --output check
python -m "$rsi" --feedback check/feedback.json --margin-us 20 \
  --sample baseline/rank-0/ep-0/backward-*.json.gz baseline/rank-0/trace.json --output next
```

`--trial` 与 `--sample` 按顺序配对。反馈检查调用标签、工作量、模型、任务图、实际生效策略及最终队列，保留每个窗口的预测和实测收益。可重复传入同一模型、容量、方向及 rank 范围的历史反馈。搜索以未导入策略的原始计划为起点，下一轮可以根据反馈调整候选集合。

## 如何判断是否值得上集群

回放使用每个任务的实测服务时间，模拟主窗口、候选、FIFO 和事件计数。远端到达时间由首批消费者估算。连续忙碌时，消费者开始前数据可能已到，模型按本核发射间隔向前估计。Combine 保留末次发送到消费之间的实测残差。固定阶段、跨卡拥塞、迁移后的带宽竞争和主机开销仍有不确定性。

每个 rank 的预计耗时为实测耗时减去该 rank 两次模拟的差值。每个窗口取各 rank 最大耗时的变化，再跨窗口取中位数。该统计无需对齐设备时钟，不能直接换算为整网 MFU。选型门槛取用户下限、基线回放绝对误差中位数、历史验证收益绝对误差中位数三者最大值。中位收益须超过门槛，最差窗口的回退也不能超过门槛。数据不足或收益不稳定时沿用默认编排。生产导入前还需复核真实 EP 组下的逐步耗时、显存和数值结果。

使用 `--transport-variation 0.1` 可对通信耗时做 ±10% 的敏感性检查。两次额外回放同步缩放 Dispatch、输入重算 Dispatch、Combine 任务的耗时、远端数据到达时刻和 Combine 残差，各自与相同缩放下的原计划比较。三个场景都达到门槛才会选中候选。未指定时只模拟实测条件。该检查不能覆盖通信路径变化或个别慢卡。

`metrics.json` 的 `diagnostics` 为每份样本列出实测与选中策略的 Cube、AIV0、AIV1 队列任务占比、最忙 worker 的任务耗时、预测关键路径各阶段耗时和已采集的路由工作量。任务占比按参与执行的 worker 计算，不含固定阶段和队列等待，不能作为硬件利用率或 MFU。
