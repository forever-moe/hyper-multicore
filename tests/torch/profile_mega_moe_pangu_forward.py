# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""Capture the PanGu Router to MXFP8 MegaMoE forward on Ascend950."""

import argparse
import csv
import os
from contextlib import closing, nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch_npu import profiler

from hyper_multicore import MegaMoeExperts
from hyper_multicore.experimental import MegaMoeSchedulerOptions, MegaMoeTuningOptions
from tests.common.multicore._mega_moe_utils import start_shmem_lifetime
from tests.torch._test_mega_moe_pangu_mxfp8_bitwise import _weight_root


_HIDDEN = 7168
_WIDTH = 2560
_LOCAL_EXPERTS = 8
_TOP_K = 8


def _route(hidden: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Use PanGu's FP32 scoring and fixed expert assignment from the 64P run."""
    scores = F.linear(hidden.float(), weight.float()).sigmoid()
    num_experts = weight.shape[0]
    selected = (scores + bias).topk(_TOP_K, dim=-1).indices
    probs = scores.gather(1, selected)
    probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-20) * 2.5
    ids = torch.arange(probs.numel(), dtype=torch.int64, device=hidden.device).view_as(selected) % num_experts
    return ids, probs


def _check_trace(output_dir: Path) -> None:
    """Print the ordered device launches and fail if the capture missed the chain."""
    reports = list(output_dir.rglob("kernel_details.csv"))
    if len(reports) != 1:
        raise RuntimeError(f"Expected one CANN kernel_details.csv in {output_dir}, found {len(reports)}")
    kernel_csv = reports[0]
    with kernel_csv.open(newline="", encoding="utf-8-sig") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: float(row["Start Time(us)"]))

    stages = ("moetokenpermute", "hypermegamoemxfp8", "moetokenunpermute")
    next_stage = 0
    for row in rows:
        name = row["Name"].replace("_", "").lower()
        if stages[next_stage] in name and "grad" not in name:
            print(f'{row["Start Time(us)"].strip()} us  {row["Duration(us)"]} us  {row["Name"]}', flush=True)
            next_stage += 1
            if next_stage == len(stages):
                print(f"CANN_KERNEL_DETAILS={kernel_csv}", flush=True)
                return
    raise RuntimeError(f"Missing {stages[next_stage]} after {next_stage} matching stages in {kernel_csv}")


def _capture(device: torch.device, tokens: int, ep_size: int, rank: int, output_dir: Path) -> None:
    num_experts = _LOCAL_EXPERTS * ep_size
    rng = torch.Generator().manual_seed(5587)

    def sample(shape: tuple[int, ...], scale: float) -> torch.Tensor:
        return (torch.randn(shape, generator=rng) * scale).to(device=device, dtype=torch.bfloat16)

    hidden = sample((tokens, _HIDDEN), 0.25).requires_grad_(True)
    router_weight = sample((num_experts, _HIDDEN), 0.001383).requires_grad_(True)
    router_bias = torch.zeros(num_experts, device=device)
    # Preserve a common Router across EP ranks and generate distinct local experts.
    rng.manual_seed(5587 + rank)
    shapes = ((_LOCAL_EXPERTS, _HIDDEN, 2 * _WIDTH), (_LOCAL_EXPERTS, _WIDTH, _HIDDEN),
              (2 * _WIDTH, _HIDDEN), (_HIDDEN, _WIDTH))
    gate_up, down, shared_gate_up, shared_down = (
        _weight_root(sample(shape, 0.02), torch.bfloat16) for shape in shapes
    )
    layer = MegaMoeExperts(
        hidden_size=_HIDDEN, intermediate_size=_WIDTH, num_experts=num_experts, top_k=_TOP_K,
        ep_group=dist.group.WORLD if ep_size > 1 else None, precision="mxfp8",
        shared_intermediate_size=_WIDTH,
        tuning_options=MegaMoeTuningOptions(
            dispatch_mode="pull", dispatch_split=4096, combine_split=4096,
            scheduler=MegaMoeSchedulerOptions(
                queue_ready_lookahead=8, prioritize_shared={"forward": "down", "backward": "dx"},
            ),
        ),
    )

    def forward() -> torch.Tensor:
        ids, probs = _route(hidden, router_weight, router_bias)
        return layer(
            hidden, ids, probs, expert_weights=(gate_up, down),
            shared_expert_weights=(shared_gate_up, shared_down),
        )

    with closing(layer):
        forward()
        torch.npu.synchronize()
        if ep_size > 1:
            dist.barrier()
        capture = profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
            experimental_config=profiler._ExperimentalConfig(
                profiler_level=profiler.ProfilerLevel.Level0,
                aic_metrics=profiler.AiCMetrics.AiCoreNone,
                export_type=[profiler.ExportType.Text],
            ),
            on_trace_ready=profiler.tensorboard_trace_handler(str(output_dir)),
        ) if rank == 0 else nullcontext()
        with capture, torch.profiler.record_function("PanGuRouterToMegaMoE.forward"):
            output = forward()
            torch.npu.synchronize()
        assert output.shape == hidden.shape and output.dtype == hidden.dtype
        assert torch.isfinite(output).all().item(), f"rank={rank}: non-finite MegaMoE output"
        del output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=4096, help="Input tokens per rank.")
    parser.add_argument("--device", type=int, default=0, help="Visible device for a single-rank run.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the rank-0 CANN capture.")
    args = parser.parse_args()
    ep_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if args.tokens <= 0 or args.tokens % ep_size:
        parser.error("--tokens must be positive and divisible by EP size for balanced fixed routing")

    device_index = int(os.environ.get("LOCAL_RANK", str(args.device)))
    torch.npu.set_device(device_index)
    device_name = torch.npu.get_device_name(device_index)
    if not device_name.startswith("Ascend950"):
        raise RuntimeError(f"This MXFP8 replay requires Ascend950, found {device_name}")
    device = torch.device("npu", device_index)
    os.environ.setdefault("HYPER_MULTICORE_MEGAMOE_DEVICE_ROUTE", "1")
    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=False)

    if ep_size > 1:
        dist.init_process_group("hccl", device_id=device)
    try:
        if ep_size > 1:
            start_shmem_lifetime()
        _capture(device, args.tokens, ep_size, rank, args.output_dir)
    finally:
        if ep_size > 1:
            dist.destroy_process_group()
    if rank == 0:
        _check_trace(args.output_dir)


if __name__ == "__main__":
    main()
