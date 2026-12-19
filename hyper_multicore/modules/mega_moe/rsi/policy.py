# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Portable schedule recipes. Only the host compiler owns task IDs and event edges."""
from dataclasses import dataclass
import json
from pathlib import Path


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class Policy:
    """Offsets count local experts, not tasks or clock cycles."""

    forward_lead: int | None = None
    backward_lead: int | None = None
    gradient_lead: int | None = None
    weight_order: str = "default"
    cube_window: int | None = None
    early_replay_quant_experts: int | None = None

    def validate(self, experts: int) -> None:
        """Reject unknown modes, Boolean integers and offsets outside the local pipeline."""
        for lead in (self.forward_lead, self.backward_lead, self.gradient_lead):
            if lead is not None and (not _integer(lead) or not 0 <= lead < experts):
                raise ValueError("RSI lead must be an integer smaller than the local expert count")
        count = self.early_replay_quant_experts
        if count is not None and (not _integer(count) or not 1 <= count <= experts):
            raise ValueError("RSI early replay count must be in [1, local experts]")
        if self.weight_order not in ("default", "dw1", "dw2"):
            raise ValueError("RSI weight_order must be default, dw1 or dw2")
        if self.cube_window is not None and (not _integer(self.cube_window) or not 1 <= self.cube_window <= 256):
            raise ValueError("RSI cube_window must be in [1, 256]")


def target(specification: dict) -> dict:
    """Bind to model geometry, numerical path and EP, independent of live token counts."""
    keys = ("hidden_size", "intermediate_size", "shared_intermediate_size", "num_experts", "top_k",
            "ep_size", "precision", "dispatch_mode", "forward_dispatch_dtype", "backward_dispatch_dtype",
            "input_replay_dtype", "fuse_token_permute", "fuse_route_metadata", "prioritize_routed",
            "early_replay_quant_experts", "ready_depth")
    values = {key: specification[key] for key in keys}
    recompute = specification["recompute"]
    values.update(permute=recompute.permute, activation=recompute.activation, shared=recompute.shared)
    return values


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key in RSI schedule")
    return obj


def validate_backend(specification: dict) -> None:
    """Keep assignment fixed and use queues with one pipeline per local expert."""
    if (specification["precision"] != "mxfp8" or specification["dispatch_mode"] != "push"
            or not specification["fuse_token_permute"] or specification["compute_split"] is not None
            or specification["shared_compute_split"] is not None or specification.get("hot_replica")):
        raise ValueError("RSI requires whole-expert indexed MXFP8 Push with fixed expert placement")


def load_policy(path: str | Path, specification: dict) -> Policy:
    """Read once, before workspace grouping and EP agreement."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if (not isinstance(doc, dict) or set(doc) != {"version", "target", "policy"}
            or not _integer(doc["version"]) or doc["version"] != 1):
        raise ValueError("Invalid RSI schedule format or version")
    if json.dumps(doc["target"], sort_keys=True) != json.dumps(target(specification), sort_keys=True):
        raise ValueError("RSI schedule target differs from MegaMoE configuration")
    validate_backend(specification)
    try:
        policy = Policy(**doc["policy"])
    except TypeError as exc:
        raise ValueError("Invalid RSI policy fields") from exc
    policy.validate(specification["num_experts"] // specification["ep_size"])
    if policy.cube_window is not None and policy.cube_window < (specification["ready_depth"] or 0):
        raise ValueError("RSI cannot narrow the Cube ready window")
    if policy.early_replay_quant_experts is not None:
        phase = specification["backward_schedule"]
        if not (specification["recompute"].permute and specification["prioritize_routed"]
                and specification["early_replay_quant_experts"] and specification["backward_dispatch_dtype"] == "bf16"
                and phase and phase.vector.comm_aiv_work_sharing == "swiglu_grad_quant"):
            raise ValueError("RSI replay placement requires routed BF16 dY replay and gradient sharing")
    return policy


def _pipeline(tasks, roles, lead, front, tail):
    """Keep stage order by expert. Never put a consumer before its own producer."""
    positions = [i for i, tid in enumerate(tasks) if roles[tid][0] in front + tail]
    if not positions:
        return
    if len(positions) != positions[-1] - positions[0] + 1:
        raise ValueError("RSI requires a contiguous math pipeline")
    start, end = positions[0], positions[-1] + 1

    def _priority(tid):
        stage, expert = roles[tid]
        delayed = stage in tail
        return expert + (lead if delayed else 0), delayed

    tasks[start:end] = sorted(tasks[start:end], key=_priority)


def reorder(queue: dict, roles: dict, policy: Policy, phase: str) -> dict:
    """Transform a single worker, preserving queue regions, peer order and ownership."""
    tasks = queue["tasks"]
    candidates = queue.get("candidate_tasks", [])
    fifo = queue.get("fifo_candidate_tasks", [])
    main = tasks[:len(tasks) - len(candidates) - len(fifo)]
    depth = queue["queue_ready_lookahead"]
    if queue["kind"] == "aic":
        lead = policy.forward_lead if phase == "forward" else policy.backward_lead
        if lead is not None:
            front, tail = ("up", "down") if phase == "forward" else ("da", "dx")
            _pipeline(main, roles, lead, (front,), (tail,))
        if policy.cube_window is not None:
            if policy.cube_window < depth:
                raise ValueError("RSI cannot narrow the Cube ready window")
            depth = policy.cube_window
        if phase == "backward" and policy.weight_order != "default":
            if len(candidates) > queue.get("candidate_ready_depth", 0):
                raise ValueError("RSI requires fully visible weight candidates")
            weights = [t for t in candidates if roles[t][0] in ("dw1", "dw2")]
            if not weights or candidates[-len(weights):] != weights:
                raise ValueError("RSI requires a routed weight suffix")
            candidates = candidates[:-len(weights)] + sorted(weights, key=lambda t: roles[t][0] != policy.weight_order)
    elif phase == "backward" and policy.gradient_lead is not None and queue["worker"] % 2 == 0:
        # All primary slots are visible. Reordering can only change the tie break among ready tasks.
        if depth < len(main):
            raise ValueError("RSI gradient priority requires a fully visible math window")
        _pipeline(main, roles, policy.gradient_lead, ("quant_dy", "restore_activation"),
                  ("swiglu_grad_quant", "restore_input_quant"))
    return {**queue, "tasks": main + candidates + fifo, "queue_ready_lookahead": depth,
            **({"candidate_tasks": candidates} if candidates else {})}
