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
"""Capture the final host graph and install validated schedule recipes on cache misses."""
from __future__ import annotations

from typing import TYPE_CHECKING
from dataclasses import asdict, replace
import gzip
import json
from pathlib import Path

from hyper_multicore.scheduler.worker_queues import install_worker_queues
from ..schedule import describe_worker_queues, explain_schedule
from .policy import Policy, reorder, target

if TYPE_CHECKING:
    from ..backends.mxfp8.graph import MXFP8Runtime
    from ..spec import MegaMoeSpec


_ROUTED = {"up", "down", "swiglu_quant", "da", "dx", "dw1", "dw2", "quant_dy", "restore_activation",
           "swiglu_grad_quant", "restore_input_quant"}


def _roles(ranges, experts, end):
    roles = {end: ("terminate", None)}
    for stage, indices in ranges.items():
        if stage in _ROUTED and len(indices) % experts:
            raise ValueError(f"Cannot map {stage} tasks to local experts")
        for offset, tid in enumerate(indices):
            expert = offset * experts // len(indices) if stage in _ROUTED else None
            roles[tid] = stage, expert
    return roles


def snapshot(host: MXFP8Runtime, spec: MegaMoeSpec, ranges: dict) -> dict:
    """Use graph ranges after replay fusion, not the pre-fusion stage offsets."""
    cfg = host.config
    plan = explain_schedule(cfg)
    if plan["layout"] != "explicit" or spec.compute_split is not None:
        raise ValueError("RSI needs explicit whole-expert queues")
    plan["schedule"] = {k: v for k, v in plan["schedule"].items() if k != "stages"}
    roles = _roles(ranges, spec.local_experts, cfg.task_num)
    for tid, task in plan["tasks"].items():
        task["stage"], task["expert"] = roles[tid]
        task["index"] = cfg.all_tasks[tid].task_index
    plan.update(version=1, target=target(vars(spec)), cores=spec.num_cube_cores,
                source_bound=spec.local_num_tokens, receive_capacity=spec.receive_capacity,
                shared_rows=host.shared_rows)
    return plan


def _place_replay(queues, roles, count):
    """Mirror the builder's paired AIV placement for offline predictions only."""
    vectors = [q for q in queues if q["kind"] == "aiv"]
    for math, comm in zip(vectors[::2], vectors[1::2]):
        # AIV1 first drains both Dispatch stages, then borrowed gradients and deferred columns.
        candidates = comm.get("candidate_tasks", [])
        borrowed = [t for t in candidates if roles[t][0] == "swiglu_grad_quant"]
        if not borrowed or len(candidates) != comm["candidate_ready_depth"]:
            raise ValueError("RSI replay placement needs a full borrowed gradient window")
        columns = [t for t in math["tasks"] + candidates if roles[t][0] == "restore_input_quant"]
        if not columns or len(columns) + len(borrowed) > 256:
            raise ValueError("Unsupported replay window")
        slots = set(columns)
        main = [t for t in math["tasks"] if t not in slots]
        late = [t for t in columns if roles[t][1] >= count]
        for expert in range(count):
            anchor = max(i for i, t in enumerate(main) if roles[t] == ("swiglu_grad_quant", expert))
            main[anchor + 1:anchor + 1] = [t for t in columns if roles[t][1] == expert]
        math["tasks"] = main
        depth = len(main) - len(math.get("candidate_tasks", [])) - len(math.get("fifo_candidate_tasks", []))
        if depth > 256:
            raise ValueError("RSI replay placement requires a fully visible math window")
        math["queue_ready_lookahead"] = depth
        first = comm["tasks"].index(candidates[0])
        comm["candidate_tasks"] = borrowed + late
        comm["candidate_ready_depth"] = len(borrowed) + len(late)
        comm["tasks"] = comm["tasks"][:first] + borrowed + late + comm.get("fifo_candidate_tasks", [])


def compile_queues(plan: dict, policy: Policy) -> list[dict]:
    """Use the same transformations for prediction and installation."""
    model = plan["target"]
    policy.validate(model["num_experts"] // model["ep_size"])
    roles = {int(t): (v["stage"], v["expert"]) for t, v in plan["tasks"].items()}
    phase = plan["schedule"]["phase"]
    queues = [dict(q) for q in plan["queues"]]
    if phase == "backward" and policy.early_replay_quant_experts is not None:
        _place_replay(queues, roles, policy.early_replay_quant_experts)
    return [reorder(q, roles, policy, phase) for q in queues]


def _install(cfg, queues):
    cubes = [q for q in queues if q["kind"] == "aic"]
    vectors = queues[len(cubes):]
    return install_worker_queues(
        cfg, [q["tasks"] for q in cubes], [q["tasks"] for q in vectors],
        cube_ready_depth=cubes[0]["queue_ready_lookahead"],
        vector_ready_depths=[q["queue_ready_lookahead"] for q in vectors],
        candidate_tasks={t for q in queues for t in q.get("candidate_tasks", ())},
        candidate_depths=cfg.worker_candidate_depths,
        fifo_candidates={t for q in queues for t in q.get("fifo_candidate_tasks", ())},
    )


def finalize(host: MXFP8Runtime, spec: MegaMoeSpec, ranges: dict, policy: Policy | None,
             directory: str | Path | None) -> MXFP8Runtime:
    """Rebuild only worker indices. No task payload or synchronization data comes from disk."""
    if policy is not None:
        cfg = host.config
        phase = cfg.schedule_info["phase"]
        roles = _roles(ranges, spec.local_experts, cfg.task_num)
        original = describe_worker_queues(cfg, token_wave=False)
        queues = [reorder(q, roles, policy, phase) for q in original]
        if queues != original:
            host = replace(host, config=_install(cfg, queues))
    if directory is not None:
        plan = snapshot(host, spec, ranges)
        host = replace(host, schedule_id=plan["plan_sha256"])
        plan["capture"] = "route_rows"
        plan["policy"] = asdict(policy) if policy else {}
        folder = Path(directory) / f"ep-{spec.rank_id}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f'{plan["schedule"]["phase"]}-{plan["plan_sha256"][:16]}.json.gz'
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=1) as stream:
            json.dump(plan, stream, separators=(",", ":"))
    return host
