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
from dataclasses import asdict, replace
import gzip
import json
from pathlib import Path

from hyper_multicore.scheduler.worker_queues import install_worker_queues
from ..schedule import describe_worker_queues, explain_schedule
from .policy import reorder, target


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


def snapshot(host, spec, ranges):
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


def compile_queues(plan, policy):
    """Use the same transformations for prediction and installation."""
    model = plan["target"]
    policy.validate(model["num_experts"] // model["ep_size"])
    roles = {int(t): (v["stage"], v["expert"]) for t, v in plan["tasks"].items()}
    return [reorder(q, roles, policy, plan["schedule"]["phase"]) for q in plan["queues"]]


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


def finalize(host, spec, ranges, policy, directory):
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
        plan["policy"] = asdict(policy) if policy else {}
        folder = Path(directory) / f"ep-{spec.rank_id}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f'{plan["schedule"]["phase"]}-{plan["plan_sha256"][:16]}.json.gz'
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=1) as stream:
            json.dump(plan, stream, separators=(",", ":"))
    return host
