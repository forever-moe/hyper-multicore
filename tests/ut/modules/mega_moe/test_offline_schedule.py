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
"""Check offline schedule binding against actual MXFP8 task builders."""
from dataclasses import replace
import gzip
import json

import pytest
import torch

from hyper_multicore.modules.mega_moe.backends.mxfp8.diagnostics import _schedule_capture

from hyper_multicore import MegaMoeRecomputeOptions
from hyper_multicore.experimental import PhaseScheduleOptions, VectorScheduleOptions
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.backends.mxfp8.input_pipeline import fuse_input_replay
from hyper_multicore.modules.mega_moe.backends.mxfp8.vector_schedule import (
    finalize_backward_vector_schedule, task_ranges,
)
from hyper_multicore.modules.mega_moe.rsi.policy import Policy, load_policy, target
from hyper_multicore.modules.mega_moe.rsi.snapshot import compile_queues, finalize, snapshot
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.scheduler.runtime import serialize_runtime_config


def _spec(ep=8, cores=32):
    return MegaMoeSpec(
        8192, 3584, 1792, ep * 8, 8, 1.25, 65536, ep, None, 0, cores,
        precision="mxfp8", architecture=3510, dispatch_mode="push", ready_depth=8, prioritize_routed=True,
        apply_probs_before_fc2=True, fuse_token_permute=True, fuse_token_unpermute=True,
        transport_engine="udma", udma_dual_qp=True, pair_peer_puts=True, early_replay_quant_experts=2,
        forward_dispatch_dtype="mxfp8", partial_weight_grad_dtype="float32", fuse_backward_epilogue=True,
        recompute=MegaMoeRecomputeOptions(permute=True, activation=True),
        backward_schedule=PhaseScheduleOptions(vector=VectorScheduleOptions(comm_aiv_work_sharing="swiglu_grad_quant")),
    )


@pytest.mark.parametrize("ep", [8, 32])
@pytest.mark.parametrize("forward", [True, False])
def test_final_queue_roundtrip(tmp_path, ep, forward):
    """Reorder in-region only, retaining every task descriptor and the complete transport FIFO."""
    spec = _spec(ep)
    host = build_mxfp8_runtime(spec, forward=forward)
    if not forward:
        host = finalize_backward_vector_schedule(fuse_input_replay(host, spec), spec)
    ranges = task_ranges(host.graph)
    original = serialize_runtime_config(host.config)
    same = finalize(host, spec, ranges, Policy(), tmp_path)
    assert serialize_runtime_config(same.config) == original
    with gzip.open(next(tmp_path.rglob("*.json.gz"))) as stream:
        before = json.load(stream)
    assert same.schedule_id == before["plan_sha256"]
    buffers = [None] * same.buffer_count
    for name in ("dispatch", "combine"):
        slot = same.graph.get_op(name).param_positions[3]
        buffers[slot] = torch.tensor([spec.hidden_size, 2 * spec.hidden_size])
    trace = {"traceEvents": [{"ph": "X", "args": {}}, {"ph": "X", "args": {}}]}
    _schedule_capture(buffers, same, spec)("task")(trace)
    annotation = trace["traceEvents"][0]["args"]["rsi"]
    assert annotation["plan_id"] == same.schedule_id
    assert annotation["dispatch_rows"] == annotation["combine_rows"] == [1, 2]
    assert not trace["traceEvents"][1]["args"]
    policy = Policy(forward_lead=0, backward_lead=2, gradient_lead=0, weight_order="dw2", cube_window=12)
    result = finalize(host, spec, ranges, policy, None)
    after = snapshot(result, spec, ranges)
    assert before["runtime_sha256"] != after["runtime_sha256"]
    assert bytes(result.config.all_tasks) == bytes(host.config.all_tasks)
    assert bytes(result.config.all_events) == bytes(host.config.all_events)
    assert bytes(result.config.all_event_num_triggers) == bytes(host.config.all_event_num_triggers)
    assert serialize_runtime_config(host.config) == original
    for old, new in zip(before["queues"], after["queues"]):
        for key in ("tasks", "candidate_tasks"):
            assert sorted(old.get(key, [])) == sorted(new.get(key, []))
        assert old.get("fifo_candidate_tasks") == new.get("fifo_candidate_tasks")
        if old["kind"] == "aiv" and old["worker"] % 2:
            assert old == new
    assert before["queues"][0]["tasks"] != after["queues"][0]["tasks"]


def test_load_policy(tmp_path):
    """Geometry, version, unsupported modes and unknown overrides fail before first launch."""
    spec = _spec()
    file = tmp_path / "schedule.json"
    doc = {"version": 1, "target": target(vars(spec)), "policy": {"backward_lead": 2}}
    file.write_text(json.dumps(doc))
    assert load_policy(file, vars(spec)) == Policy(backward_lead=2)
    with pytest.raises(ValueError, match="target"):
        load_policy(file, vars(replace(spec, top_k=4)))
    for override in ({"version": 2}, {"queues": []}, {"policy": {"tasks": []}},
                     {"policy": {"gradient_lead": True}}, {"policy": {"forward_lead": 8}}):
        file.write_text(json.dumps({**doc, **override}))
        with pytest.raises(ValueError):
            load_policy(file, vars(spec))


@pytest.mark.parametrize("count", [1, 4, 8])
def test_replay_prediction_matches_host(count):
    """The simulator's projection must equal the normal input-replay builder on every lane."""
    spec = _spec()

    def _plan(selected):
        host = fuse_input_replay(build_mxfp8_runtime(selected, forward=False), selected)
        host = finalize_backward_vector_schedule(host, selected)
        return snapshot(host, selected, task_ranges(host.graph))

    original = _plan(spec)
    predicted = compile_queues(original, Policy(early_replay_quant_experts=count))
    actual = _plan(replace(spec, early_replay_quant_experts=count))
    assert predicted == actual["queues"]
    assert actual["tasks"] == original["tasks"]
    assert actual["event_triggers"] == original["event_triggers"]
