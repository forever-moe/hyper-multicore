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
"""Regression coverage for ready selection, event credits and sample pairing."""
from dataclasses import replace
import json

import pytest

from hyper_multicore.modules.mega_moe.rsi.policy import Policy
from hyper_multicore.modules.mega_moe.rsi.profile import INVALID, Sample
from hyper_multicore.modules.mega_moe.rsi.replay import Simulator, windows
from hyper_multicore.modules.mega_moe.rsi.search import compare, evaluate, feedback as paired_feedback


def test_worker_windows():
    """Match the blocked FIFO and circular window cases in vector_ready_queue_test.cpp."""
    first, secondary, fifo = windows({"tasks": list(range(6)), "queue_ready_lookahead": 8,
                                      "candidate_tasks": [1, 2, 3], "candidate_ready_depth": 1,
                                      "fifo_candidate_tasks": [4, 5]})
    pending = {i: int(i in (0, 4)) for i in range(6)}
    sequence = []
    for _ in range(7):
        for queue in (first, secondary, fifo):
            task = queue.select(pending)
            if task is not None:
                sequence.append(task)
                break
        else:
            pending[0] = pending[4] = 0
    assert sequence == [1, 2, 3, 0, 4, 5]

    primary, _, _ = windows({"tasks": list(range(300)), "queue_ready_lookahead": 256})
    pending = {i: int(i == 0) for i in range(300)}
    assert [primary.select(pending) for _ in range(255)] == list(range(1, 256))
    assert primary.select(pending) is None
    pending[0] = 0
    assert primary.select(pending) == 0
    assert primary.select(pending) == 256


def _sample(tmp_path):
    """Two workers jointly release a downstream task via an event pair."""
    plan = {"version": 1, "layout": "explicit", "schedule": {"phase": "forward"},
            "target": {"ep_size": 1, "num_experts": 2, "early_replay_quant_experts": 0},
            "event_triggers": [0, 2, 1], "policy": {},
            "queues": [{"kind": "aic", "worker": 0, "tasks": [0, 1, 3], "queue_ready_lookahead": 2},
                       {"kind": "aiv", "worker": 0, "tasks": [2], "queue_ready_lookahead": 1}],
            "tasks": {i: {"stage": "math", "expert": 0, "trigger_event": trigger,
                          "dependent_events": [1, 2] if i == 3 else []}
                      for i, trigger in enumerate([1, 2, 1, INVALID])}}
    events = [{"ph": "X", "name": "Math", "ts": start, "dur": duration,
               "args": {"core_type": "AIV" if i == 2 else "AIC", "task_id": i, "block_id": 0,
                        "phase": "forward", "rank": 0, "invocation_id": 7}}
              for i, (start, duration) in enumerate([(0, 2), (2, 4), (0, 26), (26, 3)])]
    path = tmp_path / "plan.json"
    trace = tmp_path / "trace.json"
    path.write_text(json.dumps(plan))
    trace.write_text(json.dumps({"traceEvents": events}))
    return Sample.load(path, trace)


def test_event_threshold_and_holdout(tmp_path):
    """Wait for both event credits and keep held-out observations out of the model."""
    sample = _sample(tmp_path)
    sim = Simulator(sample)
    result = sim.run(Policy())
    assert result.spans[3] == (26, 3)
    assert result.critical_path() == [2, 3]
    assert result.waits == [(("aic", 0), 6, 20, 3)]
    assert evaluate([sample])["selected"] == {}
    trial = replace(sample, measured_us=33)
    schedule = {"version": 1, "target": sample.plan["target"], "policy": {}}
    feedback = compare(schedule, sample, trial)
    result = paired_feedback(schedule, [sample], [trial])
    assert evaluate([sample], history=[result])["margin_us"] == 4
    with pytest.raises(ValueError, match="Feedback scope"):
        evaluate([sample], history=[{**result, "ranks": [1]}])
    with pytest.raises(ValueError, match="Duplicate rank"):
        evaluate([sample, sample])
    with pytest.raises(ValueError, match="workload"):
        compare(schedule, sample, replace(trial, workload={"shared_rows": 19}))
    assert feedback["measured_gain_us"] == -4
    assert feedback["predicted_gain_us"] == 0
    with pytest.raises(ValueError, match="Unpaired"):
        compare({}, sample, replace(trial, labels={**trial.labels, "rank": 1}))


def test_profile_integrity(tmp_path):
    """Missing, duplicate and dropped events invalidate a sample."""
    _sample(tmp_path)
    path = tmp_path / "trace.json"
    doc = json.loads(path.read_text())
    records = doc["traceEvents"]
    for error, rows in [("Duplicate", records + [records[0]]), ("missing", records[:-1])]:
        path.write_text(json.dumps({"traceEvents": rows}))
        with pytest.raises(ValueError, match=error):
            Sample.load(tmp_path / "plan.json", path)
    (tmp_path / "manifest.json").write_text(json.dumps({"metadata": {"droppedRecordCount": 1}}))
    with pytest.raises(ValueError, match="dropped"):
        Sample.load(tmp_path / "plan.json", path)


def test_route_annotation_and_plan_identity(tmp_path):
    """Pair by plan fingerprint and reject missing per-invocation metadata on new snapshots."""
    _sample(tmp_path)
    path = tmp_path / "plan.json"
    trace = tmp_path / "trace.json"
    plan = json.loads(path.read_text())
    plan.update(capture="route_rows", plan_sha256="example")
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="Missing RSI"):
        Sample.load(path, trace)
    data = json.loads(trace.read_text())
    args = data["traceEvents"][0]["args"]
    args["rsi"] = {"plan_id": "other"}
    trace.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="different worker"):
        Sample.load(path, trace)
    args["rsi"] = {"plan_id": "example", "shared_rows": 128}
    trace.write_text(json.dumps(data))
    assert Sample.load(path, trace).workload["shared_rows"] == 128


def test_transport_scenarios(tmp_path):
    """Remote readiness moves under stress. The measured baseline stays immutable."""
    sample = _sample(tmp_path)
    sample.tasks[2]["stage"] = "dispatch"
    original = Simulator(sample)
    slow = original.with_transport_scale(1.1)
    assert slow.fixed[1] == pytest.approx(28.6)
    assert slow.run(Policy()).spans[2][1] == pytest.approx(28.6)
    assert original.run(Policy()).spans[2][1] == 26
    results = evaluate([sample], transport_variation=0.1)
    assert len(results["ranked"][0]["scenarios"]) == 2
    assert results["diagnostics"][0]["measured"]["AIV0"]["busiest_us"] == 26
    with pytest.raises(ValueError, match="variation"):
        evaluate([sample], transport_variation=1)
