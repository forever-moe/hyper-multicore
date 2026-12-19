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
"""Correlate task_unfenced records with a single explicit host plan."""
from collections import defaultdict
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
from statistics import median


INVALID = 0xFFFFFFFF
DISPATCH = ("dispatch", "restore_input_dispatch")


def read_json(path: str | Path) -> dict:
    """Read raw or gzipped trace and plan files."""
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def dependencies(task: dict) -> tuple[int, ...]:
    """Normalize event pairs and the no-dependency sentinel."""
    events = task.get("dependent_events", [task.get("dependent_event")])
    return tuple(e for e in events if e not in (0, INVALID))


def worker(queue: dict) -> tuple[str, int]:
    """Identify a physical worker using the device profiler convention."""
    return queue["kind"], queue["worker"]


def _records(path, phase, invocation):
    """Check for record loss and select one launch before interpreting task IDs."""
    manifest = Path(path).with_name("manifest.json")
    trace = read_json(path)
    metadata = [trace.get("megaKernelCycleTrace", {})]
    if manifest.exists():
        metadata.append(read_json(manifest)["metadata"])
    for meta in metadata:
        if meta.get("detailedTaskNames"):
            raise ValueError("RSI expects standard task names")
        if meta.get("droppedRecordCount"):
            raise ValueError("Incomplete profile: dropped records")
    records = [e for e in trace["traceEvents"] if e.get("ph") == "X"
               and e["args"].get("phase", e["args"].get("direction")) == phase and
               (invocation is None or e["args"]["invocation_id"] == invocation)]
    if len({(e["args"]["rank"], e["args"]["invocation_id"]) for e in records}) != 1:
        raise ValueError("Select exactly one rank and invocation for this phase")
    return sorted(records, key=lambda e: e["ts"])


def _lane(record):
    args = record["args"]
    return args["core_type"].lower(), args["block_id"]


def _measure(records, owners):
    """Exclude queue waits and event bookkeeping from measured service time."""
    spans, fixed = {}, []
    ready = {}
    previous, gaps = {}, defaultdict(list)
    origin = records[0]["ts"]
    for record in records:
        tid = record["args"]["task_id"]
        start = record["ts"] - origin
        duration = record["dur"]
        if not math.isfinite(start) or not math.isfinite(duration) or duration < 0:
            raise ValueError("Invalid task timing")
        lane = _lane(record)
        name = record["name"]
        if tid == INVALID:
            fixed.append((lane, name, start, duration))
            continue
        if owners.get(tid) != lane:
            raise ValueError(f"Task {tid} on {lane} does not match the captured queue")
        ready.setdefault(lane, start)
        if name == "ReadyQueueWait" or name.endswith(("_WaitDependency", "_TriggerEvent")):
            continue
        if tid in spans:
            raise ValueError(f"Duplicate task {tid} in profile")
        spans[tid] = (start, duration)
        if lane in previous:
            # Long gaps include waits. Estimate the dispatch overhead from adjacent busy slots.
            gap = start - previous[lane]
            if 0 <= gap < 10:
                gaps[lane].append(gap)
        previous[lane] = start + duration
    if spans.keys() != owners.keys():
        raise ValueError(f"Profile missing {len(owners.keys() - spans.keys())} scheduled tasks")
    return spans, ready, fixed, {lane: median(values) for lane, values in gaps.items()}


@dataclass
class Sample:
    """Service measurements and fixed rank boundary conditions in microseconds."""

    plan: dict
    tasks: dict
    spans: dict
    ready: dict
    fixed: list
    gaps: dict
    measured_us: float
    labels: dict
    workload: dict | None = None

    @classmethod
    def load(cls, plan_path: str | Path, trace_path: str | Path, invocation: int | None = None) -> "Sample":
        """Reject unmatched task ownership, dropped records and ambiguous windows."""
        plan = read_json(plan_path)
        if plan.get("version") != 1 or plan.get("layout") != "explicit":
            raise ValueError("Expected an RSI v1 explicit plan")
        tasks = {int(i): task for i, task in plan["tasks"].items()}
        owners = {i: worker(q) for q in plan["queues"] for i in q["tasks"]}
        if owners.keys() != tasks.keys() or sum(len(q["tasks"]) for q in plan["queues"]) != len(tasks):
            raise ValueError("Every task must have exactly one owner")
        records = _records(trace_path, plan["schedule"]["phase"], invocation)
        spans, ready, fixed, gaps = _measure(records, owners)
        elapsed = max(e["ts"] + e["dur"] for e in records) - records[0]["ts"]
        labels = {k: records[0]["args"].get(k) for k in
                  ("rank", "invocation_id", "printed_step", "layer", "microbatch_index", "phase")}
        labels["phase"] = plan["schedule"]["phase"]
        if labels["printed_step"] is None:
            labels["printed_step"] = records[0]["args"].get("step")
        workload = next((e["args"]["rsi"] for e in records if "rsi" in e["args"]), None)
        if workload is None and plan.get("capture") == "route_rows":
            raise ValueError("Missing RSI invocation metadata")
        if workload is not None and workload["plan_id"] != plan["plan_sha256"]:
            raise ValueError("Trace captured with a different worker plan")
        return cls(plan, tasks, spans, ready, fixed, gaps, elapsed, labels, workload)
