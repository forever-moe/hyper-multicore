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
"""Counterfactual replay of explicit queues using rank-local service measurements."""
from collections import Counter, defaultdict
from copy import copy
from dataclasses import dataclass
from heapq import heappop, heappush
from math import ceil

from .policy import Policy
from .profile import DISPATCH, INVALID, Sample, dependencies, worker
from .snapshot import compile_queues


class Window:
    """Completed holes do not move the lookahead boundary until the head finishes."""

    def __init__(self, tasks: list[int], depth: int) -> None:
        """Initialize a fresh bitmap in logical queue coordinates."""
        self.tasks = list(tasks)
        self.depth = max(1, depth)
        self.head = 0

    def select(self, pending: dict[int, int]) -> int | None:
        """Select one ready slot, preserving the original slot coordinates."""
        for i in range(self.head, min(len(self.tasks), self.head + self.depth)):
            tid = self.tasks[i]
            if tid is not None and not pending[tid]:
                self.tasks[i] = None
                while self.head < len(self.tasks) and self.tasks[self.head] is None:
                    self.head += 1
                return tid
        return None


def windows(queue: dict) -> tuple[Window, Window, Window]:
    """Match RunWorkerQueue's independent primary, candidate and FIFO priorities."""
    second = queue.get("candidate_tasks", [])
    fifo = queue.get("fifo_candidate_tasks", [])
    first = queue["tasks"][:len(queue["tasks"]) - len(second) - len(fifo)]
    if first + second + fifo != queue["tasks"]:
        raise ValueError("Inconsistent queue boundaries")
    return (Window(first, queue["queue_ready_lookahead"]),
            Window(second, queue.get("candidate_ready_depth", 1)), Window(fifo, 1))


@dataclass
class Replay:
    """One simulated timeline with the actually decisive predecessor for each task."""

    spans: dict
    owners: dict
    parent: dict
    waits: list
    end_us: float
    cube_us: float
    combine_us: float

    def critical_path(self) -> list[int]:
        """Return a critical worker/event chain up to the last scheduled task."""
        tid = max(self.spans, key=lambda i: sum(self.spans[i]))
        chain = []
        while tid is not None:
            chain.append(tid)
            tid = self.parent[tid]
        return chain[::-1]


def _dispatch_estimates(sample):
    """A busy consumer only bounds arrival from above.

    When two tasks run back-to-back, the scheduler already saw the event at
    its preceding poll. Allow one local issue interval before the previous
    completion. Preserve observed starts across waits and on first use.
    """
    estimates = {}
    for queue in sample.plan["queues"]:
        issue = sample.gaps.get(worker(queue), 0)
        sequence = sorted(queue["tasks"], key=lambda i: sample.spans[i][0])
        for last, tid in zip(sequence, sequence[1:]):
            end = sum(sample.spans[last])
            if sample.spans[tid][0] - end <= 2 * issue:
                estimates[tid] = max(0, end - issue)
    return estimates


def _boundaries(sample, consumers):
    """Infer remote Dispatch readiness from the first consumers on each lane.

    A single rank cannot replay its peers. Combine completion tracks the last
    local send plus the measured residual, rather than replaying a fixed tail.
    """
    thresholds = sample.plan["event_triggers"]
    producers = Counter(t["trigger_event"] for t in sample.tasks.values())
    dispatch = {t["trigger_event"] for t in sample.tasks.values() if t["stage"] in DISPATCH}
    estimates = _dispatch_estimates(sample)
    fixed, delays = {}, {}
    for event, tids in consumers.items():
        if event in dispatch:
            fixed[event] = min(estimates.get(i, sample.spans[i][0]) for i in tids)
        elif not producers[event] and all(sample.tasks[i]["stage"] == "shared_up" for i in tids):
            # QuantXRow is recorded in the kernel prologue, outside the worker queues.
            fixed[event] = min(sample.spans[i][0] for i in tids)
        elif not producers[event]:
            raise ValueError(f"Missing producer for event {event}")
        elif producers[event] != thresholds[event]:
            raise ValueError(f"Unsupported event {event} producer count")
    combine = [i for i, t in sample.tasks.items() if t["stage"] == "combine"]
    if combine:
        event = sample.tasks[combine[0]]["trigger_event"]
        if event in consumers:
            last = max(sum(sample.spans[i]) for i in combine)
            delays[event] = max(0, min(sample.spans[i][0] for i in consumers[event]) - last)
    return fixed, delays


class Simulator:
    """Simulate one non-preemptive worker per queue. Reuse calibration across proposals."""

    def __init__(self, sample: Sample) -> None:
        """Bind measured costs to the event graph."""
        self.sample = sample
        self.consumers = defaultdict(list)
        self.deps = {}
        for tid, task in sample.tasks.items():
            self.deps[tid] = dependencies(task)
            for event in self.deps[tid]:
                self.consumers[event].append(tid)
        self.fixed, self.delays = _boundaries(sample, self.consumers)
        self.dispatch = {t["trigger_event"] for t in sample.tasks.values() if t["stage"] in DISPATCH}
        self.transport_scale = 1.0
        self.signals = {i: task["trigger_event"] for i, task in sample.tasks.items()
                        if task["trigger_event"] in self.consumers and task["trigger_event"] not in self.fixed}
        self.suffix = max(0, sample.measured_us - max(sum(s) for s in sample.spans.values()))

    def with_transport_scale(self, scale: float) -> "Simulator":
        """Stress the transport stages and observed remote boundaries together."""
        result = copy(self)
        result.fixed = {e: t * scale if e in self.dispatch else t for e, t in self.fixed.items()}
        result.delays = {e: t * scale for e, t in self.delays.items()}
        result.transport_scale = scale
        return result

    def run(self, policy: Policy, *, poll_us: float = 10, cost_scale: dict | None = None) -> Replay:
        """Dispatch on completion and wake idle workers when their events become visible."""
        queues = compile_queues(self.sample.plan, policy)
        scales = dict.fromkeys((*DISPATCH, "combine"), self.transport_scale)
        if cost_scale:
            scales.update(cost_scale)
        state = _State(self, queues, poll_us, scales)
        return state.execute()


class _State:
    """Mutable event calendar scoped to a single candidate."""

    def __init__(self, model: Simulator, queues: list, poll: float, scales: dict) -> None:
        """Initialize credits and physical owners from the candidate queues."""
        self.model = model
        self.lanes = {worker(q): windows(q) for q in queues if q["tasks"]}
        self.owners = {i: worker(q) for q in queues for i in q["tasks"]}
        self.poll = poll
        self.scales = scales
        self.remaining = list(model.sample.plan["event_triggers"])
        self.pending = {i: len(events) for i, events in model.deps.items()}
        self.calendar = []
        self.blocked = {}
        self.previous = {}
        self.released = {}
        self.parent = {}
        self.spans = {}
        self.waits = []

    def _release(self, now, event, producer):
        """Only the last satisfied dependency wakes the consumer."""
        for tid in self.model.consumers[event]:
            self.pending[tid] -= 1
            if self.pending[tid]:
                continue
            self.released[tid] = (now, producer)
            lane = self.owners[tid]
            if lane in self.blocked:
                since = self.blocked.pop(lane)
                wake = since + ceil((now - since) / self.poll) * self.poll if self.poll else now
                heappush(self.calendar, (wake, 2, lane, since))

    def _start(self, now, lane, since):
        """Consume one ready slot or sleep until a dependency changes."""
        for window in self.lanes[lane]:
            tid = window.select(self.pending)
            if tid is not None:
                break
        else:
            if any(w.head < len(w.tasks) for w in self.lanes[lane]):
                self.blocked[lane] = since
            return
        if now > since:
            self.waits.append((lane, since, now - since, tid))
        available, predecessor = self.released.get(tid, (-1, None))
        self.parent[tid] = predecessor if available > since else self.previous.get(lane)
        self.previous[lane] = tid
        sample = self.model.sample
        duration = sample.spans[tid][1] * self.scales.get(sample.tasks[tid]["stage"], 1.0)
        self.spans[tid] = now, duration
        heappush(self.calendar, (now + duration, 0, tid, 0))

    def _finish(self, now, tid):
        event = self.model.signals.get(tid)
        if event is not None and event != INVALID:
            self.remaining[event] -= 1
            if self.remaining[event] == 0:
                heappush(self.calendar, (now + self.model.delays.get(event, 0), 1, event, tid))
        lane = self.owners[tid]
        when = now + self.model.sample.gaps.get(lane, 0)
        heappush(self.calendar, (when, 2, lane, when))

    def execute(self) -> Replay:
        """Complete before publishing events, and publish before polling at equal timestamps."""
        for lane in self.lanes:
            when = self.model.sample.ready[lane]
            heappush(self.calendar, (when, 2, lane, when))
        for event, when in self.model.fixed.items():
            heappush(self.calendar, (when, 1, event, None))
        while self.calendar:
            now, kind, key, arg = heappop(self.calendar)
            if kind == 0:
                self._finish(now, key)
            elif kind == 1:
                self._release(now, key, arg)
            else:
                self._start(now, key, arg)
        if len(self.spans) != len(self.pending):
            raise ValueError(f"RSI stalled with {len(self.pending) - len(self.spans)} tasks remaining")
        ends = {i: sum(s) for i, s in self.spans.items()}
        cube = max(t for i, t in ends.items() if self.owners[i][0] == "aic")
        combine = max((t for i, t in ends.items() if self.model.sample.tasks[i]["stage"] == "combine"), default=0)
        end = max(ends.values()) + self.model.suffix
        return Replay(self.spans, self.owners, self.parent, self.waits, end, cube, combine)
