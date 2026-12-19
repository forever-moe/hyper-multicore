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
from dataclasses import dataclass
from heapq import heappop, heappush
from math import ceil

from .profile import DISPATCH, INVALID, dependencies, worker
from .snapshot import compile_queues


class Window:
    """Completed holes do not move the lookahead boundary until the head finishes."""

    def __init__(self, tasks, depth):
        self.tasks = list(tasks)
        self.depth = max(1, depth)
        self.head = 0

    def select(self, pending):
        """Select one ready slot, preserving the original slot coordinates."""
        for i in range(self.head, min(len(self.tasks), self.head + self.depth)):
            tid = self.tasks[i]
            if tid is not None and not pending[tid]:
                self.tasks[i] = None
                while self.head < len(self.tasks) and self.tasks[self.head] is None:
                    self.head += 1
                return tid
        return None


def windows(queue):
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
    parent: dict
    waits: list
    end_us: float
    cube_us: float
    combine_us: float

    def critical_path(self):
        """Return a critical worker/event chain up to the last scheduled task."""
        tid = max(self.spans, key=lambda i: sum(self.spans[i]))
        chain = []
        while tid is not None:
            chain.append(tid)
            tid = self.parent[tid]
        return chain[::-1]


def _boundaries(sample, consumers):
    """Pin unobserved remote Dispatch arrivals to the first observed consumer.

    A single rank cannot replay its peers. Combine completion tracks the last
    local send plus the measured residual, rather than replaying a fixed tail.
    """
    thresholds = sample.plan["event_triggers"]
    producers = Counter(t["trigger_event"] for t in sample.tasks.values())
    dispatch = {t["trigger_event"] for t in sample.tasks.values() if t["stage"] in DISPATCH}
    fixed, delays = {}, {}
    for event, tids in consumers.items():
        arrival = min(sample.spans[i][0] for i in tids)
        if event in dispatch or not producers[event]:
            fixed[event] = arrival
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

    def __init__(self, sample):
        self.sample = sample
        self.owners = {i: worker(q) for q in sample.plan["queues"] for i in q["tasks"]}
        self.consumers = defaultdict(list)
        self.deps = {}
        for tid, task in sample.tasks.items():
            self.deps[tid] = dependencies(task)
            for event in self.deps[tid]:
                self.consumers[event].append(tid)
        self.fixed, self.delays = _boundaries(sample, self.consumers)
        self.signals = {i: task["trigger_event"] for i, task in sample.tasks.items()
                        if task["trigger_event"] in self.consumers and task["trigger_event"] not in self.fixed}
        self.suffix = max(0, sample.measured_us - max(sum(s) for s in sample.spans.values()))

    def run(self, policy, *, poll_us=10, cost_scale=None):
        """Dispatch on completion and wake idle workers when their events become visible."""
        queues = compile_queues(self.sample.plan, policy)
        lanes = {worker(q): windows(q) for q in queues if q["tasks"]}
        state = _State(self, lanes, poll_us, cost_scale or {})
        return state.execute()


class _State:
    def __init__(self, model, lanes, poll, scales):
        self.model = model
        self.lanes = lanes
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
        for tid in self.model.consumers[event]:
            self.pending[tid] -= 1
            if self.pending[tid]:
                continue
            self.released[tid] = (now, producer)
            lane = self.model.owners[tid]
            if lane in self.blocked:
                since = self.blocked.pop(lane)
                wake = since + ceil((now - since) / self.poll) * self.poll if self.poll else now
                heappush(self.calendar, (wake, 2, lane, since))

    def _start(self, now, lane, since):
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
        lane = self.model.owners[tid]
        when = now + self.model.sample.gaps.get(lane, 0)
        heappush(self.calendar, (when, 2, lane, when))

    def execute(self):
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
        cube = max(t for i, t in ends.items() if self.model.owners[i][0] == "aic")
        combine = max((t for i, t in ends.items() if self.model.sample.tasks[i]["stage"] == "combine"), default=0)
        return Replay(self.spans, self.parent, self.waits, max(ends.values()) + self.model.suffix, cube, combine)
