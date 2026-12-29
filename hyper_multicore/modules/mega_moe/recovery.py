# Copyright 2026 Huawei Technologies Co., Ltd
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
"""Recover a frozen MXFP8 Root without changing its execution or allocation owners."""

import os
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch

from hyper_multicore import _automatic
from hyper_multicore.modules.module import _RESOURCE_MANAGER
from hyper_multicore.shmem import _lifecycle
from hyper_multicore.shmem._lifecycle import _recovery_stage

from ._submission import submissions
from .backends.mxfp8.backend import Resources
from .heap_manager import _RestartAgreement, _RestartBinding, active_heap
from .hot_replica.mx_gradient import MXGradientPool


def _recovery_groups(heap, *, draining: bool = False):
    """Check ownership throughout recovery and require idle leases before retirement."""
    groups = _RESOURCE_MANAGER.recovery_groups()
    owners = set()
    for group in groups:
        resource = group.resources
        if (not isinstance(resource, Resources) or resource.heap_manager is not heap
                or not resource.spec.device_replica_planner):
            raise RuntimeError("Recovery requires MXFP8 MegaMoE with device replica placement on a single Root")
        owners.add(id(resource.workspace))
        if resource.placement.pool is not None:
            owners.add(id(resource.placement.pool))
    workspaces = heap.workspaces
    if owners != {id(owner) for owner in workspaces}:
        raise RuntimeError("Reset cannot account for all symmetric owners")
    for owner in workspaces:
        _check_owner_idle(owner, draining)
    return groups


def _check_owner_idle(owner, draining: bool) -> None:
    """Graph references may outlive drain but must be gone before retirement."""
    if owner.in_use:
        raise RuntimeError("Recovery requires stopped submissions")
    if isinstance(owner, MXGradientPool):
        if owner.closed or owner.prefetch.leased or (owner.graphs and not draining):
            raise RuntimeError("Cannot reset a closed or busy replica bank")
    elif owner.closing:
        raise RuntimeError("Cannot reset a closing workspace")


@dataclass(frozen=True)
class _PendingRecovery:
    """Keep local bindings separate from the metadata compared across ranks."""

    recovery_id: int
    snapshot: _lifecycle._RetiredHeap
    bindings: tuple[_RestartBinding, ...]
    group_signature: tuple
    agreement: _RestartAgreement


def _signature(groups):
    return tuple((group.binding_id, group.resources.lifecycle_signature()) for group in groups)


def _reset_protocol(heap, config):
    with torch.no_grad():
        for owner in heap.workspaces:
            if isinstance(owner, MXGradientPool):
                owner.reset_protocol(config)
            else:
                owner.reset_protocol()


@contextmanager
def _recovering(heap, *, timeout: float | None = None):
    """Fence off all normal submissions and cleanup after a failed transition."""
    _automatic.require_running()
    with heap.access(recovery=True, timeout=timeout):
        try:
            yield
        except BaseException:
            heap.state = "failed"
            _automatic.mark_process_terminating()
            raise


def _check_recovery_id(value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("recovery_id must be a nonnegative integer")


def _completion_events(heap, recovery_id: int):
    """Only a fresh generation with initialized communication buffers can drain."""
    if heap.pending_recovery is not None or heap.drained_for is not None:
        raise RuntimeError("MegaMoE recovery already in progress")
    if heap.last_recovery_id is not None and recovery_id <= heap.last_recovery_id:
        raise RuntimeError("Drain requires a new recovery generation")
    _recovery_groups(heap, draining=True)
    events = []
    has_replica_pool = False
    for index, owner in enumerate(heap.workspaces):
        if not owner.used or owner.completion_event is None:
            raise RuntimeError("Missing workspace completion event")
        events.append((f"{type(owner).__name__}[{index}]", owner.completion_event))
        if isinstance(owner, MXGradientPool):
            if not owner.prefetch.used or owner.prefetch.consumed is None:
                raise RuntimeError("Missing replica completion event")
            events.append((f"prefetch[{index}]", owner.prefetch.consumed))
            has_replica_pool = True
    if not has_replica_pool:
        raise RuntimeError("No active MX replica pool")
    return events


def _wait_for_events(events, deadline: float) -> None:
    """The last lease on each owner orders previous uses, including across streams."""
    for name, event in events:
        while time.monotonic() < deadline:
            if event.query():
                break
            time.sleep(0.001)
        else:
            raise TimeoutError(f"MegaMoE drain timed out waiting for {name}")
    if time.monotonic() >= deadline:
        raise TimeoutError("MegaMoE drain exceeded its deadline")


def _drain_timeout_seconds() -> float:
    name = "HYPER_MULTICORE_DRAIN_TIMEOUT_SEC"
    value = os.getenv(name, "5")
    try:
        seconds = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number of seconds, got {value!r}") from exc
    if not 0 < seconds <= 1e9:
        raise ValueError(f"{name} must be in (0, 1e9] seconds, got {value!r}")
    return seconds


def drain_root(recovery_id: int) -> None:
    """Close host admission, finish outstanding submissions, then query their completion events."""
    with _recovery_stage(recovery_id, "DrainLocal"):
        _check_recovery_id(recovery_id)
        deadline = time.monotonic() + _drain_timeout_seconds()
        heap = active_heap()
        with _recovery_stage(recovery_id, "FreezeHost"):
            active = submissions.freeze()
        with _recovery_stage(recovery_id, "HostIdle", detail=f" host_active={active}"):
            submissions.wait_idle(deadline)
        with ExitStack() as stack:
            with _recovery_stage(recovery_id, "HeapLock"):
                stack.enter_context(_recovering(heap, timeout=deadline - time.monotonic()))
            with _recovery_stage(recovery_id, "CheckDrainReady"):
                stack.enter_context(_lifecycle._drain_root(deadline))  # pylint: disable=protected-access
                events = _completion_events(heap, recovery_id)
            with _recovery_stage(recovery_id, "WaitEvents", detail=f" events={len(events)}"):
                _wait_for_events(events, deadline)
            heap.drained_for = recovery_id


def retire_root(recovery_id: int) -> None:
    """Retire a whole local Root without waiting for a peer or the old device streams."""
    with _recovery_stage(recovery_id, "AbortLocal"):
        _check_recovery_id(recovery_id)
        heap = active_heap()
        with _recovering(heap):
            if heap.pending_recovery is not None:
                if heap.pending_recovery.recovery_id == recovery_id:
                    return
                raise RuntimeError("A different recovery is still pending")
            if heap.drained_for != recovery_id:
                raise RuntimeError("Local abort requires a successful drain for this generation")
            groups = _recovery_groups(heap)
            signature = _signature(groups)
            snapshot, bindings, agreement = heap.retire()
            for group in groups:
                group.resources.reset_execution()
            heap.drained_for = None
            heap.pending_recovery = _PendingRecovery(recovery_id, snapshot, bindings, signature, agreement)


def rebuild_root(recovery_id: int) -> None:
    """Rebind existing layers to a freshly bootstrapped heap in the frozen order."""
    with _recovery_stage(recovery_id, "Reinitialize"):
        _check_recovery_id(recovery_id)
        heap = active_heap()
        with _recovering(heap):
            pending = heap.pending_recovery
            if pending is None or pending.recovery_id != recovery_id:
                raise RuntimeError("Reinitialize requires a matching local abort")

            def restore(result: _lifecycle._RestartResult, config: dict) -> None:
                """Rebind only if every original group still owns its resources."""
                if _signature(_recovery_groups(heap)) != pending.group_signature:
                    raise RuntimeError("MegaMoE bindings changed during recovery")
                heap.rebind(result, pending.bindings)
                _reset_protocol(heap, config)

            _lifecycle._reinitialize(  # pylint: disable=protected-access
                pending.snapshot, recovery_id, (pending.group_signature, pending.agreement), restore,
            )
            heap.pending_recovery = None
            heap.last_recovery_id = recovery_id
        submissions.resume()
