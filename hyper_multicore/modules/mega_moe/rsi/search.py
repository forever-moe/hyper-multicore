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
"""Evaluate constrained proposals on paired profiles without changing a running job."""
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict
from statistics import median

from .policy import Policy
from .profile import Sample, worker
from .replay import Simulator
from .snapshot import compile_queues

_INVOCATION = ("printed_step", "layer", "microbatch_index", "phase")


def _scope(plan):
    return {k: plan.get(k) for k in ("target", "cores", "source_bound", "receive_capacity")}


def _paired(rows):
    """Aggregate only within an invocation. All windows must cover the same ranks."""
    groups = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in _INVOCATION)
        if row["rank"] in groups[key]:
            raise ValueError("Duplicate rank within a sample window")
        groups[key][row["rank"]] = row
    ranks = next(iter(groups.values())).keys()
    if any(group.keys() != ranks for group in groups.values()):
        raise ValueError("Rank coverage differs across sample windows")
    return [list(group.values()) for group in groups.values()]


def _gain(group, saving):
    baseline = max(r["baseline_us"] for r in group)
    return baseline - max(r["baseline_us"] - r[saving] for r in group)


def proposals(plan: dict) -> Iterable[Policy]:
    """Probe individual changes and a small joint sweep before considering more expensive variants."""
    phase = plan["schedule"]["phase"]
    model = plan["target"]
    experts = model["num_experts"] // model["ep_size"]
    for lead in range(min(4, experts)):
        yield Policy(**{phase + "_lead": lead})
    if phase != "backward":
        return
    if plan["schedule"].get("input_replay") == "restore_x_during_dx":
        yield Policy(weight_order="dw1")
        yield Policy(weight_order="dw2")
    if (model["backward_dispatch_dtype"] == "bf16" and model["early_replay_quant_experts"]
            and plan["schedule"].get("vector_tasks_moved")):
        for count in sorted({1, experts, *range(2, experts, max(1, experts // 8))}):
            yield Policy(early_replay_quant_experts=count)
            yield Policy(early_replay_quant_experts=count, gradient_lead=0)


def describe(policy: Policy) -> dict:
    """Write only explicit changes to the portable file."""
    return {k: v for k, v in asdict(policy).items() if v not in (None, "default")}


def _candidate(models, reference, policy):
    """Estimate a paired delta, retaining the slowest sampled rank per invocation."""
    timing = []
    for model, original in zip(models, reference):
        result = model.run(policy) if policy != Policy() else original
        sample = model.sample
        label = sample.labels
        gain = original.end_us - result.end_us
        timing.append({
            **label, "baseline_us": sample.measured_us, "replay_us": original.end_us,
            "predicted_us": result.end_us, "saved_us": gain, "cube_end_us": result.cube_us,
            "combine_end_us": result.combine_us, "tail_us": result.end_us - result.cube_us,
            "moved": sum(result.owners[i] != original.owners[i] for i in result.owners),
            "retimed": sum(abs(t - original.spans[i][0]) > 1 for i, (t, _) in result.spans.items()),
        })
    # Devices do not share a clock. Keep each rank's measured offset from its local simulation.
    savings = [_gain(group, "saved_us") for group in _paired(timing)]
    return {
        "policy": describe(policy), "median_saved_us": median(savings), "worst_saved_us": min(savings),
        "median_rank_saved_us": median(t["saved_us"] for t in timing), "samples": timing,
    }


def feedback(schedule: dict, samples: list[Sample], trials: list[Sample]) -> dict:
    """Keep trial observations external to the rank-local model and calibrate its decision margin."""
    if not samples or len(samples) != len(trials):
        raise ValueError("Provide a trial for every sample")
    records = [compare(schedule, a, b) for a, b in zip(samples, trials)]
    scope = _scope(samples[0].plan)
    phase = records[0]["phase"]
    if any(_scope(s.plan) != scope or s.labels["phase"] != phase for s in samples):
        raise ValueError("Incompatible trial windows")
    windows = []
    for group in _paired(records):
        predicted = _gain(group, "predicted_gain_us")
        observed = _gain(group, "measured_gain_us")
        windows.append({
            **{k: group[0][k] for k in _INVOCATION}, "predicted_gain_us": predicted,
            "measured_gain_us": observed, "error_us": predicted - observed,
        })
    return {
        "version": 1, "scope": scope, "phase": phase, "policy": schedule["policy"], "windows": windows,
        "ranks": sorted({r["rank"] for r in records}), "samples": records,
    }


def _uncertainty(samples, history):
    errors = []
    for trial in history:
        if (trial["version"] != 1 or trial["scope"] != _scope(samples[0].plan)
                or trial["phase"] != samples[0].labels["phase"]
                or trial["ranks"] != sorted({s.labels["rank"] for s in samples})):
            raise ValueError("Feedback scope, phase or rank coverage differs from samples")
        errors.extend(abs(w["error_us"]) for w in trial["windows"])
    return median(errors) if errors else 0


def _stress(models, ranked, variation):
    """Re-evaluate against each scenario's own baseline without fitting to trial data."""
    for row in ranked:
        row["scenarios"] = []
    if not variation:
        return
    for factor in (1 - variation, 1 + variation):
        alternate = [model.with_transport_scale(factor) for model in models]
        reference = [model.run(Policy()) for model in alternate]
        for row in ranked:
            try:
                stats = _candidate(alternate, reference, Policy(**row["policy"]))
                row["scenarios"].append({
                    "scale": factor, "median_saved_us": stats["median_saved_us"],
                    "worst_saved_us": stats["worst_saved_us"],
                })
            except ValueError as error:
                row["scenarios"].append({"scale": factor, "error": str(error)})


def _stable(row, margin):
    return all("error" not in r and r["median_saved_us"] > margin and r["worst_saved_us"] >= -margin
               for r in [row, *row["scenarios"]])


def _resources(spans, owners, elapsed):
    groups = defaultdict(lambda: defaultdict(float))
    for tid, (_, duration) in spans.items():
        kind, core = owners[tid]
        group = "Cube" if kind == "aic" else f"AIV{core % 2}"
        groups[group][core] += duration
    return {group: {"workers": len(times), "busiest_us": max(times.values()),
                    "service_fraction": sum(times.values()) / (len(times) * elapsed)}
            for group, times in groups.items()}


def _diagnose(sample, result):
    """Summarize resource balance and critical work without exporting task timings again."""
    lanes = {i: worker(q) for q in sample.plan["queues"] for i in q["tasks"]}
    stages = defaultdict(float)
    for tid in result.critical_path():
        stages[sample.tasks[tid]["stage"]] += result.spans[tid][1]
    report = {
        **sample.labels, "measured": _resources(sample.spans, lanes, sample.measured_us),
        "predicted": _resources(result.spans, result.owners, result.end_us),
        "critical_service_us": dict(stages),
    }
    if sample.workload:
        local = sample.plan["target"]["num_experts"] // sample.plan["target"]["ep_size"]
        received = sample.workload["combine_rows"]
        report["rows_per_expert"] = [sum(received[i::local]) for i in range(local)]
        report["sent_rows"] = sum(sample.workload["dispatch_rows"])
    return report


def evaluate(samples: list[Sample], candidates: Iterable[Policy] | None = None, *,
             margin_us: float = 0, history: Iterable[dict] = (), transport_variation: float = 0) -> dict:
    """Rank policies, preserving the default when the advantage is below replay uncertainty."""
    if not 0 <= transport_variation < 1:
        raise ValueError("Transport variation must be in [0, 1)")
    if not samples:
        raise ValueError("Missing baseline samples")
    first = samples[0].plan
    for sample in samples:
        if Policy(**sample.plan.get("policy", {})) != Policy():
            raise ValueError("Use unmodified baseline queues as search input")
        if _scope(sample.plan) != _scope(first) or sample.labels["phase"] != samples[0].labels["phase"]:
            raise ValueError("Evaluate one model and one phase per search")
    models = [Simulator(s) for s in samples]
    reference = [model.run(Policy()) for model in models]
    residuals = [abs(base.end_us - s.measured_us) for base, s in zip(reference, samples)]
    holdout = _uncertainty(samples, history)
    margin = max(margin_us, median(residuals), holdout)
    if candidates is None:
        candidates = proposals(first)
    ranked, rejected = [], []
    for policy in dict.fromkeys([Policy(), *candidates]):
        try:
            ranked.append(_candidate(models, reference, policy))
        except ValueError as error:
            if policy == Policy():
                raise
            rejected.append({"policy": describe(policy), "reason": str(error)})
    ranked.sort(key=lambda row: (-row["median_saved_us"], -row["worst_saved_us"], len(row["policy"])))
    _stress(models, ranked, transport_variation)
    selected = next((r["policy"] for r in ranked if _stable(r, margin)), {})
    diagnostics = [_diagnose(model.sample, model.run(Policy(**selected)) if selected else original)
                   for model, original in zip(models, reference)]
    return {
        "version": 1, "target": first["target"], "phase": samples[0].labels["phase"],
        "rank_count": len({s.labels["rank"] for s in samples}), "margin_us": margin,
        "replay_error_us": median(residuals), "holdout_error_us": holdout,
        "selected": selected, "ranked": ranked, "rejected": rejected, "diagnostics": diagnostics,
    }


def compare(prediction: dict, reference: Sample, trial: Sample) -> dict:
    """Measure a held-out invocation. The trial's service times never enter the prediction."""
    fields = ("phase", "rank", "layer", "microbatch_index", "printed_step")
    if any(reference.labels[k] != trial.labels[k] for k in fields):
        raise ValueError("Unpaired samples")
    if Policy(**reference.plan.get("policy", {})) != Policy():
        raise ValueError("Expected unmodified baseline queues")
    if prediction["version"] != 1:
        raise ValueError("Unsupported schedule version")
    for field in ("shared_rows", "dispatch_rows", "combine_rows"):
        if (reference.workload or {}).get(field) != (trial.workload or {}).get(field):
            raise ValueError(f"Unpaired workload: {field}")
    if any(reference.plan.get(k) != trial.plan.get(k) for k in ("cores", "source_bound", "receive_capacity")):
        raise ValueError("Incompatible rank geometry")
    accepted = prediction["target"]
    actual = trial.plan["target"]
    policy = Policy(**prediction["policy"])
    expected = {**accepted}
    if policy.early_replay_quant_experts is not None:
        expected["early_replay_quant_experts"] = policy.early_replay_quant_experts
    if accepted != reference.plan["target"] or actual != expected or trial.tasks != reference.tasks:
        raise ValueError("Different numerical path, EP shape or task graph")
    if Policy(**trial.plan["policy"]) != policy:
        raise ValueError("Trial did not bind the predicted policy")
    if compile_queues(reference.plan, policy) != trial.plan["queues"]:
        raise ValueError("Trial worker queues differ from offline prediction")
    sim = Simulator(reference)
    base = sim.run(Policy())
    predicted = sim.run(policy)
    gain = base.end_us - predicted.end_us
    observed = reference.measured_us - trial.measured_us
    return {
        **reference.labels, "baseline_us": reference.measured_us, "measured_us": trial.measured_us,
        "predicted_gain_us": gain, "measured_gain_us": observed, "error_us": gain - observed,
        "same_direction": gain * observed > 0, "workload_verified": reference.workload is not None,
    }
