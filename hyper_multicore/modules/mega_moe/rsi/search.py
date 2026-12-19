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
from .profile import Sample
from .replay import Simulator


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
    groups = defaultdict(list)
    timing = []
    for model, original in zip(models, reference):
        result = model.run(policy) if policy != Policy() else original
        sample = model.sample
        label = sample.labels
        key = tuple(label[k] for k in ("printed_step", "layer", "microbatch_index", "phase"))
        gain = original.end_us - result.end_us
        groups[key].append((sample.measured_us, sample.measured_us - gain))
        timing.append({**label, "measured_us": sample.measured_us, "replay_us": original.end_us,
                           "predicted_us": result.end_us, "saved_us": gain, "cube_end_us": result.cube_us,
                           "combine_end_us": result.combine_us, "tail_us": result.end_us - result.cube_us,
                           "moved": sum(result.owners[i] != original.owners[i] for i in result.owners),
                           "retimed": sum(abs(t - original.spans[i][0]) > 1 for i, (t, _) in result.spans.items())})
    # Keep the measured slowest-rank offset. Anchors on different devices do not share a clock.
    savings = [max(a for a, _ in rows) - max(b for _, b in rows) for rows in groups.values()]
    return {"policy": describe(policy), "median_saved_us": median(savings), "worst_saved_us": min(savings),
                "median_rank_saved_us": median(t["saved_us"] for t in timing), "samples": timing}


def evaluate(samples: list[Sample], candidates: Iterable[Policy] | None = None, *, margin_us: float = 0) -> dict:
    """Rank policies, preserving the default when the advantage is below replay uncertainty."""
    first = samples[0].plan
    for sample in samples:
        if sample.plan["target"] != first["target"] or sample.labels["phase"] != samples[0].labels["phase"]:
            raise ValueError("Evaluate one model and one phase per search")
    models = [Simulator(s) for s in samples]
    reference = [model.run(Policy()) for model in models]
    residuals = [abs(base.end_us - s.measured_us) for base, s in zip(reference, samples)]
    margin = max(margin_us, median(residuals))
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
    best = next((r for r in ranked if r["median_saved_us"] > margin and r["worst_saved_us"] >= -margin), None)
    return {"version": 1, "target": first["target"], "phase": samples[0].labels["phase"],
                "rank_count": len({s.labels["rank"] for s in samples}), "margin_us": margin,
                "selected": best["policy"] if best else {}, "ranked": ranked, "rejected": rejected}


def compare(prediction: dict, reference: Sample, trial: Sample) -> dict:
    """Measure a held-out invocation. The trial's service times never enter the prediction."""
    fields = ("phase", "rank", "layer", "microbatch_index", "printed_step")
    if any(reference.labels[k] != trial.labels[k] for k in fields):
        raise ValueError("Unpaired samples")
    accepted = prediction["target"]
    actual = trial.plan["target"]
    expected = {**accepted, "early_replay_quant_experts": prediction["policy"].get(
        "early_replay_quant_experts", accepted["early_replay_quant_experts"])}
    if accepted != reference.plan["target"] or actual != expected or trial.tasks != reference.tasks:
        raise ValueError("Different numerical path, EP shape or task graph")
    policy = Policy(**prediction["policy"])
    if Policy(**trial.plan["policy"]) != policy:
        raise ValueError("Trial did not bind the predicted policy")
    sim = Simulator(reference)
    base = sim.run(Policy())
    predicted = sim.run(policy)
    gain = base.end_us - predicted.end_us
    observed = reference.measured_us - trial.measured_us
    return {**reference.labels, "baseline_us": reference.measured_us, "measured_us": trial.measured_us,
                "predicted_gain_us": gain, "measured_gain_us": observed, "error_us": gain - observed,
                "same_direction": gain * observed > 0}
