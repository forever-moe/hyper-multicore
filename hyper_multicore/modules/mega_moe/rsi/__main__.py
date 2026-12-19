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
"""Command-line interface for the offline MegaMoE scheduler."""
import argparse
import json
import math
from pathlib import Path

from .policy import Policy
from .profile import Sample, read_json
from .replay import Simulator
from .report import write_report
from .search import evaluate, feedback


def _save(path, data):
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, indent=2, allow_nan=False)


def main() -> None:
    """Evaluate proposals or verify a policy against a paired trial."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", nargs=2, action="append", required=True, metavar=("PLAN", "TRACE"))
    parser.add_argument("--invocation", type=int, help="Select one invocation ID per trace")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this evaluation")
    parser.add_argument("--margin-us", type=float, default=0, help="Minimum saving above simulation noise")
    parser.add_argument("--transport-variation", type=float, default=0,
                        help="Require gains with faster and slower transport, e.g. 0.1 for ±10%%")
    parser.add_argument("--proposals", type=Path, help="JSON array of policy objects instead of the default sweep")
    parser.add_argument("--trial", nargs=2, action="append", metavar=("PLAN", "TRACE"),
                        help="Held-out measurements in the same order as --sample")
    parser.add_argument("--schedule", type=Path, help="Previously exported policy for --trial")
    parser.add_argument("--feedback", type=Path, action="append", default=[],
                        help="Prior paired feedback from the same model, phase and ranks")
    args = parser.parse_args()
    if not math.isfinite(args.margin_us) or args.margin_us < 0:
        parser.error("margin must be finite and non-negative")
    if bool(args.trial) != bool(args.schedule) or (args.trial and len(args.trial) != len(args.sample)):
        parser.error("provide --schedule and one --trial per sample")
    if args.trial and (args.feedback or args.proposals or args.margin_us or args.transport_variation):
        parser.error("feedback, proposals and margin are search options")
    samples = [Sample.load(*paths, args.invocation) for paths in args.sample]
    if args.trial:
        schedule = read_json(args.schedule)
        trials = [Sample.load(*paths, args.invocation) for paths in args.trial]
        records = feedback(schedule, samples, trials)
        args.output.mkdir(parents=True)
        _save(args.output / "feedback.json", records)
        print(json.dumps(records["windows"], indent=2))
        return
    proposals = None if args.proposals is None else [Policy(**p) for p in read_json(args.proposals)]
    results = evaluate(samples, proposals, margin_us=args.margin_us, history=map(read_json, args.feedback),
                       transport_variation=args.transport_variation)
    chosen = results["selected"]
    replay = Simulator(samples[0]).run(Policy(**chosen))
    args.output.mkdir(parents=True)
    _save(args.output / "metrics.json", results)
    _save(args.output / "schedule.json", {"version": 1, "target": results["target"], "policy": chosen})
    write_report(args.output, samples[0], replay, results)
    print(json.dumps({"selected": chosen, "margin_us": results["margin_us"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
