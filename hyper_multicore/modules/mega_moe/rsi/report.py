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
"""Self-contained HTML and Perfetto timelines. No training-time dependencies."""
from collections import Counter
import gzip
from html import escape
import json

from pathlib import Path

from .profile import Sample, worker
from .replay import Replay


def _track(lane):
    kind, core = lane
    if kind == "aic":
        return core, f"Cube {core}"
    return (1 + core % 2) * 1000 + core // 2, f"AIV{core % 2} {core // 2}"


def trace(sample: Sample, predicted: Replay | None = None) -> list[dict]:
    """Retain fixed prologue, queue work, and non-queue reduction as separate spans."""
    events = []
    lanes = {}
    for queue in sample.plan["queues"]:
        lane = worker(queue)
        tid, label = _track(lane)
        lanes.update(dict.fromkeys(queue["tasks"], lane))
        for name, args in (("thread_name", {"name": label}), ("thread_sort_index", {"sort_index": tid})):
            events.append({"ph": "M", "pid": 1, "tid": tid, "name": name, "args": args})

    def _add(name, lane, start, duration, **args):
        events.append({"ph": "X", "pid": 1, "tid": _track(lane)[0], "name": name, "ts": round(start, 3),
                           "dur": round(duration, 3), "args": args})

    spans = sample.spans if predicted is None else predicted.spans
    chain = set() if predicted is None else set(predicted.critical_path())
    for tid, (start, duration) in spans.items():
        task = sample.tasks[tid]
        lane = lanes[tid] if predicted is None else predicted.owners[tid]
        _add(task["stage"], lane, start, duration, task_id=tid, expert=task["expert"], critical=tid in chain)
    for lane, name, start, duration in sample.fixed:
        if predicted is not None and name.startswith("TokenUnpermute"):
            start += predicted.end_us - sample.measured_us
        _add(name, lane, start, duration, fixed=True)
    if predicted is not None:
        for lane, start, duration, tid in predicted.waits:
            _add("ReadyQueueWait", lane, start, duration, next_task=tid)
    return events


def _timeline(events, end):
    """Render every worker on the same time scale."""
    labels = {e["tid"]: e["args"]["name"] for e in events if e["name"] == "thread_name"}
    slots = {tid: i for i, tid in enumerate(sorted(labels))}
    stages = Counter(e["name"] for e in events if e["ph"] == "X" and e["name"] != "ReadyQueueWait")
    palette = ["#12669b", "#ae522b", "#168477", "#714bb5", "#4389bd", "#d19621", "#d05d83", "#7c9340",
               "#9b3d51", "#3b5780", "#329dbe", "#976a49", "#667084", "#0e5455", "#73496e", "#917413"]
    colors = {stage: palette[i % len(palette)] for i, stage in enumerate(sorted(stages))}
    rows = []
    legend = "".join(f'<span style="border-color:{c}">{escape(k)}</span>' for k, c in colors.items())
    for tid in sorted(labels):
        y = 25 + 9 * slots[tid]
        if slots[tid] % 4 == 0:
            rows.append(f'<text x="0" y="{y+8}">{labels[tid]}</text>')
        rows.append(f'<path stroke="#edf1f6" d="M70 {y+8}h1400"/>')
    for index in range(11):
        x = 70 + index * 140
        rows.append(f'<text x="{x-10}" y="15">{index*end/10000:.2f}</text>')
    for e in events:
        if e["ph"] != "X" or e["name"] not in colors:
            continue
        x, y = 70 + 1400 * e["ts"] / end, 25 + 9 * slots[e["tid"]]
        w = max(.15, 1400 * e["dur"] / end)
        title = escape(f'{labels[e["tid"]]} · {e["name"]} · {e["ts"]:.1f} + {e["dur"]:.1f} μs')
        rows.append(f'<rect fill="{colors[e["name"]]}" x="{x:.2f}" y="{y}" width="{w:.2f}" height="8">'
                    f'<title>{title}</title></rect>')
    return f'<div>{legend}</div><svg viewBox="0 0 1510 {len(slots)*9+30}">{"".join(rows)}</svg>'


def _stress_summary(row):
    if not row["scenarios"]:
        return "—"
    return " / ".join(f'{probe["scale"]:.2f}× {probe["median_saved_us"]:.1f}' if "error" not in probe
                      else "infeasible" for probe in row["scenarios"])


def _service_summary(diagnostic):
    """Compare scheduled work and the busiest worker for each physical group."""
    rows = []
    for lane in ("Cube", "AIV0", "AIV1"):
        if lane not in diagnostic["measured"]:
            continue
        fields = []
        for key in ("measured", "predicted"):
            numbers = diagnostic[key][lane]
            fields.append(f'<td>{numbers["service_fraction"]:.1%}</td><td>{numbers["busiest_us"]:.1f}</td>')
        rows.append(f'<tr><td>{lane}</td>{"".join(fields)}</tr>')
    return "".join(rows)


def write_report(directory: Path, sample: Sample, replay: Replay, results: dict) -> None:
    """Render the first reference and its prediction on a common time axis."""
    plots = []
    end = max(sample.measured_us, replay.end_us)
    for tag, label, run in (("reference", "Measured", None), ("prediction", "Predicted", replay)):
        events = trace(sample, run)
        with gzip.open(directory / (tag + ".json.gz"), "wt", encoding="utf-8") as out:
            json.dump({"traceEvents": events}, out)
        elapsed = sample.measured_us if run is None else run.end_us
        plots.append(f"<h2>{label} · {elapsed / 1000:.3f} ms</h2>" + _timeline(events, end))
    rows = "".join(f'<tr><td>{escape(json.dumps(row["policy"]))}</td>'
                   f'<td>{row["median_saved_us"]:.1f}</td><td>{row["worst_saved_us"]:.1f}</td>'
                   f'<td>{row["median_rank_saved_us"]:.1f}</td><td>{_stress_summary(row)}</td></tr>'
                   for row in results["ranked"])
    html = f"""<!doctype html><meta charset="utf-8"><title>MegaMoE offline schedule</title>
<style>body{{font:16px system-ui;margin:3% auto;width:94%;max-width:1600px;color:#18324b}}
table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:7px;border-bottom:1px solid #dae4ee}}
span{{display:inline-block;font:12px monospace;border-left:10px solid;margin:4px;padding-left:4px}}
svg{{width:100%;font:11px monospace;fill:#203550}}code{{color:#156471}}</style>
<h1>MegaMoE · {escape(results["phase"])} · {results["rank_count"]} rank(s)</h1>
<p>Recommended schedule <code>{escape(json.dumps(results["selected"]))}</code>.
Selection margin {results["margin_us"]:.1f} μs. Empty policy retains the original schedule.</p>
<p>Measured service times and fixed Dispatch arrival estimates feed a rank-local queue model.
Combine uses the observed residual delay. Network contention and end-to-end training gains require measurement.</p>
<table><tr><th>Policy</th><th>Median slowest rank saving (μs)</th><th>Worst saving (μs)</th>
<th>Median rank saving (μs)</th><th>Transport scale / median saving (μs)</th></tr>{rows}</table>
<h2>First sample · worker queues</h2>
<p>Service share counts scheduled task time across participating workers over the window.
It excludes queue waits and fixed stages. It is not a hardware utilization counter.</p>
<table><tr><th>Group</th><th>Measured share</th><th>Max service (μs)</th>
<th>Predicted share</th><th>Max service (μs)</th></tr>{_service_summary(results["diagnostics"][0])}</table>
<p>First sample · {escape(str(sample.labels))}. Horizontal axis in ms. Hover over a task for timing.</p>
{"".join(plots)}"""
    (directory / "comparison.html").write_text(html, encoding="utf-8")
