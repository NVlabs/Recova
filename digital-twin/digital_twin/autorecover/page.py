# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write the HTML report of a failure-discovery and recovery run.

`render(data)` turns the summary dictionary assembled by `report.collect`
into one self-contained page: what was perturbed, which failure modes appeared, a
clip of each failure next to a clip of its recovery, the saved solution and how the
task fares with and without the recoveries. The page needs no network access; the
clips and posters are plain files next to it (``media/``).
"""

from __future__ import annotations

import html
import math
from pathlib import Path

__all__ = ["LABELS", "render", "write_report"]

# Failure labels: (single-letter code used in the outcome grid, title, one-line meaning).
LABELS = {
    "ok": ("\N{CHECK MARK}", "Succeeded", "The object ended where the original run puts it."),
    "missed_grasp": ("M", "Missed grasp", "The gripper closed without touching the object."),
    "obstructed": (
        "O",
        "Obstructed",
        "The gripper met another object first and never reached its target.",
    ),
    "failed_lift": ("L", "Failed lift", "The gripper touched the object but did not lift it."),
    "dropped": ("D", "Dropped", "The object was lifted and lost before the release."),
    "not_released": (
        "N",
        "Not released",
        "The object was carried but still touched the gripper afterwards.",
    ),
    "misplaced": ("P", "Misplaced", "The object was carried and released away from its goal."),
    "toppled": ("T", "Toppled", "The object was released in the wrong orientation."),
    "skipped": ("\N{EN DASH}", "Not attempted", "The phase did not run."),
}

CSS = """
:root {
  --bg: #f2f5f3; --surface: #ffffff; --sunken: #e7ece9; --ink: #15201d; --muted: #55635f;
  --line: #d3dcd8; --accent: #0a7a6d; --ok: #1a7446; --ok-bg: #dcf0e4; --warn: #7d5600;
  --warn-bg: #f6ebcd; --bad: #a53125; --bad-bg: #f8e0dc; --info: #2f4fa8; --info-bg: #e1e8fa;
  --video-bg: #0b0f0e;
  --font-display: "Barlow Condensed", "Arial Narrow", "Helvetica Neue", sans-serif;
  --font-body: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #0e1413; --surface: #161e1c; --sunken: #1e2927; --ink: #e5edea; --muted: #9aaaa5;
    --line: #2b3734; --accent: #45c4b1; --ok: #63d49c; --ok-bg: #173527; --warn: #e6b855;
    --warn-bg: #3a2f12; --bad: #ff9082; --bad-bg: #40201c; --info: #9bb3f6; --info-bg: #1c2747;
    --video-bg: #050807; color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #0e1413; --surface: #161e1c; --sunken: #1e2927; --ink: #e5edea; --muted: #9aaaa5;
  --line: #2b3734; --accent: #45c4b1; --ok: #63d49c; --ok-bg: #173527; --warn: #e6b855;
  --warn-bg: #3a2f12; --bad: #ff9082; --bad-bg: #40201c; --info: #9bb3f6; --info-bg: #1c2747;
  --video-bg: #050807; color-scheme: dark;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font-family: var(--font-body); font-size: 15px; line-height: 1.5; }
.wrap { max-width: 1180px; margin: 0 auto; padding-block: 28px 64px;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
  display: flex; flex-direction: column; gap: 40px; }
h1, h2, h3, h4, p, ul, dl, dd, figure, pre { margin: 0; }
ul { padding: 0; list-style: none; }
a { color: var(--accent); }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.top { display: flex; flex-direction: column; gap: 12px; }
.eyebrow { font-family: var(--font-mono); font-size: 12px; color: var(--muted); overflow-wrap: anywhere; }
h1 { font-family: var(--font-display); font-weight: 600; font-size: clamp(34px, 6vw, 54px); line-height: 1.03; text-wrap: balance; }
h2 { font-family: var(--font-display); font-weight: 600; font-size: 28px; line-height: 1.1; text-wrap: balance; }
h3 { font-family: var(--font-display); font-weight: 600; font-size: 23px; line-height: 1.15; }
h4, .sub { font-size: 11px; letter-spacing: 0.07em; text-transform: uppercase; color: var(--muted); font-weight: 600; }
.lede, .note { max-width: 72ch; color: var(--muted); }
.note { font-size: 14px; }
section { display: flex; flex-direction: column; gap: 14px; min-width: 0; }
.facts { display: flex; flex-wrap: wrap; gap: 12px 32px; padding-top: 14px; border-top: 1px solid var(--line); }
.fact { display: flex; flex-direction: column; gap: 2px; }
.fact dt { font-size: 11px; letter-spacing: 0.07em; text-transform: uppercase; color: var(--muted); }
.fact dd { font-family: var(--font-mono); font-size: 22px; font-variant-numeric: tabular-nums; }
.fact dd small { font-size: 13px; color: var(--muted); }
.pill { display: inline-block; padding: 1px 9px; border-radius: 999px; font-size: 12.5px; font-weight: 600; white-space: nowrap; }
.pill.ok { color: var(--ok); background: var(--ok-bg); }
.pill.warn { color: var(--warn); background: var(--warn-bg); }
.pill.bad { color: var(--bad); background: var(--bad-bg); }
.pill.info { color: var(--info); background: var(--info-bg); }
.panel { background: var(--surface); border: 1px solid var(--line); border-radius: 6px; min-width: 0; }
.panel-body { display: flex; flex-direction: column; gap: 14px; padding: 16px; min-width: 0; }
.table-wrap { overflow-x: auto; background: var(--surface); border: 1px solid var(--line); border-radius: 6px; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { padding: 8px 12px; text-align: left; vertical-align: top; border-bottom: 1px solid var(--line); }
tbody tr:last-child td, tbody tr:last-child th { border-bottom: 0; }
thead th { font-size: 11px; letter-spacing: 0.07em; text-transform: uppercase; color: var(--muted); font-weight: 600; white-space: nowrap; }
td.num, th.num { font-family: var(--font-mono); font-variant-numeric: tabular-nums; text-align: right; white-space: nowrap; }
.mono { font-family: var(--font-mono); font-size: 12.5px; overflow-wrap: anywhere; }
.split { display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 6fr); gap: 20px; align-items: start; }
.plot svg { display: block; width: 100%; height: auto; }
.plot text { font-family: var(--font-mono); font-size: 11px; fill: var(--muted); }
.legend { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 13px; color: var(--muted); }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.grid-table { min-width: 860px; }
.grid-table td, .grid-table th { padding: 4px 7px; vertical-align: middle; }
.grid-table td:nth-child(2) { white-space: nowrap; }
.grid-table th.ph { white-space: normal; text-align: center; line-height: 1.25; }
.grid-table td.c { text-align: center; }
.cell { display: inline-flex; align-items: center; justify-content: center; width: 24px; height: 22px; border-radius: 3px;
  font-family: var(--font-mono); font-size: 12px; font-weight: 500; }
.cell.ok { color: var(--ok); background: var(--ok-bg); }
.cell.fail { color: var(--bad); background: var(--bad-bg); }
.cell.rec { color: var(--info); background: var(--info-bg); }
.cell.skip { color: var(--muted); background: var(--sunken); }
.cell.after { opacity: 0.45; }
.gap-left { border-left: 1px solid var(--line); }
.mode { display: flex; flex-direction: column; gap: 14px; padding: 18px 16px; }
.mode + .mode { border-top: 1px solid var(--line); }
.mode-head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 6px 14px; }
.clips { display: grid; grid-template-columns: minmax(0, 1fr); gap: 16px; }
.clips figure { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.clips video, .clips img { display: block; width: 100%; max-width: 100%; aspect-ratio: 8 / 3; object-fit: contain; background: var(--video-bg); border-radius: 3px; }
.clips .empty { display: flex; align-items: center; justify-content: center; aspect-ratio: 8 / 1; padding: 16px; text-align: center;
  background: var(--sunken); color: var(--muted); border-radius: 3px; font-size: 14px; }
figcaption { font-size: 13px; color: var(--muted); }
figcaption b { color: var(--ink); font-weight: 600; }
details { border: 1px solid var(--line); border-radius: 4px; }
summary { padding: 7px 12px; cursor: pointer; font-size: 13.5px; }
pre.code { overflow-x: auto; padding: 12px; background: var(--sunken); font-family: var(--font-mono); font-size: 12.5px; line-height: 1.55; white-space: pre; }
.findings { display: flex; flex-direction: column; gap: 10px; max-width: 78ch; }
.findings li { padding-left: 16px; position: relative; }
.findings li::before { content: ""; position: absolute; left: 0; top: 0.62em; width: 6px; height: 6px; background: var(--warn); border-radius: 50%; }
@media (max-width: 760px) { .split { grid-template-columns: minmax(0, 1fr); } h2 { font-size: 25px; } }
"""

FONT_LINK = (
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600'
    '&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap">'
)


def esc(value):
    return html.escape(str(value), quote=True)


def _fraction(pair):
    done, total = pair
    return f"{done}<small> of {total}</small>"


def _pill(text, tone):
    return f'<span class="pill {tone}">{esc(text)}</span>'


def _label_title(label):
    return LABELS.get(label, ("?", label.replace("_", " ").capitalize(), ""))[1]


def _cell(phase, recovered_view=False):
    """One box of the outcome grid."""
    label = phase.get("label", "skipped")
    code = LABELS.get(label, ("?",))[0]
    title = _label_title(label)
    if label == "ok":
        tone = "ok"
    elif label == "skipped":
        tone = "skip"
    else:
        tone = "fail"
    if recovered_view and phase.get("recovered"):
        tone, code = "rec", "R"
        title = f"Recovered after: {_label_title(phase.get('failure_label', label)).lower()}"
    detail = phase.get("mode") or ""
    tip = f"{title}{' (' + detail + ')' if detail else ''}"
    if phase.get("secondary") and not recovered_view:
        tone += " after"
        tip += "; an earlier grasp of this run had already failed"
    return f'<span class="cell {tone}" title="{esc(tip)}">{esc(code)}</span>'


def _scatter(trials):
    """Shift of the whole rack in each trial, marked by how the trial ended."""
    points = [t for t in trials if t["perturbation"]["kind"] in ("group", "nominal")]
    if len(points) < 2:
        return ""
    reach = max(
        [10.0]
        + [
            max(abs(1000 * t["perturbation"]["dx"]), abs(1000 * t["perturbation"]["dy"]))
            for t in points
        ]
    )
    span = 10.0 * math.ceil(reach * 1.15 / 10.0)
    size, pad = 360.0, 34.0
    scale = (size - 2 * pad) / (2 * span)

    def sx(x_mm):
        return pad + (x_mm + span) * scale

    def sy(y_mm):
        return size - pad - (y_mm + span) * scale

    parts = [
        f'<svg viewBox="0 0 {size:.0f} {size:.0f}" role="img" aria-label="Rack shift of each trial and how the trial ended">'
    ]
    for radius in (5, 10, 20, 40, 80):
        if radius > span:
            break
        parts.append(
            f'<circle cx="{sx(0):.1f}" cy="{sy(0):.1f}" r="{radius * scale:.1f}" fill="none" stroke="var(--line)" stroke-width="1"/>'
            f'<text x="{sx(0.7071 * radius) + 3:.1f}" y="{sy(-0.7071 * radius) + 11:.1f}">{radius} mm</text>'
        )
    parts.append(
        f'<line x1="{sx(-span):.1f}" y1="{sy(0):.1f}" x2="{sx(span):.1f}" y2="{sy(0):.1f}" stroke="var(--line)" stroke-width="1"/>'
        f'<line x1="{sx(0):.1f}" y1="{sy(-span):.1f}" x2="{sx(0):.1f}" y2="{sy(span):.1f}" stroke="var(--line)" stroke-width="1"/>'
        f'<text x="{size - 4:.1f}" y="{sy(0) - 6:.1f}" text-anchor="end">shift along x</text>'
        f'<text x="{sx(0) + 6:.1f}" y="{pad - 14:.1f}">shift along y</text>'
    )
    for trial in points:
        p = trial["perturbation"]
        x, y = sx(1000 * p["dx"]), sy(1000 * p["dy"])
        tip = esc(f"Trial {trial['index']}: {p['label']}")
        if trial["open_loop"]["success"]:
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="var(--ok)" stroke="var(--surface)" stroke-width="2"><title>{tip}: succeeds as recorded</title></circle>'
            )
        elif trial.get("recovered") and trial["recovered"]["success"]:
            parts.append(
                f'<rect x="{x - 4.5:.1f}" y="{y - 4.5:.1f}" width="9" height="9" transform="rotate(45 {x:.1f} {y:.1f})" fill="var(--info)" stroke="var(--surface)" stroke-width="2"><title>{tip}: succeeds with recoveries</title></rect>'
            )
        else:
            parts.append(
                f'<g stroke="var(--bad)" stroke-width="2.4" stroke-linecap="round"><title>{tip}: still fails</title>'
                f'<line x1="{x - 4:.1f}" y1="{y - 4:.1f}" x2="{x + 4:.1f}" y2="{y + 4:.1f}"/><line x1="{x - 4:.1f}" y1="{y + 4:.1f}" x2="{x + 4:.1f}" y2="{y - 4:.1f}"/></g>'
            )
    parts.append("</svg>")
    legend = (
        '<div class="legend">'
        '<span><svg width="14" height="14" aria-hidden="true"><circle cx="7" cy="7" r="5" fill="var(--ok)"/></svg>Succeeds as recorded</span>'
        '<span><svg width="14" height="14" aria-hidden="true"><rect x="2.5" y="2.5" width="9" height="9" transform="rotate(45 7 7)" fill="var(--info)"/></svg>Succeeds with recoveries</span>'
        '<span><svg width="14" height="14" aria-hidden="true"><g stroke="var(--bad)" stroke-width="2.4" stroke-linecap="round"><line x1="3" y1="3" x2="11" y2="11"/><line x1="3" y1="11" x2="11" y2="3"/></g></svg>Still fails</span>'
        "</div>"
    )
    return f'<div class="plot">{"".join(parts)}</div>{legend}'


def _outcome_grid(data):
    phases = data["phases"]
    has_recovered = any(t.get("recovered") for t in data["trials"])
    head = "".join(
        f'<th class="ph">{"<br>".join(esc(w) for w in p["object"].split("_"))}</th>' for p in phases
    )
    rows = []
    for trial in data["trials"]:
        p = trial["perturbation"]
        open_cells = "".join(
            f'<td class="c">{_cell(ph)}</td>' for ph in trial["open_loop"]["phases"]
        )
        open_result = (
            _pill("done", "ok") if trial["open_loop"]["success"] else _pill("fails", "bad")
        )
        row = (
            f'<td class="num">{trial["index"]}</td><td>{esc(p["label"])}</td>'
            f'<td class="num">{p.get("shift_mm", 0):.0f} mm</td>{open_cells}<td>{open_result}</td>'
        )
        if has_recovered:
            rec = trial.get("recovered")
            if rec:
                cells = "".join(
                    f'<td class="c{" gap-left" if i == 0 else ""}">{_cell(ph, True)}</td>'
                    for i, ph in enumerate(rec["phases"])
                )
                result = _pill("done", "ok") if rec["success"] else _pill("fails", "bad")
            else:
                cells = f'<td class="gap-left" colspan="{len(phases)}"></td>'
                result = ""
            row += f"{cells}<td>{result}</td>"
        rows.append(f"<tr>{row}</tr>")
    span = len(phases) + 1
    group_head = (
        f'<th colspan="3"></th><th colspan="{span}">Recorded actions replayed as they are</th>'
    )
    sub_head = f'<th class="num">Trial</th><th>What moved</th><th class="num">Shift</th>{head}<th>Task</th>'
    if has_recovered:
        group_head += (
            f'<th class="gap-left" colspan="{span}">Same layout with the saved recoveries</th>'
        )
        sub_head += head.replace('<th class="ph">', '<th class="ph gap-left">', 1) + "<th>Task</th>"
    codes = "".join(
        f'<span><span class="cell {"ok" if key == "ok" else "skip" if key == "skipped" else "fail"}">{esc(code)}</span>{esc(title)}</span>'
        for key, (code, title, _) in LABELS.items()
    )
    codes += '<span><span class="cell rec">R</span>Failed, then recovered</span>'
    codes += '<span><span class="cell fail after">L</span>Faded: after an earlier failure in the same run</span>'
    return (
        f'<div class="table-wrap"><table class="grid-table"><thead><tr>{group_head}</tr><tr>{sub_head}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div><div class="legend">{codes}</div>'
    )


def _mode_summary_table(modes):
    rows = []
    for mode in modes:
        solution = mode.get("solution")
        if solution and solution.get("total"):
            good = solution["passed"] >= max(1, math.ceil(0.5 * solution["total"]))
            tone = "ok" if solution["passed"] == solution["total"] else "warn" if good else "bad"
            status = _pill(f"recovered {solution['passed']} of {solution['total']}", tone)
            source = esc(solution.get("source", ""))
        else:
            status, source = _pill("no solution", "bad"), ""
        rows.append(
            f'<tr><th scope="row"><a href="#{esc(mode["anchor"])}">{esc(mode["title"])}</a></th>'
            f'<td class="num">{mode["count"]}</td><td class="num">{len(mode["trials"])}</td>'
            f"<td>{esc(mode.get('first_seen', ''))}</td><td>{status}</td><td>{source}</td></tr>"
        )
    return (
        '<div class="table-wrap"><table><thead><tr><th>Failure mode</th><th class="num">Cases</th>'
        '<th class="num">Layouts</th><th>Smallest change that causes it</th><th>Recovery</th><th>Written by</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _clip(path, poster, caption, missing):
    if path:
        poster_attr = f' poster="{esc(poster)}"' if poster else ""
        media = f'<video controls muted playsinline preload="metadata"{poster_attr} src="{esc(path)}"></video>'
    elif poster:
        media = f'<img src="{esc(poster)}" alt="">'
    else:
        media = f'<div class="empty">{esc(missing)}</div>'
    return f"<figure>{media}<figcaption>{caption}</figcaption></figure>"


def _mode_block(mode):
    solution = mode.get("solution")
    if solution and solution.get("total"):
        tone = (
            "ok"
            if solution["passed"] == solution["total"]
            else "warn"
            if solution["passed"]
            else "bad"
        )
        status = _pill(f"recovered {solution['passed']} of {solution['total']} cases", tone)
    else:
        status = _pill("no solution yet", "bad")
    failure_caption = f"<b>Failure.</b> {esc(mode.get('failure_caption', ''))}"
    recovery_caption = f"<b>Recovery.</b> {esc(mode.get('recovery_caption', ''))}"
    clips = _clip(
        mode.get("failure_clip"),
        mode.get("failure_poster"),
        failure_caption,
        "No clip was rendered for this failure.",
    ) + _clip(
        mode.get("recovery_clip"),
        mode.get("recovery_poster"),
        recovery_caption,
        mode.get("unsolved_reason") or "No recovery clip: this mode has no working solution yet.",
    )
    parts = [
        f'<div class="mode-head"><h3>{esc(mode["title"])}</h3>{status}<span class="mono">{esc(mode["id"])}</span></div>',
        f'<p class="note">{esc(mode.get("detection", ""))}</p>',
        f'<div class="clips">{clips}</div>',
    ]
    if solution:
        parts.append(
            f"<div><h4>Saved solution</h4><p>{esc(solution.get('description', ''))}</p>"
            f'<p class="mono">{esc(solution.get("file", ""))}</p></div>'
        )
        if solution.get("code"):
            parts.append(
                f'<details><summary>Show the solution code</summary><pre class="code">{esc(solution["code"])}</pre></details>'
            )
    elif mode.get("unsolved_reason"):
        parts.append(
            f"<div><h4>Why there is no solution</h4><p>{esc(mode['unsolved_reason'])}</p></div>"
        )
    cases = mode.get("cases") or []
    if cases:
        rows = []
        for case in cases:
            result = case.get("result", "not_run")
            tone = {"recovered": "ok", "failed": "bad"}.get(result, "info")
            text = {"recovered": "recovered", "failed": "not recovered", "not_run": "not run"}.get(
                result, result
            )
            rows.append(
                f'<tr><td class="num">{case["trial"]}</td><td>{esc(case.get("perturbation", ""))}</td>'
                f"<td>{_pill(text, tone)}</td><td>{esc(case.get('reason', ''))}</td></tr>"
            )
        parts.append(
            '<details><summary>Every case of this mode</summary><div class="table-wrap" style="border:0;border-radius:0">'
            '<table><thead><tr><th class="num">Trial</th><th>Layout change</th><th>Recovery result</th><th>Detail</th></tr></thead>'
            f"<tbody>{''.join(rows)}</tbody></table></div></details>"
        )
    return f'<article class="mode" id="{esc(mode["anchor"])}">{"".join(parts)}</article>'


def render(data, *, artifact=False):
    """The page as HTML text; `artifact=True` leaves out the document wrapper."""
    summary = data["summary"]
    facts = [
        ("Layouts tried", str(len(data["trials"]))),
        ("Task done as recorded", _fraction(summary["open_loop_success"])),
    ]
    if summary.get("recovered_success"):
        facts.append(("Task done with recoveries", _fraction(summary["recovered_success"])))
    facts += [
        ("Failure modes found", str(summary["modes_total"])),
        (
            "Modes with a working recovery",
            _fraction((summary["modes_solved"], summary["modes_total"])),
        ),
    ]
    if summary.get("phase_failures_total"):
        facts.append(
            (
                "Failed steps recovered",
                _fraction((summary["phase_failures_recovered"], summary["phase_failures_total"])),
            )
        )
    fact_html = "".join(f'<div class="fact"><dt>{esc(k)}</dt><dd>{v}</dd></div>' for k, v in facts)

    phases = ", ".join(
        f"{p['object'].replace('_', ' ')} ({p['arm']} arm, {p['close_s']:.1f}\N{EN DASH}{p['open_s']:.1f} s)"
        for p in data["phases"]
    )
    scatter = _scatter(data["trials"])
    plan_note = esc(data.get("plan_note", ""))
    tried = (
        f'<div class="split"><div class="panel"><div class="panel-body"><p class="sub">Where the rack was moved</p>{scatter}</div></div>'
        f'<div><p class="note">{plan_note}</p></div></div>'
        if scatter
        else f'<p class="note">{plan_note}</p>'
    )
    modes = data["modes"]
    mode_blocks = "".join(_mode_block(m) for m in modes)
    modes_html = (
        f'{_mode_summary_table(modes)}<div class="panel">{mode_blocks}</div>'
        if modes
        else '<p class="note">No failure appeared in any of the layouts that were tried.</p>'
    )
    limits = "".join(f"<li>{esc(item)}</li>" for item in data.get("limits", []))
    agent = data.get("agent")
    agent_html = ""
    if agent:
        agent_html = (
            "<section><h2>The solving session</h2>"
            f'<p class="note">{esc(agent.get("summary", ""))}</p></section>'
        )

    title = esc(data.get("title", "Failure and Recovery Report"))
    body = f"""
<div class="wrap">
  <header class="top">
    <p class="eyebrow">{esc(data["twin"])} · {esc(data.get("generated_at", ""))}</p>
    <h1>{esc(data.get("headline", "Failures and recoveries"))}</h1>
    <p class="lede">{esc(data.get("lede", ""))}</p>
    <dl class="facts">{fact_html}</dl>
  </header>
  <section>
    <h2>What was tried</h2>
    <p class="note">The recorded demonstration has {len(data["phases"])} grasps: {esc(phases)}. Every trial moves the objects, lets the scene settle and replays the recorded actions unchanged.</p>
    {tried}
    {_outcome_grid(data)}
  </section>
  <section>
    <h2>Failure modes and their recoveries</h2>
    <p class="note">A failure mode is one way a grasp went wrong for one object. Each clip pair shows a trial in which it happened and the saved recovery running from that failed state.</p>
    {modes_html}
  </section>
  {agent_html}
  <section>
    <h2>Limits</h2>
    <ul class="findings">{limits}</ul>
  </section>
</div>
"""
    head = f'<title>{title}</title>\n<meta name="claude:viewport-fit-sides" content="cover">\n'
    if artifact:
        return f"{head}{FONT_LINK}\n<style>{CSS}</style>\n{body}"
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"{head}<style>{CSS}</style>\n</head>\n<body>\n{body}</body>\n</html>\n"
    )


def write_report(data, out_dir):
    """Write ``index.html`` (opens from disk) and ``artifact.html`` (the same page without the wrapper)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = out_dir / "index.html"
    index.write_text(render(data), encoding="utf-8")
    (out_dir / "artifact.html").write_text(render(data, artifact=True), encoding="utf-8")
    return index
