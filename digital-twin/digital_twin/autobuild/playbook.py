# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""System prompt, task prompts and the structured report schema of twin sessions."""

from __future__ import annotations

from pathlib import Path

from .twin import portable_path, relative_to_root

PLAYBOOK_PATH = Path(__file__).with_name("PLAYBOOK.md")

STATUSES = ("accepted", "needs_review", "failed")

REPORT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "status",
        "task_folder",
        "config",
        "run_directory",
        "builder",
        "template",
        "rounds",
        "summary",
        "phase_comparison",
        "open_issues",
        "evidence",
        "next_steps",
    ],
    "properties": {
        "status": {"type": "string", "enum": list(STATUSES)},
        "task_folder": {
            "type": "string",
            "description": "Task folder relative to the component root, e.g. tasks/<task>/<episode-id>",
        },
        "config": {
            "type": "string",
            "description": "Path of the task config.json, relative to the component root",
        },
        "run_directory": {
            "type": ["string", "null"],
            "description": "The run folder (runs/<run-id>) of the replay that supports the status; null if none completed",
        },
        "builder": {
            "type": "string",
            "description": "Builder module used, e.g. rings, pencil_box, or custom:builder.py in the output folder",
        },
        "template": {"type": ["string", "null"], "description": "Template task folder, or null"},
        "rounds": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["run_directory", "change", "outcome"],
                "properties": {
                    "run_directory": {"type": "string"},
                    "change": {
                        "type": "string",
                        "description": "What differed from the previous round and why",
                    },
                    "outcome": {"type": "string", "description": "What the replay showed"},
                },
            },
        },
        "summary": {
            "type": "string",
            "description": "Three to eight sentences a reviewer reads first",
        },
        "phase_comparison": {
            "type": "array",
            "description": "Recording phases with simulated vs recorded timing and agreement",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["phase", "recorded_s", "simulated_s", "agreement"],
                "properties": {
                    "phase": {"type": "string"},
                    "recorded_s": {"type": ["number", "null"]},
                    "simulated_s": {"type": ["number", "null"]},
                    "agreement": {
                        "type": "string",
                        "enum": ["match", "partial", "mismatch", "unknown"],
                    },
                },
            },
        },
        "open_issues": {"type": "array", "items": {"type": "string"}},
        "evidence": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Evidence behind each estimate introduced or changed",
        },
        "next_steps": {"type": "array", "items": {"type": "string"}},
        "feedback_resolution": {
            "type": ["string", "null"],
            "description": "Improvement sessions only: addressed, partial, unresolved or unsupported, with one sentence why",
        },
    },
}


def playbook():
    return PLAYBOOK_PATH.read_text()


def build_prompt(recording, output, max_rounds, template=None, notes=None, summary=None):
    recording = Path(recording)
    output = Path(output)
    lines = [
        "# Task: build a digital twin of one recording",
        "",
        f"- Recording: `{portable_path(recording)}` (absolute: {recording})",
        f"- Output task folder (the workflow owns build/gallery, build/workflow.json, "
        f"and its lock files): `{relative_to_root(output)}`",
        f"- Work files (inspection frames, previews, scratch): `{relative_to_root(output / 'build' / 'work')}`",
        f"- If needed, write a custom builder at `{relative_to_root(output / 'builder.py')}`. Leave the package and tests unchanged.",
        f"- Replay budget: at most {max_rounds} full replays. Preview iterations are free.",
    ]
    if template:
        lines.append(f"- Template to start from: `{relative_to_root(Path(template))}`")
    if summary:
        lines += [
            "",
            "Recording digest (from `inspect-recording`; the frames are not extracted yet):",
            "```json",
            summary,
            "```",
        ]
    if notes:
        lines += ["", "Notes from the user:", "", notes]
    lines += [
        "",
        "Follow the playbook in your instructions: inspect, choose the template and builder, "
        "estimate the initial layout, build, preview until the first frames match, replay, "
        "review every phase against the videos, revise with evidence, and finish within the "
        "replay budget. Write `build/REPORT.md` in the output folder, then return the "
        "structured report. Do not ask questions; nobody is watching.",
    ]
    return "\n".join(lines)


def improve_prompt(
    twin,
    instruction,
    max_rounds,
    previous=None,
    run_directory=None,
    feedback_entries=None,
    config_error=None,
):
    folder = relative_to_root(twin.folder)
    lines = [
        "# Task: improve an existing digital twin from review feedback",
        "",
        f"- Twin folder: `{folder}` (config: `{folder}/config.json`, layout: `{folder}/layout.json`)",
        f"- Latest run: `{relative_to_root(run_directory) if run_directory else 'none'}`",
        f"- Replay budget for this revision: at most {max_rounds} full replays.",
        "- This twin folder is yours to modify in this session (its layout, evidence, station.xml via "
        "the builder, and build/REPORT.md), even if the playbook lists its family among the "
        "read-only accepted twins; everything else stays read-only.",
        "",
        "Review feedback to address:",
        "",
        f"> {instruction}",
    ]
    if feedback_entries:
        lines += ["", "The feedback was typed into the monitor (oldest first):"]
        for entry in feedback_entries:
            lines.append(
                f"- {entry.get('created_at', '')} (run {entry.get('run', '?')}, base round "
                f"{entry.get('base_round')}): {entry['text']}"
            )
    if config_error:
        lines += [
            "",
            f"Note: config.json currently fails validation ({config_error}); repair it first.",
        ]
    if previous:
        lines += [
            "",
            "Previous report (structured):",
            "```json",
            previous,
            "```",
        ]
    lines += [
        "",
        "Read `build/REPORT.md` and the twin's evidence files first if this session has no memory "
        "of building it. Translate the feedback into a bounded, evidence-backed change, check it "
        "with `preview` where it affects the initial scene, replay, review the result against the "
        "recording, and append a dated revision section to `build/REPORT.md` describing the change, "
        "the before/after evidence and whether the feedback is addressed. Then return the "
        "structured report with `feedback_resolution` filled in. Keep earlier run folders intact.",
    ]
    return "\n".join(lines)


def continue_prompt(
    twin, previous=None, run_directory=None, reason=None, config_error=None, max_rounds=None
):
    folder = relative_to_root(twin.folder)
    lines = [
        "# Task: continue the digital twin build that stopped early",
        "",
        f"- Twin folder: `{folder}`",
        f"- Why it stopped: {reason or 'unknown'} (budget, turn limit, interruption or a missing report)",
        f"- Latest finished run: `{relative_to_root(run_directory) if run_directory else 'none'}`",
    ]
    if max_rounds:
        lines.append(f"- Replay budget for this continuation: at most {max_rounds} full replays.")
    if config_error:
        lines.append(f"- config.json currently fails validation: {config_error}")
    if previous:
        lines += ["", "Last structured report (may be stale):", "```json", previous, "```"]
    lines += [
        "",
        "Pick up where the work stopped: read `build/REPORT.md` and the files under `build/work/` "
        "if this session has no memory of them, check which task folder files and runs exist, "
        "and finish the build following the playbook. Write or update `build/REPORT.md`, then "
        "return the structured report. Do not ask questions; nobody is watching.",
    ]
    return "\n".join(lines)
