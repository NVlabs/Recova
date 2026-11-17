# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""VLM monitor: the status checks that drive a fail-recover rollout.

Each check type runs on its own worker thread with at most one query in
flight, so the 30 Hz control loop never blocks on the network; the session
drains finished results every control step.

- requirement   once per task, only when no completion requirement is known:
                task + the four initial frames -> the VLM writes the
                requirement, which is stored in the task meta and fed to the
                completion and intervention checks.
- completion    task + requirement + initial frames + current frames
                -> {"complete": bool, "reason": str}
- intervention  task + requirement + operator notes + the task's known
                recovery skills + the initial frames + a strided window of
                recent frames + this round's previous intervention verdicts
                -> {"intervene", "reason", "scene_intact", "recovery"}.
                The verdict history lets the model judge "stuck on one atomic
                action for ~30 s" from persistence across checks. The initial
                frames stay in the request: without them, verdicts were worse
                on the real robot. A listed skill is reused verbatim when it
                fits; the recovery may also simply finish the unfinished task.
- restoration   after a learned recovery-policy attempt: initial + current
                frames + the recovery instruction -> {"restored", "reason"}
- tile_count    mahjong data collection only: counts the tiles in the hand
                row after each episode, so a long collection run can stop once
                the row is full.

Every query sees all four cameras (top, bottom, both wrists); the policy's own
observation is unchanged. Every result carries a `record` (prompt text, the
exact JPEGs sent, the raw response) for the session bag.

Requests are built by pure functions (build_groups -> layout_items ->
build_request), so offline tools can rebuild the exact wire payloads. Four
image layouts are supported (LAYOUTS). "interleaved" is the original
timestep-major request; the default, "composite", sends one 2x2 camera tile
per moment, the fewest images and tokens per request. The requirement check is
always sent interleaved: it is a single moment, and its output feeds both
periodic checks.

The endpoint must speak the OpenAI-compatible Chat Completions protocol. The
API key is read from an environment variable (see load_api_key) and is never
logged or written to disk.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import queue
import re
import threading
import time

import cv2
import numpy as np
import requests

logger = logging.getLogger("failrecover.monitor")

# The paper's runs used Gemini 3.8 Flash through an OpenAI-compatible gateway.
# Any OpenAI-compatible Chat Completions endpoint works; pass the model id your
# provider uses with --vlm-model.
DEFAULT_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_API_KEY_ENV = "GEMINI_API_KEY"


def _is_openai_model(model: str) -> bool:
    """True for OpenAI/GPT model ids (e.g. 'openai/gpt-5', 'gpt-5').

    These reasoning models use the newer Chat Completions parameter names:
    `max_completion_tokens` instead of `max_tokens`, and only the default
    temperature. `reasoning_effort` is shared by both dialects.
    """
    m = (model or "").lower()
    return m.startswith("openai/") or "/gpt-" in m or m.startswith("gpt-")


# max_tokens is not a safe latency lever: caps of 768 and 1024 truncated real
# replies mid-JSON, because thinking tokens spend the budget first.
# reasoning_effort limits thinking separately (see VLMMonitor).
INTERVENTION_MAX_TOKENS = 2048

# The image token cost was measured identical from 320 to 448 px wide, so the
# extra clarity is free.
DEFAULT_IMAGE_WIDTH = 448

CAMS = ("top", "bottom", "left", "right")
CAM_LABELS = {
    "top": "top camera",
    "bottom": "bottom camera",
    "left": "left wrist camera",
    "right": "right wrist camera",
}

# Same frames, different ordering / captioning / tiling. Switch with
# --vlm-layout or live from the operator UI.
LAYOUTS = ("interleaved", "interleaved-labeled", "camera-major", "composite")
DEFAULT_LAYOUT = "composite"

SYSTEM_PROMPT = (
    "You are a robot-task monitor. You watch a dual-arm robot manipulation "
    "rollout through four cameras (top, bottom, and one on each wrist) and "
    "judge its status. Respond ONLY with a JSON object, no markdown fences."
)

REQUIREMENT_TEMPLATE = """Task instruction: "{instruction}"{notes_line}

{image_layout}

Write the completion requirement for this task: a concise, objectively
checkable description of what the scene must look like once the task has been
fully completed (object positions/arrangement, gripper state, anything that
must NOT have changed). 1-3 sentences, only about the final scene state, and
verifiable purely from camera images.

Reply with JSON exactly like: {{"requirement": "<the requirement>"}}"""

COMPLETION_TEMPLATE = """Task instruction: "{instruction}"
Completion requirement: "{requirement}"

{image_layout}

Has the task been fully completed — does the CURRENT scene satisfy the
completion requirement? Compare against the initial scene to judge what has
changed. Be strict: answer true only when the requirement is clearly and
completely satisfied in the current images; partial progress or an ambiguous
view is false. If the requirement names a group (a row, wall, or stack) that
does not exist yet, one correctly placed object counts as its first member.
Check EVERY moved object, not just the most visible one: if any object left
its initial position but sits at no valid goal position (e.g. an extra one
lying loose on the table), the task is NOT complete.

Reply with JSON exactly like: {{"complete": true/false, "reason": "<one short sentence>"}}"""

INTERVENTION_TEMPLATE = """Task instruction: "{instruction}"
Completion requirement: "{requirement}"{notes_line}

{image_layout}
{verdicts_block}
Decide whether a HUMAN needs to take over NOW. Set intervene = true only
when the snapshots clearly show one of:
- an object accidentally dropped, fallen, or knocked over;
- the robot stuck on ONE atomic action (a single grasp / lift / place —
  not the whole task) for more than ~30 s: use your previous verdicts to
  judge how long the same behavior has been going on;
- an EXTRA object moved by mistake lies loose (neither back at its start
  nor at a valid goal) even though the main goal looks done;
- for hand-tile tasks: a hand tile standing tilted or not facing forward
  — tiles must stand as straight as possible, so it needs adjusting;
- the scene disturbed so badly the task cannot proceed.
A deliberate intermediate placement (e.g. an object laid down to be
re-grasped later) is NOT a failure — judge by the motion across the
snapshots, and trust the operator notes about the policy's staging.

When intervene is true, also set scene_intact:
- true: nothing is displaced or fallen — the robot merely failed to make
  progress. recovery must be an empty string.
- false: the scene needs correcting first. Then write recovery: ONE short
  imperative instruction to get the task back on track — restore the
  disturbed scene (the start-of-task images show what a valid state looks
  like), or simply continue/finish the unfinished task.
{skills_block}
When intervene is false, scene_intact is true and recovery is an empty string.

Reply with JSON exactly like: {{"intervene": true/false, "reason": "<one short sentence>", "scene_intact": true/false, "recovery": "<one imperative clause or empty>"}}"""  # noqa: E501

RESTORATION_TEMPLATE = """A recovery is being performed on a robot manipulation scene.
Recovery instruction: "{recovery}"

{image_layout}

Has the recovery been completed? The INITIAL images define what a valid
pre-task state looks like — judge purely by comparing the CURRENT scene
against them. If the current arrangement matches the initial one (or is an
equivalently workable starting state), the scene IS restored, regardless of
how the recovery instruction is worded. Exact object positions need not
match. Answer false only when a disturbance relative to the initial scene is
still clearly present (objects displaced, fallen, or missing compared to the
initial images). If the recovery instruction names a group (a row, wall, or
stack) that does not exist yet, one correctly placed object counts as its
first member. An extra object moved by mistake counts as a disturbance
until it reaches a valid position — lying loose on the table is not one.

Reply with JSON exactly like: {{"restored": true/false, "reason": "<one short sentence>"}}"""

# Mahjong collection only: counts the tiles in the player's hand row from the
# current four camera views. Goal-agnostic; the session compares the count to
# its own goal.
TILE_COUNT_TEMPLATE = (
    "You are counting mahjong tiles for a robot data-collection rig. The "
    "images are the current top / bottom / left-wrist / right-wrist camera "
    "views of a table. A robot arm draws tiles one at a time into the "
    "player's HAND TILE ROW — the single row of tiles lined up in front of "
    "the player (standing upright or laid in a row), the tiles that have been "
    "successfully drawn so far. Count ONLY the tiles in that hand tile row. "
    "Do NOT count tiles still in the wall, in the discard pool, in a meld, or "
    "held by the gripper mid-air. If the row is not visible, give your best "
    "estimate. Reply with STRICT JSON only, no prose: "
    '{"tiles": <integer>, "reason": "<one short sentence>"}.'
)


def load_api_key(env_var: str = DEFAULT_API_KEY_ENV) -> str | None:
    """The VLM API key from the named environment variable (None if unset)."""
    return os.environ.get(env_var) or None


def downsize(frame: np.ndarray, width: int = DEFAULT_IMAGE_WIDTH) -> np.ndarray:
    """Resize an RGB frame to `width` pixels wide; narrower frames pass through."""
    if frame.shape[1] <= width:
        return frame
    h = round(frame.shape[0] * width / frame.shape[1])
    return cv2.resize(frame, (width, h), interpolation=cv2.INTER_AREA)


def to_jpeg(frame: np.ndarray, quality: int = 85) -> bytes:
    """Encode an RGB frame as JPEG bytes."""
    ok, jpg = cv2.imencode(
        ".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return jpg.tobytes()


# ----- request building (pure functions) --------------------------------------


def _notes_line(job: dict) -> str:
    notes = (job.get("notes") or "").strip()
    return f'\nOperator notes on how the policy behaves: "{notes}"' if notes else ""


def _verdicts_block(job: dict) -> str:
    """Previous intervention verdicts of this round, oldest first.

    job["verdicts"]: [{"ago": secs, "intervene": bool, "reason": str}].
    """
    lines = []
    for v in job.get("verdicts") or []:
        call = "intervene" if v.get("intervene") else "continue"
        lines.append(f'- {v["ago"]:.2f} s ago: {call} — "{str(v.get("reason") or "").strip()}"')
    if not lines:
        return ""
    return "\nYour previous verdicts on this rollout, oldest first:\n" + "\n".join(lines) + "\n"


def _skills_block(job: dict) -> str:
    skills = job.get("skills") or []
    if not skills:
        return ""
    return (
        "Known recovery skills already collected for this task:\n"
        + "\n".join(f"- {skill}" for skill in skills)
        + "\nTreat these as a menu, not a limit: when a listed skill "
        "matches the situation well, return it VERBATIM (character "
        "for character); when a new instruction would fit this "
        "specific failure better, write the new one — a tie goes to "
        "the listed skill, and never re-word a listed skill into a "
        "near-duplicate. Either way the recovery must be short and "
        "precise.\n"
    )


def _cam_list() -> str:
    return ", ".join(CAM_LABELS[c] for c in CAMS)


def build_groups(check: str, job: dict, control_hz: float) -> tuple[str, list[dict]]:
    """Group the frames of one check by moment.

    Returns (shape, groups). shape is "pair" (requirement: one group;
    completion/restoration: two) or "history" (intervention: initial frames
    plus N snapshots). Each group is {"tag": "initial" | "current" | "t-4.3s",
    "desc": prompt prose such as "the scene at the START of the task",
    "when": None or "4.3 s ago" / "now" (history snapshots only),
    "cams": {cam: frame}}.
    """
    initial = {
        "tag": "initial",
        "desc": (
            "the scene BEFORE the task started"
            if check == "restoration"
            else "the scene at the START of the task"
        ),
        "when": None,
        "cams": job["initial"],
    }
    if check == "requirement":
        return "pair", [initial]
    if check in ("completion", "restoration"):
        current = {
            "tag": "current",
            "desc": "the CURRENT scene",
            "when": None,
            "cams": job["current"],
        }
        return "pair", [initial, current]
    if check == "intervention":
        groups = [initial]
        now_step = job["history"][-1][0]
        for step, cams in job["history"]:
            ago = (now_step - step) / control_hz
            when = "now" if step == now_step else f"{ago:.1f} s ago"
            groups.append(
                {"tag": f"t-{ago:.1f}s", "desc": f"the scene {when}", "when": when, "cams": cams}
            )
        return "history", groups
    raise ValueError(f"unknown check {check!r}")


def _desc_caption(desc: str) -> str:
    """'the scene at the START of the task' -> 'Scene at the START of the task'."""
    d = desc.removeprefix("the ")
    return d[0].upper() + d[1:]


def _pair_phrase(groups: list[dict]) -> str:
    if len(groups) == 1:
        return groups[0]["desc"]
    return f"first {groups[0]['desc']}, then {groups[1]['desc']}"


def _render_interleaved(shape: str, groups: list[dict]) -> tuple[str, list]:
    # Byte-identical to the original request text (golden-tested).
    cam_list = _cam_list()
    items = [("image", f"{g['tag']}_{cam}", g["cams"][cam]) for g in groups for cam in CAMS]
    if shape == "history":
        lines = [
            f"Images [1]-[4]: {groups[0]['desc']} ({cam_list}).",
            f"Then {len(groups) - 1} snapshots of the recent rollout, "
            f"oldest first, each as 4 images\n({cam_list}):",
        ]
        for i, g in enumerate(groups[1:]):
            first = 5 + 4 * i
            lines.append(f"- images [{first}]-[{first + 3}]: {g['when']}")
        return "\n".join(lines), items
    text = "\n".join(
        f"Images [{4 * i + 1}]-[{4 * i + 4}]: {g['desc']} ({cam_list})."
        for i, g in enumerate(groups)
    )
    return text, items


def _render_interleaved_labeled(shape: str, groups: list[dict]) -> tuple[str, list]:
    cam_list = _cam_list()
    if shape == "history":
        head = (
            f"The images follow in groups of 4 ({cam_list}); each group "
            f"is preceded by a caption saying when it was taken: first "
            f"{groups[0]['desc']}, then {len(groups) - 1} snapshots of "
            f"the recent rollout, oldest first, ending at now."
        )
    else:
        head = (
            f"The images follow in groups of 4 ({cam_list}); each group "
            f"is preceded by a caption saying what it shows."
        )
    items = []
    for i, g in enumerate(groups):
        order = f"({cam_list})" if i == 0 else "(same camera order)"
        if g["when"] == "now":
            items.append(("text", f"Current scene, now {order}:"))
        elif g["when"]:
            items.append(("text", f"Snapshot {g['when']} {order}:"))
        else:
            items.append(("text", f"{_desc_caption(g['desc'])} {order}:"))
        items += [("image", f"{g['tag']}_{cam}", g["cams"][cam]) for cam in CAMS]
    return head, items


def _render_camera_major(shape: str, groups: list[dict]) -> tuple[str, list]:
    if shape == "history":
        head = (
            f"The images follow as one film strip per camera, each strip "
            f"introduced by a caption. Each strip has {len(groups)} "
            f"frames in time order: {groups[0]['desc']} (the reference "
            f"state), then {len(groups) - 1} snapshots of the recent "
            f"rollout, oldest first, ending at now."
        )
        moments = ", ".join("START" if g["when"] is None else g["when"] for g in groups)
    else:
        head = (
            f"The images follow as one film strip per camera, each strip "
            f"introduced by a caption; every strip shows "
            f"{_pair_phrase(groups)}."
        )
    items = []
    for k, cam in enumerate(CAMS):
        name = CAM_LABELS[cam].upper()
        if shape != "history":
            caption = f"{name} — {_pair_phrase(groups)}:"
        elif k == 0:
            caption = f"{name} — {len(groups)} frames, oldest first ({moments}):"
        else:
            caption = f"{name} — the same {len(groups)} moments:"
        items.append(("text", caption))
        items += [("image", f"{cam}_{g['tag']}", g["cams"][cam]) for g in groups]
    return head, items


def _render_composite(shape: str, groups: list[dict]) -> tuple[str, list]:
    legend = (
        "Each image is a 2x2 tile of all four cameras at one moment: "
        "top-left = top camera, top-right = bottom camera, bottom-left "
        "= left wrist camera, bottom-right = right wrist camera."
    )
    items = []
    for g in groups:
        # Tiles are composed at full source resolution; build_request
        # downsizes them like any other frame.
        ref = next(g["cams"][c] for c in CAMS if g["cams"].get(c) is not None)
        items.append(("image", f"{g['tag']}_tile", compose_tile(g["cams"], 2 * ref.shape[1])))
    if shape == "history":
        lines = [
            legend,
            f"Image [1]: {groups[0]['desc']}.",
            f"Then {len(groups) - 1} tiles of the recent rollout, oldest first:",
        ]
        lines += [f"- image [{i + 2}]: {g['when']}" for i, g in enumerate(groups[1:])]
    else:
        lines = [legend] + [f"Image [{i + 1}]: {g['desc']}." for i, g in enumerate(groups)]
    return "\n".join(lines), items


_RENDERERS = {
    "interleaved": _render_interleaved,
    "interleaved-labeled": _render_interleaved_labeled,
    "camera-major": _render_camera_major,
    "composite": _render_composite,
}


def layout_items(shape: str, groups: list[dict], layout: str) -> tuple[str, list]:
    """Render grouped frames in one layout.

    Returns (layout_text for the template's {image_layout} slot, items), where
    items are ("text", str) or ("image", label, frame). Frames are opaque to
    every renderer except composite, which tiles them. Image labels are
    f"{tag}_{cam}" (interleaved layouts), f"{cam}_{tag}" (camera-major) or
    f"{tag}_tile" (composite).
    """
    if layout not in _RENDERERS:
        raise ValueError(f"unknown layout {layout!r} — choose from {LAYOUTS}")
    return _RENDERERS[layout](shape, groups)


def compose_tile(cams: dict, width: int) -> np.ndarray:
    """Tile four RGB frames as [[top, bottom], [left, right]].

    Each quadrant is width//2 wide (aspect ratio from the top frame; all four
    share one size so stacking cannot fail), with 2 px white gutters, a small
    camera label, and missing cameras filled with black.
    """
    ref = cams.get("top")
    if ref is None:
        ref = next((cams[c] for c in CAMS if cams.get(c) is not None), None)
    qw = max(2, width // 2)
    qh = max(2, round(ref.shape[0] * qw / ref.shape[1])) if ref is not None else qw * 3 // 4
    strip = max(14, qh // 10)
    quads = []
    for cam in CAMS:
        frame = cams.get(cam)
        if frame is None:
            q = np.zeros((qh, qw, 3), np.uint8)
        else:
            q = cv2.resize(frame, (qw, qh), interpolation=cv2.INTER_AREA)
        cv2.rectangle(q, (0, 0), (qw, strip), (16, 16, 16), -1)
        cv2.putText(
            q,
            CAM_LABELS[cam].removesuffix(" camera"),
            (4, strip - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            strip / 32.0,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        quads.append(q)
    vgut = np.full((qh, 2, 3), 255, np.uint8)
    rows = [
        np.concatenate([quads[0], vgut, quads[1]], axis=1),
        np.concatenate([quads[2], vgut, quads[3]], axis=1),
    ]
    hgut = np.full((2, rows[0].shape[1], 3), 255, np.uint8)
    return np.concatenate([rows[0], hgut, rows[1]], axis=0)


def build_request(
    check: str,
    job: dict,
    layout: str = DEFAULT_LAYOUT,
    image_width: int = DEFAULT_IMAGE_WIDTH,
    control_hz: float = 30.0,
    composite_width: int | None = None,
) -> dict:
    """Build one check's request without touching the network.

    Returns {"content": user content blocks (text and image_url, mixed),
    "prompt": the transcript saved in the session bag, "images":
    [(label, jpg_bytes), ...] in send order}. composite_width is the width of
    a 2x2 composite tile after tiling (it packs four cameras into one image,
    so it may deserve more pixels than a single frame); default image_width.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout!r} — choose from {LAYOUTS}")
    if check == "requirement":
        layout = "interleaved"
    shape, groups = build_groups(check, job, control_hz)
    layout_text, items = layout_items(shape, groups, layout)
    if check == "requirement":
        text = REQUIREMENT_TEMPLATE.format(
            instruction=job["instruction"], notes_line=_notes_line(job), image_layout=layout_text
        )
    elif check == "completion":
        text = COMPLETION_TEMPLATE.format(
            instruction=job["instruction"],
            requirement=job["requirement"],
            image_layout=layout_text,
        )
    elif check == "intervention":
        text = INTERVENTION_TEMPLATE.format(
            instruction=job["instruction"],
            requirement=job["requirement"],
            notes_line=_notes_line(job),
            skills_block=_skills_block(job),
            verdicts_block=_verdicts_block(job),
            image_layout=layout_text,
        )
    else:
        text = RESTORATION_TEMPLATE.format(recovery=job["recovery"], image_layout=layout_text)
    content = [{"type": "text", "text": text}]
    images, transcript = [], [text]
    for item in items:
        if item[0] == "text":
            content.append({"type": "text", "text": item[1]})
            transcript.append(item[1])
        else:
            _, label, frame = item
            width = (composite_width or image_width) if label.endswith("_tile") else image_width
            jpg = to_jpeg(downsize(frame, width))
            # The marker matches the bag file name (NN = position in `images`).
            transcript.append(f"[image {len(images):02d}_{label}.jpg]")
            images.append((label, jpg))
            b64 = base64.b64encode(jpg).decode()
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
            )
    # The interleaved transcript is the prompt text alone; the other layouts
    # interleave their captions and image markers.
    prompt = text if layout == "interleaved" else "\n".join(transcript)
    return {"content": content, "prompt": prompt, "images": images}


class _Worker:
    """One check type: at most one query in flight; results queue up for drain()."""

    def __init__(self, check: str, runner):
        self.check = check
        self.runner = runner  # job dict -> result dict (may raise)
        self._in = queue.Queue(maxsize=1)
        self._out = queue.Queue()
        self.busy = False
        threading.Thread(target=self._loop, daemon=True, name=f"vlm-{check}").start()

    def submit(self, job: dict) -> bool:
        if self.busy:
            return False
        self.busy = True
        self._in.put(job)
        return True

    def drain(self) -> list[dict]:
        out = []
        while True:
            try:
                out.append(self._out.get_nowait())
            except queue.Empty:
                return out

    def _loop(self):
        while True:
            job = self._in.get()
            t0 = time.monotonic()
            try:
                try:
                    result = self.runner(job)
                except Exception as e:  # network / HTTP / parse errors never crash the loop
                    result = {
                        "error": f"{type(e).__name__}: {e}",
                        "reason": f"{type(e).__name__}: {e}",
                        "record": job.pop("_record", None),
                    }
                result.update(
                    check=self.check,
                    gen=job["gen"],
                    step=job["step"],
                    latency_s=round(time.monotonic() - t0, 2),
                    t_done=time.time(),
                )
                # Enqueue before clearing busy: callers drain, then submit when
                # idle, and a result hidden behind idle == True would be taken
                # for the next query's answer.
                self._out.put(result)
            finally:
                # Always clear the in-flight flag, or every later check stops.
                self.busy = False


class VLMMonitor:
    """The VLM checks of one harness process (one worker thread per check type)."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        endpoint: str = DEFAULT_ENDPOINT,
        image_width: int = DEFAULT_IMAGE_WIDTH,
        timeout: float = 90.0,
        control_hz: float = 30.0,
        composite_width: int | None = None,
        reasoning_effort: str | None = None,
        layout: str = DEFAULT_LAYOUT,
    ):
        """reasoning_effort limits the model's thinking separately from
        max_tokens, so replies do not truncate mid-JSON. "low" roughly halves
        check latency but gave worse verdicts on the robot, so the default is
        None (full thinking). It applies to the periodic checks; requirement
        generation always uses the model's default effort."""
        if layout not in LAYOUTS:
            raise ValueError(f"unknown layout {layout!r} — choose from {LAYOUTS}")
        self._api_key = api_key
        self.model = model
        self.endpoint = endpoint
        self.image_width = image_width
        self.timeout = timeout
        self.control_hz = control_hz  # converts step deltas into "s ago" labels
        self.reasoning_effort = reasoning_effort
        self.composite_width = composite_width  # None -> image_width
        # Plain attribute, settable live from the UI: each worker reads it once
        # per job, so a swap mid-query is race-free.
        self.layout = layout
        self._workers = {
            "requirement": _Worker("requirement", self._run_requirement),
            "completion": _Worker("completion", self._run_completion),
            "intervention": _Worker("intervention", self._run_intervention),
            "restoration": _Worker("restoration", self._run_restoration),
            "tile_count": _Worker("tile_count", self._run_tilecount),
        }

    # ----- session-facing API -------------------------------------------------

    def idle(self, check: str) -> bool:
        return not self._workers[check].busy

    def any_in_flight(self) -> bool:
        return any(w.busy for w in self._workers.values())

    def drain(self) -> list[dict]:
        out = []
        for w in self._workers.values():
            out.extend(w.drain())
        return out

    def submit_requirement(self, gen, step, instruction, initial, notes: str = "") -> bool:
        return self._workers["requirement"].submit(
            {
                "gen": gen,
                "step": step,
                "instruction": instruction,
                "initial": initial,
                "notes": notes,
            }
        )

    def submit_completion(self, gen, step, instruction, requirement, initial, current) -> bool:
        return self._workers["completion"].submit(
            {
                "gen": gen,
                "step": step,
                "instruction": instruction,
                "requirement": requirement,
                "initial": initial,
                "current": current,
            }
        )

    def submit_intervention(
        self,
        gen,
        step,
        instruction,
        requirement,
        initial,
        history,
        notes: str = "",
        skills: list | None = None,
        verdicts: list | None = None,
    ) -> bool:
        """history: [(step, {cam: frame}), ...] oldest to newest, the newest
        being the current frames. initial: the start-of-task frames. skills:
        recovery instructions already collected for this task, offered for
        verbatim reuse. verdicts: this round's previous intervention verdicts,
        oldest first, as [{"ago": secs, "intervene": bool, "reason": str}]."""
        return self._workers["intervention"].submit(
            {
                "gen": gen,
                "step": step,
                "instruction": instruction,
                "requirement": requirement,
                "initial": initial,
                "history": history,
                "notes": notes,
                "skills": skills or [],
                "verdicts": verdicts or [],
            }
        )

    def submit_restoration(self, gen, step, recovery, initial, current) -> bool:
        """After a recovery-policy attempt: is the scene back to a valid
        pre-task state (judged against the initial images)?"""
        return self._workers["restoration"].submit(
            {"gen": gen, "step": step, "recovery": recovery, "initial": initial, "current": current}
        )

    def submit_tilecount(self, gen, step, frames) -> bool:
        """Count the hand-row tiles in the current scene. frames: {cam: RGB}
        for any subset of the four cameras."""
        return self._workers["tile_count"].submit({"gen": gen, "step": step, "frames": frames})

    # ----- query runners ------------------------------------------------------

    def _build_body(self, content: list, max_tokens: int, effort: str | None = None) -> dict:
        """The Chat Completions payload for self.model.

        Both dialects are thinking models whose reasoning tokens come out of
        the same budget, so keep generous headroom or the JSON truncates.
        OpenAI/GPT models take `max_completion_tokens` and reject both
        `max_tokens` and a non-default temperature; Gemini uses `max_tokens`
        and temperature 0 for determinism.
        """
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
        }
        if _is_openai_model(self.model):
            body["max_completion_tokens"] = max_tokens
        else:
            body["max_tokens"] = max_tokens
            body["temperature"] = 0.0
        if effort:
            body["reasoning_effort"] = effort
        return body

    def _post(self, content: list, max_tokens: int, effort: str | None = None) -> str:
        resp = requests.post(
            self.endpoint,
            headers={"Authorization": f"Bearer {self._api_key}"},
            json=self._build_body(content, max_tokens, effort),
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    @staticmethod
    def _parse(text: str) -> dict:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise ValueError(f"no JSON in VLM reply: {text[:200]!r}")
        return json.loads(match.group(0))

    def _prepare(self, check: str, job: dict, layout: str) -> dict:
        req = build_request(
            check,
            job,
            layout,
            self.image_width,
            self.control_hz,
            composite_width=self.composite_width,
        )
        job["_record"] = {
            "prompt": req["prompt"],
            "images": req["images"],
            "response": None,
            "layout": layout,
        }
        return req

    def _run_requirement(self, job) -> dict:
        # build_request always sends the requirement check interleaved.
        req = self._prepare("requirement", job, "interleaved")
        raw = self._post(req["content"], max_tokens=1024)
        job["_record"]["response"] = raw
        requirement = str(self._parse(raw).get("requirement") or "").strip()
        if not requirement:
            raise ValueError("VLM returned an empty requirement")
        return {"requirement": requirement, "layout": "interleaved", "record": job["_record"]}

    def _run_completion(self, job) -> dict:
        layout = self.layout  # read once, so a live swap cannot split one query
        req = self._prepare("completion", job, layout)
        raw = self._post(req["content"], max_tokens=1024, effort=self.reasoning_effort)
        job["_record"]["response"] = raw
        parsed = self._parse(raw)
        return {
            "complete": bool(parsed.get("complete")),
            "reason": str(parsed.get("reason") or "").strip() or "(no reason)",
            "layout": layout,
            "record": job["_record"],
        }

    def _run_intervention(self, job) -> dict:
        layout = self.layout
        req = self._prepare("intervention", job, layout)
        raw = self._post(
            req["content"], max_tokens=INTERVENTION_MAX_TOKENS, effort=self.reasoning_effort
        )
        job["_record"]["response"] = raw
        parsed = self._parse(raw)
        intervene = bool(parsed.get("intervene"))
        return {
            "intervene": intervene,
            "reason": str(parsed.get("reason") or "").strip() or "(no reason)",
            "scene_intact": bool(parsed.get("scene_intact", True)) if intervene else True,
            "recovery": str(parsed.get("recovery") or "").strip(),
            "layout": layout,
            "record": job["_record"],
        }

    def _run_restoration(self, job) -> dict:
        layout = self.layout
        req = self._prepare("restoration", job, layout)
        raw = self._post(req["content"], max_tokens=1024, effort=self.reasoning_effort)
        job["_record"]["response"] = raw
        parsed = self._parse(raw)
        return {
            "restored": bool(parsed.get("restored")),
            "reason": str(parsed.get("reason") or "").strip() or "(no reason)",
            "layout": layout,
            "record": job["_record"],
        }

    def _run_tilecount(self, job) -> dict:
        """Count the hand-row tiles: one moment, no initial reference."""
        frames = job.get("frames") or {}
        content = [{"type": "text", "text": TILE_COUNT_TEMPLATE}]
        images, transcript = [], [TILE_COUNT_TEMPLATE]
        for cam in CAMS:
            frame = frames.get(cam)
            if frame is None:
                continue
            jpg = to_jpeg(downsize(frame, self.image_width))
            content.append({"type": "text", "text": CAM_LABELS[cam]})
            transcript.append(CAM_LABELS[cam])
            transcript.append(f"[image {len(images):02d}_{cam}.jpg]")
            images.append((cam, jpg))
            b64 = base64.b64encode(jpg).decode()
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
            )
        job["_record"] = {
            "prompt": "\n".join(transcript),
            "images": images,
            "response": None,
            "layout": "tilecount",
        }
        raw = self._post(content, max_tokens=512, effort=self.reasoning_effort)
        job["_record"]["response"] = raw
        parsed = self._parse(raw)
        tiles = parsed.get("tiles")
        if isinstance(tiles, bool):
            tiles = None
        elif isinstance(tiles, (int, float)):
            tiles = int(tiles)
        elif isinstance(tiles, str) and tiles.strip().lstrip("-").isdigit():
            tiles = int(tiles.strip())
        else:
            tiles = None
        return {
            "tiles": tiles,
            "reason": str(parsed.get("reason") or "").strip() or "(no reason)",
            "layout": "tilecount",
            "record": job["_record"],
        }
