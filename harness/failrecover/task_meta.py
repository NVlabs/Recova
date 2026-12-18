# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-task meta files: the task text and the learned-skill registry.

One JSON file per task, <meta_dir>/<task_name>.json:

- task / completion_requirement / policy_behavior_notes are written once and
  reused by every later session, so the monitor sees the same task text
  across runs. A missing requirement is filled in by the first automatic
  requirement check.
- learned_recover_skills is the learned-skill registry: recovery
  instructions that a trained recovery policy can execute. It is edited by
  hand after fine-tuning; the harness only reads it. An intervention whose
  recovery matches an entry goes to the recovery policy before a human.
- sessions[] holds per-session trajectory counts and the recovery skills
  (instruction + use count) collected in that session. Learned skills plus
  every collected skill, deduplicated, are offered to the intervention check
  for verbatim reuse.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

LABELS = ("success", "recover", "expand")
DEFAULT_META_DIR = Path("data/tasks")


def valid_task_name(name: str) -> bool:
    """Task names double as file names: letters, digits, '_' and '-'."""
    return bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_\-]*", name or ""))


class TaskMeta:
    """One task's meta file; writes are atomic and thread-safe."""

    def __init__(self, meta_dir: Path, task_name: str):
        assert valid_task_name(task_name), f"bad task name: {task_name!r}"
        self.task_name = task_name
        self.path = Path(meta_dir) / f"{task_name}.json"
        self._lock = threading.Lock()
        self.data = json.loads(self.path.read_text()) if self.path.is_file() else None

    @property
    def exists(self) -> bool:
        return self.data is not None

    def create(self, task: str, completion_requirement: str = "", policy_behavior_notes: str = ""):
        self.data = {
            "task_name": self.task_name,
            "task": task,
            "completion_requirement": completion_requirement,
            "policy_behavior_notes": policy_behavior_notes,
            "learned_recover_skills": [],
            "sessions": [],
        }
        self._save()

    # ----- read side ----------------------------------------------------------

    def all_recover_skills(self) -> list[str]:
        """Learned skills first, then every session's skills, deduplicated in
        order: the list the intervention check may reuse verbatim."""
        out, seen = [], set()
        for instr in self.data.get("learned_recover_skills") or []:
            if instr and instr not in seen:
                seen.add(instr)
                out.append(instr)
        for sess in self.data.get("sessions") or []:
            for skill in sess.get("recover_skills") or []:
                instr = skill.get("instruction")
                if instr and instr not in seen:
                    seen.add(instr)
                    out.append(instr)
        return out

    def is_learned(self, instruction: str) -> bool:
        learned = {s.strip() for s in (self.data.get("learned_recover_skills") or [])}
        return (instruction or "").strip() in learned

    # ----- write side (fields the harness owns) -------------------------------

    def set_requirement_once(self, requirement: str):
        """Persist the first (automatically generated) completion requirement."""
        with self._lock:
            if not self.data.get("completion_requirement"):
                self.data["completion_requirement"] = requirement
                self._save()

    def _session_entry(self, session_path: str) -> dict:
        for sess in self.data["sessions"]:
            if sess["session_path"] == session_path:
                return sess
        sess = {
            "session_path": session_path,
            "total_traj": 0,
            **{f"{label}_traj": 0 for label in LABELS},
            "recover_skills": [],
        }
        self.data["sessions"].append(sess)
        return sess

    def record_episode(self, session_path: str, label: str, recover_skill: str = ""):
        assert label in LABELS, label
        with self._lock:
            sess = self._session_entry(session_path)
            sess["total_traj"] += 1
            sess[f"{label}_traj"] += 1
            if label == "recover" and recover_skill:
                for skill in sess["recover_skills"]:
                    if skill["instruction"] == recover_skill:
                        skill["count"] += 1
                        break
                else:
                    sess["recover_skills"].append({"instruction": recover_skill, "count": 1})
            self._save()

    def record_policy_recovery(self, session_path: str):
        """A recovery-policy attempt restored the scene. No episode is saved,
        so the count lives here, per session; the harness re-sums it when a
        session is resumed, the way saved episodes are re-counted from disk."""
        with self._lock:
            sess = self._session_entry(session_path)
            sess["policy_recovered"] = sess.get("policy_recovered", 0) + 1
            self._save()

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, indent=2))
        tmp.replace(self.path)
