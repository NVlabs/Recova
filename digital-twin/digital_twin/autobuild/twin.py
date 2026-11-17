# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A twin folder and its `build/` record of agent sessions, runs and reports."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from ..storage import now, read_json, write_json
from . import BUILD_DIRNAME, RUNS_DIR, TASKS_DIR, TWIN_ROOT, WORK_DIRNAME

RUNNING_STATUSES = {"running"}


def is_run_dir(path):
    path = Path(path)
    return (path / "state.json").is_file() and (path / "config.json").is_file()


def run_state(run):
    """state.json of a run folder, or None when unreadable."""
    try:
        return read_json(Path(run) / "state.json")
    except (OSError, ValueError):
        return None


def run_recording_name(run):
    """The recording folder name a run replays (from its input inspection), or None."""
    try:
        return read_json(Path(run) / "inputs" / "inspection.json").get("recording_name")
    except (OSError, ValueError):
        return None


def default_output(recording):
    """tasks/<task>/<episode-id>, mirroring the data/recordings layout."""
    recording = Path(recording)
    return TASKS_DIR / recording.parent.name / recording.name


def relative_to_root(path):
    """A path relative to the component root when inside it, else absolute."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(TWIN_ROOT))
    except ValueError:
        return str(path)


def portable_path(path):
    """Like relative_to_root, but without following symlinks (data/recordings links stay links)."""
    absolute = Path(os.path.normpath(os.path.abspath(str(path))))
    try:
        return str(absolute.relative_to(TWIN_ROOT))
    except ValueError:
        return str(absolute)


def from_root(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (TWIN_ROOT / path).resolve()


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


RECORD_DIRNAMES = (BUILD_DIRNAME,)


def live_lock(folder):
    """The lock of a live build session on `folder`, or None."""
    for name in RECORD_DIRNAMES:
        path = Path(folder) / name / "session.lock"
        if not path.is_file():
            continue
        try:
            held = read_json(path)
        except (OSError, ValueError):
            continue
        if not isinstance(held, dict):
            continue
        pid = held.get("pid")
        if (
            isinstance(pid, int)
            and not isinstance(pid, bool)
            and pid != os.getpid()
            and _pid_alive(pid)
        ):
            return {**held, "lock": str(path)}
    return None


@dataclass
class Twin:
    folder: Path

    @property
    def config(self):
        return self.folder / "config.json"

    @property
    def build_dir(self):
        return self.folder / BUILD_DIRNAME

    @property
    def work_dir(self):
        return self.build_dir / WORK_DIRNAME

    @property
    def session_path(self):
        return self.build_dir / "session.json"

    @property
    def report_path(self):
        return self.build_dir / "report.json"

    @property
    def report_markdown(self):
        return self.build_dir / "REPORT.md"

    @property
    def history_path(self):
        return self.build_dir / "history.jsonl"

    @property
    def manifest_path(self):
        return self.build_dir / "recording_manifest.json"

    @property
    def lock_path(self):
        return self.build_dir / "session.lock"

    def exists(self):
        return self.config.is_file()

    # ------------------------------------------------------------ records

    def session(self):
        return read_json(self.session_path) if self.session_path.is_file() else None

    def save_session(self, data):
        data = dict(data)
        data["updated_at"] = now()
        self.build_dir.mkdir(parents=True, exist_ok=True)
        write_json(self.session_path, data)
        return data

    def update_session(self, **fields):
        data = self.session() or {}
        data.update(fields)
        return self.save_session(data)

    def report(self):
        return read_json(self.report_path) if self.report_path.is_file() else None

    def save_report(self, report):
        self.build_dir.mkdir(parents=True, exist_ok=True)
        write_json(self.report_path, report)

    def append_history(self, entry):
        self.build_dir.mkdir(parents=True, exist_ok=True)
        with self.history_path.open("a") as stream:
            stream.write(json.dumps({"at": now(), **entry}, allow_nan=False) + "\n")

    def history(self):
        if not self.history_path.is_file():
            return []
        return [json.loads(line) for line in self.history_path.read_text().splitlines() if line]

    # --------------------------------------------------------------- lock

    def acquire_lock(self, kind):
        """Refuse to run two sessions on one twin; a dead process's lock is stale."""
        self.build_dir.mkdir(parents=True, exist_ok=True)
        held = live_lock(self.folder)
        if held:
            raise RuntimeError(
                f"{relative_to_root(self.folder)} is busy: {held.get('kind', 'a session')} "
                f"started {held.get('started_at')} (pid {held['pid']}) is still running"
            )
        write_json(self.lock_path, {"pid": os.getpid(), "kind": kind, "started_at": now()})

    def release_lock(self):
        try:
            self.lock_path.unlink()
        except FileNotFoundError:
            pass

    # ------------------------------------------------------------ recording

    def config_error(self):
        """The validation error of config.json, or None when it loads."""
        if not self.exists():
            return "config.json is missing"
        from ..config import load_config

        try:
            load_config(self.config)
        except Exception as error:  # noqa: BLE001 - any validation error is reported
            return f"{type(error).__name__}: {error}"
        return None

    def recording(self):
        """The recording folder the configuration replays (absolute), or None."""
        if not self.exists():
            return None
        from ..config import load_config

        try:
            return Path(load_config(self.config).replay.path)
        except Exception:  # noqa: BLE001 - fall back to the raw JSON for a broken config
            try:
                raw = read_json(self.config).get("replay", {}).get("path")
            except (OSError, ValueError, AttributeError):
                return None
            return (self.folder / raw).resolve() if raw else None

    def recording_name(self):
        recording = self.recording()
        return recording.name if recording else None

    def recording_portable(self):
        """The recording path as the config spells it, relative to the component root."""
        if not self.exists():
            return None
        try:
            raw = read_json(self.config).get("replay", {}).get("path")
        except (OSError, ValueError, AttributeError):
            return None
        return portable_path(self.folder / raw) if raw else None

    # ---------------------------------------------------------------- runs

    def latest_run(self, include_running=False):
        """The most recent finished run of this twin: recorded by the tools, else found in runs/."""
        session = self.session() or {}
        candidates = []
        if session.get("latest_run"):
            candidates.append(from_root(session["latest_run"]))
        report = self.report() or {}
        if report.get("run_directory"):
            candidates.append(from_root(report["run_directory"]))
        for run in reversed(session.get("runs", [])):
            candidates.append(from_root(run))
        for candidate in candidates:
            if is_run_dir(candidate):
                state = run_state(candidate) or {}
                if include_running or state.get("status") not in RUNNING_STATUSES:
                    return candidate
        return self._scan_runs(include_running)

    def _scan_runs(self, include_running=False):
        """Newest run in runs/ that replays this twin's recording (and carries its task text)."""
        if not self.exists() or not RUNS_DIR.is_dir():
            return None
        name = self.recording_name()
        try:
            task = read_json(self.config).get("task")
        except (OSError, ValueError):
            task = None
        matches = []
        for run in RUNS_DIR.iterdir():
            if not is_run_dir(run):
                continue
            state = run_state(run) or {}
            if not include_running and state.get("status") in RUNNING_STATUSES:
                continue
            if name and run_recording_name(run) != name:
                continue
            if task and state.get("task") != task:
                continue
            matches.append(run)
        return sorted(matches)[-1] if matches else None


def resolve_twin(value):
    """A Twin from a task folder, its config.json, or a path relative to the component root."""
    path = from_root(value)
    if path.is_file() and path.name == "config.json":
        path = path.parent
    if not path.is_dir():
        raise FileNotFoundError(f"Twin folder not found: {path}")
    return Twin(path)
