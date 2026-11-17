# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a twin session may touch: tool allowlists, path guards and an integrity inventory.

Three layers keep an unattended session inside its lane:

1. Claude Code permission rules (`ALLOWED_TOOLS` / `DISALLOWED_TOOLS`): in
   `acceptEdits` mode only the listed shell command families run; anything
   else is denied without a prompt.
2. `Guard`: PreToolUse checks on file edits and on the path arguments of
   destructive shell commands (including wrappers such as `timeout`, `find
   -delete`, `xargs rm`, in-place `sed`, `sort -o`, `ffmpeg` outputs,
   redirections and unexpanded globs); compound commands, control flow, `cd`
   and command or process substitution are refused outright. Recordings,
   runs, scenes, skills, the other task folders and the harness code are
   read-only; a building session may write its output folder, the rest of
   the component and /tmp.
3. `inventory` / `inventory_changes`: sizes and modification times of the
   protected files that existed before a session, compared afterwards, catch
   whatever the first two layers cannot see (for example a Python script
   that deletes a run). Run folders are append-only: new runs are expected,
   changes to the files listed for pre-existing ones are not. What a session
   creates itself (its runs, its records) cannot be baselined; the
   verification of the report and the confirmation run cover it.
"""

from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass
from pathlib import Path

from . import RECORDINGS_DIR, RUNS_DIR, TASKS_DIR, TWIN_ROOT

# In acceptEdits mode file edits inside the component are auto-approved and
# only these shell command families run; everything else is denied
# automatically (nobody answers prompts in an unattended session).
ALLOWED_TOOLS = [
    "Read", "Write", "Edit", "MultiEdit", "Glob", "Grep", "NotebookEdit", "TodoWrite",
    "Bash(python *)", "Bash(python3 *)", "Bash(.venv/bin/python *)", "Bash(uv run *)",
    "Bash(ls)", "Bash(ls *)", "Bash(cat *)", "Bash(head *)", "Bash(tail *)", "Bash(wc *)",
    "Bash(grep *)", "Bash(find *)", "Bash(diff *)", "Bash(du *)", "Bash(file *)", "Bash(stat *)",
    "Bash(echo *)", "Bash(printf *)", "Bash(date)", "Bash(date *)", "Bash(pwd)", "Bash(which *)",
    "Bash(env)", "Bash(printenv *)", "Bash(nproc)", "Bash(nvidia-smi)", "Bash(nvidia-smi *)",
    "Bash(mkdir *)", "Bash(cp *)", "Bash(mv *)", "Bash(rm *)", "Bash(touch *)",
    "Bash(sort *)", "Bash(uniq *)", "Bash(cut *)", "Bash(tr *)", "Bash(sed *)", "Bash(awk *)",
    "Bash(xargs *)", "Bash(jq *)", "Bash(timeout *)", "Bash(sleep *)", "Bash(true)", "Bash(test *)",
    "Bash(ffmpeg *)", "Bash(ffprobe *)",
    "Bash(git status)", "Bash(git status *)", "Bash(git diff)", "Bash(git diff *)",
    "Bash(git log *)", "Bash(git show *)",
]  # fmt: skip
# Denied in every mode, including bypassPermissions.
DISALLOWED_TOOLS = [
    "Bash(sudo *)", "Bash(su *)", "Bash(curl *)", "Bash(wget *)", "Bash(ssh *)", "Bash(scp *)",
    "Bash(git push *)", "Bash(git reset *)", "Bash(git clean *)", "Bash(git commit *)",
    "Bash(git rebase *)", "Bash(git checkout *)", "Bash(git restore *)", "Bash(git stash *)",
    "Bash(pip *)", "Bash(pip3 *)", "Bash(uv add *)", "Bash(uv remove *)", "Bash(uv pip *)",
    "Bash(uv sync *)", "Bash(uv lock *)", "Bash(npm *)", "Bash(apt *)", "Bash(apt-get *)",
    "WebFetch", "WebSearch",
]  # fmt: skip

DESTRUCTIVE_PATTERNS = [
    (re.compile(r"(^|[;&|(]\s*)sudo\b"), "sudo is not available in twin sessions"),
    (
        re.compile(
            r"\bgit\s+(push|reset\s+--hard|clean\b|checkout\s+--|restore\b|rebase\b|branch\s+-[dD]\b|stash\s+(drop|clear)|commit\b)"
        ),
        "git history must stay untouched; the user commits",
    ),
]
ONE_COMMAND = (
    "run one plain command from the component root (a helper script under the work folder "
    "for anything longer)"
)
# Shell commands whose path arguments must not point into protected folders:
# every argument for the first set, only the destination for the second.
DESTRUCTIVE_COMMANDS = {
    "rm", "rmdir", "unlink", "mv", "dd", "shred", "truncate", "tee", "chmod", "chown",
}  # fmt: skip
VALUE_OPTIONS = {  # options of destructive commands whose next token is a value, not a path
    "truncate": {"-s", "--size", "-r", "--reference"},
    "shred": {"-n", "--iterations", "-s", "--size", "--random-source"},
    "chmod": {"--reference"},
    "chown": {"--reference", "--from"},
}
IN_PLACE_EDITORS = {"sed", "perl"}  # destructive only with an in-place flag
DESTINATION_COMMANDS = {"cp", "rsync", "ln", "install"}
TARGET_DIRECTORY_COMMANDS = {"cp", "mv", "ln", "install"}  # accept -t DIR / --target-directory
COMMAND_WRAPPERS = {"timeout", "nice", "time", "exec", "nohup", "command", "do", "then", "else"}
WRAPPER_VALUE_OPTIONS = {
    "timeout": {"-s", "--signal", "-k", "--kill-after"},
    "nice": {"-n", "--adjustment"},
    "exec": {"-a"},
}
CONTROL_WORDS = {
    "for", "while", "until", "if", "case", "select", "function", "eval", "source", ".",
    "bash", "sh", "zsh", "dash", "ksh",
}  # fmt: skip
XARGS_VALUE_OPTIONS = {
    "-n", "-I", "-P", "-d", "-s", "-L", "-a", "-E", "-l", "--max-args", "--max-procs",
    "--delimiter", "--max-chars", "--max-lines", "--arg-file", "--eof", "--replace",
}  # fmt: skip
FIND_ACTIONS = {"-delete", "-exec", "-execdir", "-ok", "-okdir"}
FIND_WRITE_ACTIONS = {"-fprint", "-fprint0", "-fls", "-fprintf"}
SORT_VALUE_LETTERS = "ktSTo"  # short options of sort that take a value
GLOB_CHARACTERS = "*?["
EXPANSION_CHARACTERS = "$`{}"
ENV_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
DURATION = re.compile(r"^\d+(\.\d+)?[smhd]?$")
REDIRECTION = re.compile(r"^(\d*)(>>?|&>>?|>\|)(.*)$")
PUNCTUATION = ";&|()"

# The harness and the simulation core are read-only for the session; builders,
# tests and docs stay writable for building sessions (new builders and
# additive options are allowed).
HARNESS_PATHS = (
    "digital_twin/autobuild",
    "digital_twin/analysis",
    "digital_twin/monitor",
    "digital_twin/replay",
    "digital_twin/scene",
    "digital_twin/skills",
    "digital_twin/__init__.py",
    "digital_twin/__main__.py",
    "digital_twin/agent.py",
    "digital_twin/config.py",
    "digital_twin/media.py",
    "digital_twin/runner.py",
    "digital_twin/storage.py",
    "build_digital_twin.sh",
    "serve_digital_twin.sh",
    "pyproject.toml",
    "uv.lock",
)
INVENTORY_FILE_LIMIT = 50_000
BYTECODE_SUFFIXES = {".pyc", ".pyo"}
RECORD_DIRNAMES = {"build"}  # agent-session records inside a task folder


def task_entries_to_protect(output):
    """Every entry under tasks/ except the output folder and its ancestors' own paths."""
    entries = []
    if not TASKS_DIR.is_dir():
        return entries
    for family in sorted(TASKS_DIR.iterdir()):
        resolved = family.resolve()
        if resolved == output or resolved in output.parents:
            if family.is_dir():
                for task in sorted(family.iterdir()):
                    task_resolved = task.resolve()
                    if task_resolved != output and task_resolved not in output.parents:
                        entries.append(task_resolved)
            continue
        entries.append(resolved)
    return entries


def _inside(path, roots):
    return any(path == root or root in path.parents for root in roots)


# ----------------------------------------------------------------- parsing


def substitution_reason(command):
    """Why a command's raw text is refused before parsing: substitutions and groups."""
    quote = None
    i = 0
    while i < len(command):
        c = command[i]
        if quote:
            if c == "\\" and quote == '"':
                i += 2
                continue
            if c == quote:
                quote = None
            elif quote == '"' and c == "$" and command[i + 1 : i + 2] == "(":
                return "command substitution is not available; " + ONE_COMMAND
            elif quote == '"' and c == "`":
                return "command substitution is not available; " + ONE_COMMAND
            i += 1
            continue
        if c == "\\":
            i += 2
            continue
        if c in "'\"":
            quote = c
        elif c == "`":
            return "command substitution is not available; " + ONE_COMMAND
        elif c == "$" and command[i + 1 : i + 2] in {"(", "{"}:
            if command[i + 1 : i + 3] == "((" or command[i + 1 : i + 2] == "(":
                return "command substitution is not available; " + ONE_COMMAND
        elif c in "<>" and command[i + 1 : i + 2] == "(":
            return "process substitution is not available; " + ONE_COMMAND
        i += 1
    return None


def _tokens(command):
    """Shell words with unquoted ; & | ( ) as their own tokens; newlines separate commands."""
    text = command.replace("\n", " ; ").replace(">|", ">")  # clobber redirect is a redirect
    lexer = shlex.shlex(text, posix=True, punctuation_chars=PUNCTUATION)
    lexer.whitespace_split = True
    try:
        return list(lexer)
    except ValueError:
        return text.split()


def _segments(tokens):
    """Tokens of each simple command of a pipeline / command list."""
    segments, current = [], []
    for token in tokens:
        if token and all(c in PUNCTUATION for c in token) or token in {"{", "}"}:
            if current:
                segments.append(current)
            current = []
        else:
            current.append(token)
    if current:
        segments.append(current)
    return segments


def _split_redirections(segment):
    """(words without redirections, redirection targets) of one simple command."""
    words, targets = [], []
    skip = False
    for index, token in enumerate(segment):
        if skip:
            skip = False
            continue
        match = REDIRECTION.match(token)
        if not match:
            words.append(token)
            continue
        target = match.group(3)
        if target.startswith("&"):
            continue  # file descriptor duplication such as 2>&1
        if not target and index + 1 < len(segment):
            target = segment[index + 1]
            skip = True
        if target:
            targets.append(("redirect into", target))
    return words, targets


def _strip_wrappers(segment):
    """Drop leading VAR=value assignments and command wrappers with their own options.

    Returns (remaining words, refusal reason or None).
    """
    i = 0
    while i < len(segment):
        token = segment[i]
        if ENV_ASSIGNMENT.match(token):
            i += 1
            continue
        name = token.rsplit("/", 1)[-1]
        if name == "env":
            i += 1
            while i < len(segment):
                option = segment[i]
                if option in {"-S", "--split-string"} or option.startswith("--split-string="):
                    return [], "env -S is not available; " + ONE_COMMAND
                if option in {"-C", "--chdir"} or option.startswith("--chdir="):
                    return [], "env --chdir changes the working directory; cd is not available"
                if option in {"-u", "--unset"}:
                    i += 2
                    continue
                if option.startswith("-") or ENV_ASSIGNMENT.match(option):
                    i += 1
                    continue
                break
            continue
        if name not in COMMAND_WRAPPERS:
            break
        i += 1
        values = WRAPPER_VALUE_OPTIONS.get(name, set())
        while i < len(segment):
            option = segment[i]
            if option.startswith("-"):
                i += 2 if option in values else 1
                continue
            if name == "timeout" and DURATION.match(option):
                i += 1
                continue
            break
    return segment[i:], None


def _positionals(arguments, value_options=()):
    result, skip = [], False
    for token in arguments:
        if skip:
            skip = False
            continue
        if token in value_options:
            skip = True
            continue
        if not token.startswith("-"):
            result.append(token)
    return result


def _after_xargs(arguments):
    """(replacement placeholder or None, the command xargs runs) skipping xargs' options."""
    placeholder = None
    i = 0
    while i < len(arguments) and arguments[i].startswith("-"):
        option = arguments[i]
        if option in {"-I", "--replace"}:
            placeholder = arguments[i + 1] if i + 1 < len(arguments) else "{}"
            i += 2
        elif option.startswith("-I") or option.startswith("--replace="):
            placeholder = option[2:] if option.startswith("-I") else option.split("=", 1)[1]
            i += 1
        elif option == "-i":
            placeholder = "{}"
            i += 1
        elif option.startswith("-i"):
            placeholder = option[2:]
            i += 1
        elif option in XARGS_VALUE_OPTIONS:
            i += 2
        else:
            i += 1
    return placeholder, arguments[i:]


def _in_place(arguments):
    """Whether a sed/perl argument list asks for in-place editing."""
    for token in arguments:
        if token.startswith("--"):
            if token == "--in-place" or token.startswith("--in-place="):
                return True
        elif token.startswith("-") and "i" in token[1:]:
            return True
    return False


SCRIPT_OPTIONS = {"-e", "--expression", "-f", "--file", "-E"}


def _edited_files(arguments):
    """Positional arguments of an in-place sed/perl that may name files (the script is skipped)."""
    files, skip = [], False
    for token in arguments:
        if skip:
            skip = False
            continue
        if token in SCRIPT_OPTIONS:
            skip = token != "-E"
            continue
        if token.startswith("-"):
            continue
        if any(c in token for c in GLOB_CHARACTERS + EXPANSION_CHARACTERS + "~"):
            files.append(token)
            continue
        path = _as_path(token)
        if path is not None and path.exists():
            files.append(token)
    return files


def _find_starts(arguments):
    """Start points of a find command (defaults to the current directory)."""
    starts, i = [], 0
    while i < len(arguments):
        token = arguments[i]
        if token in {"-H", "-L", "-P"} or token.startswith("-O"):
            i += 1
            continue
        if token == "-D":
            i += 2
            continue
        if token.startswith("-") or token in {"(", "!", ")"}:
            break
        starts.append(token)
        i += 1
    return starts or ["."]


def _find_targets(arguments):
    targets = []
    if any(t in FIND_ACTIONS for t in arguments):
        targets += [("find -delete/-exec inside", t) for t in _find_starts(arguments)]
    for index, token in enumerate(arguments):
        if token in FIND_WRITE_ACTIONS and index + 1 < len(arguments):
            targets.append(("find -fprint into", arguments[index + 1]))
        if token in {"-exec", "-execdir", "-ok", "-okdir"}:
            sub = []
            for word in arguments[index + 1 :]:
                if word in {";", "+", r"\;"}:
                    break
                sub.append(word)
            if sub:
                inner = sub[0].rsplit("/", 1)[-1]
                arguments_inner = [w for w in sub[1:] if w != "{}" and "{}" not in w]
                targets += _command_targets(inner, arguments_inner, [])
    return targets


def _fed_paths(previous):
    """Paths a piped-in command list comes from: find's start points, else positionals."""
    if not previous:
        return []
    verb = previous[0].rsplit("/", 1)[-1]
    if verb == "find":
        return _find_starts(previous[1:])
    return _positionals(previous[1:])


def _sort_targets(arguments):
    targets = []
    index = 0
    while index < len(arguments):
        token = arguments[index]
        if token in {"-o", "--output"} and index + 1 < len(arguments):
            targets.append(("sort -o into", arguments[index + 1]))
            index += 2
            continue
        if token.startswith("--output="):
            targets.append(("sort -o into", token.split("=", 1)[1]))
        elif token.startswith("-") and not token.startswith("--"):
            for position, letter in enumerate(token[1:], start=1):
                if letter in SORT_VALUE_LETTERS:
                    value = token[position + 1 :]
                    if not value and index + 1 < len(arguments):
                        value = arguments[index + 1]
                        if letter == "o":
                            targets.append(("sort -o into", value))
                        index += 1
                    elif letter == "o":
                        targets.append(("sort -o into", value))
                    break
        index += 1
    return targets


def _command_targets(verb, arguments, previous):
    """Path targets of one simple command; `previous` is the segment feeding it (pipes)."""
    targets = []
    if verb == "xargs":
        placeholder, rest = _after_xargs(arguments)
        if not rest:
            return targets
        inner = rest[0].rsplit("/", 1)[-1]
        inner_arguments = [t for t in rest[1:] if not (placeholder and placeholder in t)]
        if inner in DESTRUCTIVE_COMMANDS | IN_PLACE_EDITORS | {"find"}:
            # The piped-in names come from the previous command's paths.
            targets += [(f"xargs {inner} over", t) for t in _fed_paths(previous)]
        return targets + _command_targets(inner, inner_arguments, previous)
    if verb == "find":
        return _find_targets(arguments)
    if verb == "sort":
        return _sort_targets(arguments)
    if verb == "ffmpeg":
        last = arguments[-1] if arguments else ""
        return [("ffmpeg into", last)] if last and not last.startswith("-") else []
    if verb in IN_PLACE_EDITORS:
        if _in_place(arguments):
            targets += [(f"{verb} -i inside", t) for t in _edited_files(arguments)]
        return targets
    if verb == "dd":
        return [("dd into", t[3:]) for t in arguments if t.startswith("of=")]
    if verb in DESTRUCTIVE_COMMANDS:
        values = VALUE_OPTIONS.get(verb, set())
        return [(f"{verb} inside", t) for t in _positionals(arguments, values)]
    if verb in DESTINATION_COMMANDS:
        if verb in TARGET_DIRECTORY_COMMANDS:
            for index, token in enumerate(arguments):
                if token in {"-t", "--target-directory"} and index + 1 < len(arguments):
                    return [(f"{verb} into", arguments[index + 1])]
                if token.startswith("--target-directory="):
                    return [(f"{verb} into", token.split("=", 1)[1])]
        positionals = _positionals(arguments)
        if positionals:
            return [(f"{verb} into", positionals[-1])]
    return targets


def _write_targets(command):
    """(verb, target) pairs for every path a command could write, move or delete.

    Raises ValueError with a reason for command shapes the guard refuses to parse.
    """
    targets = []
    previous = []
    for raw_segment in _segments(_tokens(command)):
        words, redirections = _split_redirections(raw_segment)
        targets += redirections
        segment, reason = _strip_wrappers(words)
        if reason:
            raise ValueError(reason)
        if not segment:
            previous = words
            continue
        verb = segment[0].rsplit("/", 1)[-1]
        if verb in CONTROL_WORDS:
            raise ValueError("shell control flow and subshells are not available; " + ONE_COMMAND)
        if verb in {"cd", "pushd", "popd"}:
            raise ValueError(
                "run commands from the component root with paths relative to it; cd is not available"
            )
        targets += _command_targets(verb, segment[1:], previous)
        previous = segment
    return targets


def _as_path(token):
    """The absolute path a shell token names, or None for non-path tokens."""
    if not token or token in {"/dev/null", "/dev/stdout", "/dev/stderr", "-"}:
        return None
    if token.startswith(("http:", "https:")):
        return None
    token = token.replace("${HOME}", "~").replace("$HOME", "~")
    path = Path(os.path.expanduser(token))
    if not path.is_absolute():
        path = TWIN_ROOT / path
    try:
        return path.resolve()
    except OSError:
        return None


def _glob_prefix(token):
    """The literal directory before the first glob character of `token`."""
    cut = min(token.index(c) for c in GLOB_CHARACTERS if c in token)
    literal = token[:cut]
    return literal[: literal.rfind("/") + 1] or "."


@dataclass
class Guard:
    """Roots the session may write (output last) and roots it must never write or delete.

    `allowed` lists the paths a session may write even inside a protected root
    (by default just the output folder).
    """

    writable: list
    protected: list
    output: Path
    allowed: list | None = None

    def __post_init__(self):
        if self.allowed is None:
            self.allowed = [self.output]

    @staticmethod
    def _base_protected(recordings=(), extra_protected=()):
        protected = [RECORDINGS_DIR.resolve(), RUNS_DIR.resolve(), (TWIN_ROOT / "scenes").resolve()]
        protected += [(TWIN_ROOT / relative).resolve() for relative in HARNESS_PATHS]
        protected += [Path(p).resolve() for p in list(recordings) + list(extra_protected) if p]
        # Resolved targets of the data/recordings links are protected too (raw data roots).
        if RECORDINGS_DIR.is_dir():
            for task in RECORDINGS_DIR.iterdir():
                if task.is_dir():
                    for link in task.iterdir():
                        if link.is_symlink():
                            protected.append(link.resolve())
        return protected

    @classmethod
    def for_output(cls, output, recordings=(), extra_protected=()):
        """A building session: the output task folder is writable, every other twin is not."""
        output = Path(output).resolve()
        protected = cls._base_protected(recordings, extra_protected)
        protected += task_entries_to_protect(output)
        writable = [TWIN_ROOT.resolve(), Path("/tmp").resolve(), output]
        return cls(writable=writable, protected=sorted(set(protected)), output=output)

    def is_allowed(self, path):
        return _inside(path, self.allowed)

    def _protected_below(self, path):
        """Protected roots at or below `path` that are not allowed writes."""
        return [
            root
            for root in self.protected
            if (root == path or path in root.parents) and not self.is_allowed(root)
        ]

    def _resolved_violation(self, raw_path, path, verb):
        if not self.is_allowed(path) and _inside(path, self.protected):
            return (
                f"{raw_path} is read-only in twin sessions (recordings, runs, scenes, skills, "
                f"accepted twins and the harness are protected); {verb} "
                f"{_label(self.output)} instead"
            )
        if not _inside(path, self.writable):
            return (
                f"{raw_path} is outside what this session may write; {verb} "
                f"{_label(self.output)} instead"
            )
        return None

    def path_violation(self, raw_path, verb="write to"):
        if not raw_path:
            return None
        expanded = raw_path.replace("${HOME}", "~").replace("$HOME", "~")
        if any(c in expanded for c in EXPANSION_CHARACTERS):
            return (
                f"{raw_path} contains a shell expansion; name the files inside "
                f"{_label(self.output)} explicitly"
            )
        if any(c in raw_path for c in GLOB_CHARACTERS):
            prefix = _glob_prefix(raw_path)
            tail = raw_path[len(prefix) :] if raw_path.startswith(prefix) else raw_path
            if ".." in tail.split("/") or any(part.startswith(".") for part in tail.split("/")):
                return (
                    f"{raw_path} is a pattern that can climb out of its folder; name the files "
                    f"inside {_label(self.output)} explicitly"
                )
            path = _as_path(prefix)
            if path is not None and self._protected_below(path):
                return (
                    f"{raw_path} is a pattern that can expand into read-only files; name the "
                    f"files inside {_label(self.output)} explicitly"
                )
            whole = _as_path(raw_path)
            if whole is not None:
                reason = self._resolved_violation(raw_path, whole, verb)
                if reason:
                    return reason
            raw_path = prefix
        path = _as_path(raw_path)
        if path is None:
            return None
        return self._resolved_violation(raw_path, path, verb)

    def write_violation(self, raw_path):
        if not raw_path:
            return None
        return self.path_violation(raw_path, verb="write to")

    def bash_violation(self, command):
        for pattern, reason in DESTRUCTIVE_PATTERNS:
            if pattern.search(command):
                return reason
        reason = substitution_reason(command)
        if reason:
            return reason
        try:
            targets = _write_targets(command)
        except ValueError as refusal:
            return str(refusal)
        for verb, target in targets:
            reason = self.path_violation(target, verb=verb)
            if reason:
                return reason
        return None


# ------------------------------------------------------------------ inventory


def _inventory_roots(guard):
    roots = []
    runs = RUNS_DIR.resolve()
    for root in guard.protected:
        if root == RECORDINGS_DIR.resolve():
            continue  # raw recordings are hashed separately
        if root != runs and not _inside(root, [TWIN_ROOT.resolve()]):
            continue  # data roots (recording link targets) can be huge
        if guard.is_allowed(root):
            continue
        roots.append(root)
    return roots


def _other_session_record(path):
    """Whether `path` is inside another task folder's build/ records (session-owned)."""
    try:
        parts = path.resolve().relative_to(TASKS_DIR.resolve()).parts
    except ValueError:
        return False
    return len(parts) > 2 and parts[2] in RECORD_DIRNAMES


# Files listed per run: a replay run's state and round results.
RUN_INVENTORY_FILES = ("state.json", "config.json")
RUN_INVENTORY_GLOBS = ("round_*/replay_result.json",)


def _run_in_progress(run):
    """Whether a run folder is still being written by a live process (another session's)."""
    import json

    for name, key in (("state.json", "status"),):
        path = run / name
        if not path.is_file():
            continue
        try:
            record = json.loads(path.read_text(), parse_constant=lambda _: None)
        except (OSError, ValueError):
            continue
        if not isinstance(record, dict) or record.get(key) != "running":
            continue
        pid = record.get("pid")
        if pid is None:
            return True  # a replay run records no pid; trust its status
        return isinstance(pid, int) and not isinstance(pid, bool) and _pid_alive(pid)
    return False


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


def inventory(guard):
    """{relative path: [size, mtime_ns]} of every file under the protected component roots.

    Runs are listed by their state, round and episode summaries only, so an
    inventory stays small even with many replays. Bytecode caches, the
    session records of other twins and runs still in progress (both written
    by other live sessions) are skipped; the guard still refuses writes to them.
    """
    listing = {}
    runs = RUNS_DIR.resolve()
    for root in _inventory_roots(guard):
        if root == runs:
            for run in sorted(runs.glob("*")) if runs.is_dir() else []:
                if _run_in_progress(run):
                    continue
                paths = [run / name for name in RUN_INVENTORY_FILES]
                for pattern in RUN_INVENTORY_GLOBS:
                    paths += sorted(run.glob(pattern))
                for path in paths:
                    if path.is_file():
                        _record(listing, path)
            continue
        if root.is_file():
            _record(listing, root)
            continue
        if not root.is_dir():
            continue
        count = 0
        for path in root.rglob("*"):
            if "__pycache__" in path.parts or path.suffix in BYTECODE_SUFFIXES:
                continue
            if guard.is_allowed(path) or _other_session_record(path):
                continue
            if path.is_file() and not path.is_symlink():
                _record(listing, path)
                count += 1
                if count > INVENTORY_FILE_LIMIT:
                    listing[f"{_label(root)}/..."] = ["too many files to inventory", 0]
                    break
    return listing


def _label(path):
    try:
        return str(path.relative_to(TWIN_ROOT.resolve()))
    except ValueError:
        pass
    runs = RUNS_DIR.resolve()
    try:
        return "runs/" + str(path.relative_to(runs)) if path != runs else "runs"
    except ValueError:
        return str(path)


def _record(listing, path):
    try:
        stat = path.stat()
    except OSError:
        return
    listing[_label(path)] = [stat.st_size, stat.st_mtime_ns]


# Folders a session may add to (new replays) but never change.
APPEND_ONLY_PREFIXES = ("runs/",)


def inventory_changes(before, after, append_only=APPEND_ONLY_PREFIXES):
    """Human-readable differences between two inventories.

    New files under an append-only prefix are not changes: a session creates
    run folders by design; it must only never modify or delete existing ones.
    """
    changes = []
    for name in sorted(set(before) | set(after)):
        if name not in after:
            changes.append(f"{name} (removed)")
        elif name not in before:
            if not name.startswith(tuple(append_only)):
                changes.append(f"{name} (added)")
        elif before[name] != after[name]:
            changes.append(f"{name} (modified)")
    return changes
