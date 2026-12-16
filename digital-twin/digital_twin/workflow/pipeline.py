# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a verified twin, explore recoveries and stream the results to one local report."""

from __future__ import annotations

import fcntl
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from ..autobuild import defaults, orchestrate
from ..autobuild.providers import check_driver
from ..autobuild.twin import Twin, default_output, from_root, live_lock, resolve_twin
from ..autorecover import agent, pipeline
from ..autorecover.perturb import DEFAULT_GROUP_LEVELS, parse_levels
from ..config import load_config
from ..gallery import Gallery
from ..gallery.render import check_tools
from ..gallery.server import serve
from ..storage import now, read_json, write_json
from .options import Options
from .publish import Publisher
from .source import recording_path
from .trace import check_recovery, confirm


@dataclass(frozen=True)
class Result:
    twin: Path
    index: Path
    url: str | None
    skills: int
    examples: int
    status: str
    exit_code: int


@contextmanager
def _lock(twin):
    twin.build_dir.mkdir(parents=True, exist_ok=True)
    with (twin.build_dir / ".workflow.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another workflow is running for this twin") from error
        if live_lock(twin.folder):
            raise RuntimeError("Another session is working on this twin")
        try:
            yield
        finally:
            if twin.lock_path.is_file() and read_json(twin.lock_path).get("pid") == os.getpid():
                twin.release_lock()


def _resolve(opts):
    if opts.twin:
        twin = resolve_twin(opts.twin)
        if not twin.exists() and not opts.continue_:
            raise FileNotFoundError(f"Missing {twin.config}")
        return twin
    episode = recording_path(opts.recording)
    opts.recording = str(episode)
    folder = from_root(opts.output) if opts.output else default_output(episode)
    twin = Twin(orchestrate.check_output_folder(folder))
    if (twin.exists() or twin.session()) and not opts.overwrite:
        raise FileExistsError(
            f"{folder} already has a build. Use --twin {folder} to reuse it, "
            "or --output tasks/<task>/<new-id> for a separate build."
        )
    return twin


def _session_options(opts, solving=False):
    stage = agent if solving else defaults
    return opts.model_copy(
        update=dict(
            max_turns=opts.max_turns or stage.DEFAULT_MAX_TURNS,
            max_budget_usd=(
                opts.max_budget_usd
                if opts.max_budget_usd is not None
                else stage.DEFAULT_MAX_BUDGET_USD
            )
            if opts.provider == "claude"
            else None,
            continue_=opts.continue_recovery if solving else opts.continue_,
        )
    )


def _build(opts, start_agent):
    if opts.recording or opts.instruction or opts.from_monitor or opts.continue_:
        start_agent("build")
        function = orchestrate.build if opts.recording else orchestrate.improve
        return function(_session_options(opts))
    if opts.rerun:
        return orchestrate.rerun(opts)
    return 0


def _archive(recovery):
    """Explicit --force keeps old trials and solutions available, including partial sweeps."""
    previous = recovery / "work" / "previous" / now().replace(":", "-")
    for name in ("trials", "scene", "task.json", "plan.json", "failures.json"):
        path = recovery / name
        if path.exists():
            previous.mkdir(exist_ok=True, parents=True)
            path.rename(previous / name)
    if previous.exists():
        print(f"[sweep] prior results saved to {previous}", flush=True)


def _sweep_options(opts, recovery):
    """Continue the existing plan unless the caller explicitly requests different settings."""
    values = dict(
        group_levels=parse_levels(opts.levels) if opts.levels else DEFAULT_GROUP_LEVELS,
        per_level=opts.per_level,
        object_trials=opts.object_trials,
        seed=opts.seed,
        settle_s=opts.settle,
    )
    plan = recovery / "plan.json"
    if plan.is_file() and not opts.force:
        saved = read_json(plan)["settings"]
        for name in values:
            field = {"group_levels": "levels", "settle_s": "settle"}.get(name, name)
            if field not in opts.model_fields_set:
                values[name] = saved[name]
    return values


def _explore(opts, folder, recovery, publisher, trace, start_agent):
    if opts.report_only:
        return 0, None
    if opts.force:
        _archive(recovery)
    publisher.status("Checking the recorded grasps")
    recovery, _, task = pipeline.prepare(folder)
    check_recovery(recovery, trace)
    publisher.status("Testing new layouts")
    pipeline.sweep(recovery, task, workers=opts.workers, **_sweep_options(opts, recovery))
    publisher.status("Testing recovery skills")

    def verify():
        catalog = pipeline.recover_rounds(
            recovery,
            workers=opts.workers,
            max_rounds=opts.recovery_rounds,
            on_round=publisher.cases,
        )
        publisher.cases()
        return catalog

    catalog = verify()
    code = 0
    if not opts.no_agent:
        requested = set()
        for i in range(opts.solve_rounds):
            remaining = {
                **catalog,
                "modes": [m for m in catalog["modes"] if m["id"] not in requested],
            }
            targets = agent.targets(remaining, opts.modes_limit)
            if not targets:
                break
            requested.update(m["id"] for m in targets)
            publisher.status(f"Exploring recoveries for {len(targets)} failure modes")
            start_agent("recover")
            session = _session_options(opts, solving=True)
            if i:
                session.continue_ = False
            code = agent.solve(folder, catalog, targets, session)
            if code:
                break
            # Only publish results after the session integrity check and a physical re-test.
            catalog = verify()
    print(
        f"[sweep] {catalog['trials_done']} valid layouts · "
        f"{catalog['open_loop_success']} completed as recorded · "
        f"{catalog['rollout_success']} with recoveries",
        flush=True,
    )
    if catalog["trials_error"] or catalog["solution_problems"]:
        print(
            "[sweep] Some trial or controller files failed. See recovery/failures.json.", flush=True
        )
        code = code or defaults.EXIT_FAILED
    return code, catalog


def _name(twin):
    return twin.folder.parent.name.replace("_", " ").strip().capitalize() or twin.folder.name


def _instruction(twin, cfg, recording=None):
    path = Path(cfg.replay.path if cfg else recording) if cfg or recording else None
    paths = [path / "metadata.json"] if path else []
    if cfg:
        paths.append(twin.report_path)
    for path in paths:
        if path.is_file():
            info = read_json(path)
            text = info.get("task_name") or info.get("instruction")
            if isinstance(text, str) and text.strip():
                return text.strip()
    return cfg.task.split(" — ")[0].rstrip(".") + "." if cfg else ""


def execute(opts: Options) -> Result:
    twin = _resolve(opts)
    with _lock(twin):
        folder = twin.folder
        recovery = folder / "recovery"
        work = twin.work_dir / "workflow"
        state_path = twin.build_dir / "workflow.json"
        cfg = load_config(twin.config) if twin.exists() and not opts.recording else None
        settings = opts.settings(cfg.render if cfg else None)
        tools = check_tools(settings)
        gallery = Gallery(
            twin.build_dir / "gallery",
            opts.title or _name(twin),
            _instruction(twin, cfg, opts.recording),
            speed=opts.speed,
        )
        gallery.data["renderer"] = "Blender Cycles" if settings.engine == "cycles" else "MuJoCo"
        gallery.publish(
            "Building the digital twin" if opts.recording else "Checking the digital twin"
        )
        url = serve(gallery.directory, opts.port) if opts.serve else None
        print(f"[gallery] {url or gallery.index}", flush=True)
        started = now()
        run = dict(
            started=started,
            state="running",
            provider=None,
            model=None,
            agent_stages=[],
            renderer=gallery.data["renderer"],
            speed=opts.speed,
            url=url,
        )
        write_json(state_path, run)

        def start_agent(stage):
            check_driver(opts.provider, opts.agent_command)
            run.update(provider=opts.provider, model=opts.model)
            run["agent_stages"].append(stage)
            write_json(state_path, run)

        def finish(status, message, code):
            gallery.publish(message, status)
            result = Result(
                folder,
                gallery.index,
                url,
                len(gallery.data["skills"]),
                len(gallery.data["recovery"]),
                status,
                code,
            )
            videos = list(gallery.data["twin"])
            for case in gallery.data["recovery"]:
                videos.extend([case["failure"], case["repair"]])
            run.update(
                state=status,
                render_devices=sorted({v["device"] for v in videos if v.get("device")}),
                finished=now(),
                skills=result.skills,
                examples=result.examples,
                exit_code=code,
            )
            write_json(state_path, run)
            print(
                f"[gallery] {result.skills} skills · {result.examples} examples · "
                f"{url or gallery.index}",
                flush=True,
            )
            return result

        try:
            code = _build(opts, start_agent)
            if code:
                return finish("error", "Build stopped. See the session record.", code)
            cfg = load_config(twin.config)
            if opts.recording and Path(cfg.replay.path).resolve() != Path(opts.recording).resolve():
                raise ValueError("The build returned a different recording")
            next_settings = opts.settings(cfg.render)
            if settings != next_settings:
                tools = check_tools(next_settings)
            gallery.data.update(
                instruction=_instruction(twin, cfg),
                renderer="Blender Cycles" if next_settings.engine == "cycles" else "MuJoCo",
            )
            run.update(
                renderer=gallery.data["renderer"],
                rendering=tools[1],
                render_settings=dict(
                    engine=next_settings.engine,
                    width=next_settings.width,
                    fps=next_settings.fps,
                    samples=next_settings.samples,
                    views=opts.views,
                    device=next_settings.device,
                    speed=next_settings.speed,
                ),
                build_status=(twin.report() or {}).get("status"),
            )
            gallery.publish("Replaying the recorded actions in MuJoCo")
            trace = confirm(twin, work, fresh=opts.rerun)
            run.update(
                scene=trace.scene_id,
                action_hash=trace.audit["inputs"]["action_hash"],
                steps=trace.audit["steps"],
                control_samples=len(trace.clock),
            )
            write_json(state_path, run)
            if not opts.build_only and not opts.force:
                check_recovery(recovery, trace)
            if opts.report_only and not (recovery / "task.json").is_file():
                raise ValueError("No recovery run to display. Use --build-only for the film alone.")
            publisher = Publisher(gallery, opts, cfg, trace, work, recovery, tools)
            try:
                publisher.start()
                if not opts.build_only:
                    code, catalog = _explore(opts, folder, recovery, publisher, trace, start_agent)
                    if catalog:
                        run.update(
                            failure_modes=len(catalog["modes"]),
                            modes_solved=sum(m["status"] == "solved" for m in catalog["modes"]),
                            remaining_cases=sum(len(m["open_cases"]) for m in catalog["modes"]),
                            valid_layouts=catalog["trials_done"],
                            recorded_success=catalog["open_loop_success"],
                            recovery_success=catalog["rollout_success"],
                        )
                publisher.finish(not opts.build_only)
            finally:
                publisher.close()
            if code:
                return finish("error", "Some runs need review. Showing verified results.", code)
            message = (
                ""
                if opts.build_only or gallery.data["skills"]
                else ("No successful recovery pairs were recorded in this sweep.")
            )
            return finish("completed", message, 0)
        except BaseException as error:
            interrupted = isinstance(error, KeyboardInterrupt)
            finish(
                "error",
                "Run interrupted. Completed videos are available."
                if interrupted
                else "The run stopped. Check the terminal for details.",
                130 if interrupted else 2,
            )
            raise
