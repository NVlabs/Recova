# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Failure discovery and recovery development for a built twin.

A twin replays one demonstration. This package finds out how that replay fails
when the objects are moved, sorts the failures into modes, develops a recovery
for each mode and writes a report:

    recover_digital_twin.sh --twin <task folder>              # sweep, recover, solve, report
    recover_digital_twin.sh --twin <task folder> --no-agent   # built-in recovery only
    recover_digital_twin.sh --twin <task folder> --status     # what exists so far

`python -m digital_twin.autorecover --help` lists the single stages and the
helpers the solving session uses (modes, cases, show, try). See docs/recovery.md.

Modules, in the order a run uses them:

    scene       compile the twin once; the recorded actions and the replay's event schedule
    env         TwinEnvironment: exact replay, perturbed layouts, contact log, snapshots, retry_phase
    perturb     the plan of perturbed layouts
    task        phases and goals read from the original run; labelling a failed grasp
    trials      one layout: the unchanged replay, recovery attempts, continuing the demonstration
    catalog     failure cases sorted into failure modes
    solutions   solution files: loading, matching, the built-in recovery
    pipeline    the stages prepare, sweep and recover
    agent       the coding agent that writes solutions (RECOVERY_PLAYBOOK.md)
    render      clips and contact sheets from saved states
    report      publish the gallery, with a separate opt-in diagnostic renderer
    page        legacy diagnostic HTML
    geometry    rigid-transform helpers

Recovery records live in ``<twin>/recovery/``. The shared report is in ``<twin>/build/gallery/``.
"""

RECOVERY_DIRNAME = "recovery"  # under the twin's task folder
SCENE_DIRNAME = "scene"  # the compiled model and the recorded actions
TRIALS_DIRNAME = "trials"  # one folder per layout
SOLUTIONS_DIRNAME = "solutions"  # one Python file per failure mode
REPORT_DIRNAME = "report"  # index.html and media/
MEDIA_DIRNAME = "media"
TASK_FILENAME = "task.json"  # phases, goals and tolerances
PLAN_FILENAME = "plan.json"  # the perturbed layouts of the sweep
CATALOG_FILENAME = "failures.json"  # failure modes and their cases
TRIAL_FILENAME = "trial.json"  # the record of one layout
