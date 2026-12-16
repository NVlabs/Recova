<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# From one recording to a live gallery

Run these commands in `digital-twin/`. Set `EPISODE` to a [YAM recording](data/README.md#episode-format).

```bash
./run_digital_twin.sh --recording "$EPISODE" \
  --provider openai --model gpt-6.3-astra
```

Open the **localhost URL** printed at startup. The gallery refreshes every
three seconds and keeps the active video playing. It starts with the twin,
then shows verified examples grouped by recovery skill. Each example
includes an instruction and separate failure and recovery clips.

The default port is 8768. If it is busy, the command finds another free
port. The server stays up after the workflow finishes. To share the gallery
offline, copy the entire `build/gallery/` folder from the twin and open
`index.html`. Keep the `media/` subfolder beside it.

The builder checks the scene against the recording. Recova independently
verifies the MuJoCo replay, tests perturbed layouts, tries built-in recoveries
and asks the selected agent to develop controllers for unresolved modes.
Only recoveries that pass simulation checks enter the gallery. Review
`build/REPORT.md` for fidelity, `build/workflow.json` for run details and
`recovery/failures.json` for unresolved cases.

## Setup

Use [the installation guide](README.md#installation) for Linux, Python,
Git LFS, Blender and FFmpeg. The shell wrapper uses the project virtual
environment and installs missing dependencies through uv. For an explicit
installation use `uv sync --locked` and select the extras you need.

| Extra | Purpose |
| --- | --- |
| `--extra autobuild` | Claude Agent SDK |
| `--extra hf` | Download an episode from Hugging Face |
| `--extra grounding` | SAM 2.1 and Grounding DINO for object alignment metrics |

The grounding models can require several GB on first use.
[Review their licenses](../third_party_dependency.LICENSE).
The following checks inspect local dependencies without calling a model.

```bash
./run_digital_twin.sh --doctor --provider openai --model gpt-6.3-astra
./run_digital_twin.sh --doctor --provider claude
./run_digital_twin.sh --doctor --no-agent --blender /opt/blender/blender
```

Use a signed-in Codex CLI for OpenAI or the Claude Agent SDK with a Claude Code
login or `ANTHROPIC_API_KEY`. Account access and quota depend on the provider.
Model runs may incur charges and send task context to that provider. Use a
trusted coding agent and review generated controllers.

## Choosing the input and model

A recording builds into `tasks/TASK/EPISODE` by default. If the task folder
exists, use `--twin` to continue or give `--output` a fresh path. The following
example builds a second version with Claude.

```bash
./run_digital_twin.sh --recording "$EPISODE" \
  --output tasks/TASK/EPISODE-v2 \
  --provider claude --model claude-sonnet-5-5
```

For a dataset folder, supply its full Hugging Face URI. Replace `OWNER/REPO`,
`raw_data` and `TASK/EPISODE` with the dataset and path to your episode.
The downloader reuses a local `data/recordings/TASK/EPISODE` if present.
For private datasets, sign in locally or set `HF_TOKEN` in the environment.
Keep tokens out of command lines, task files and prompts.

```bash
./run_digital_twin.sh \
  --recording hf://datasets/OWNER/REPO/raw_data/TASK/EPISODE \
  --provider openai --model gpt-6.3-astra
```

To download just one episode for later use, this example preserves the
dataset path in `raw_data/` beside the repository.

```bash
uv sync --locked --inexact --extra hf
.venv/bin/hf download OWNER/REPO --repo-type dataset \
  --include 'raw_data/TASK/EPISODE/*' --local-dir ../..
```

Pass `--recording ../../raw_data/TASK/EPISODE` to use that local copy.

| Choice for both stages | How it runs |
| --- | --- |
| `--provider openai --model gpt-6.3-astra` | Uses `codex exec` with a fresh workspace-write session per stage, a structured output schema and the indicated model ID. `codex` is an alias for `openai`. |
| `--provider claude --model claude-sonnet-5-5` | Uses the Claude Agent SDK with Recova's tool hooks. Claude-only controls include `--max-budget-usd`, `--max-turns`, `--permission-mode` and `--fallback-model`. |
| `--provider command --agent-command 'my-agent --model {model}' --model ID` | Runs a trusted local coding-agent adapter as an argument vector without a shell. See below. |

If no provider is specified, an external command selects the command driver,
a `claude*` model selects Claude, and other model names select OpenAI. Without
a model name, the command prefers a locally available Codex CLI, then Claude.
Choose an explicit provider to keep runs consistent across machines. Model IDs
and reasoning effort must be supported by the selected account. The driver
passes `--effort` through, with `max` as the default. Each Claude stage has a
separate default limit of $150 for building and $80 for solving. Set external
provider limits with that provider.

## Render and recovery controls

| Option | Effect |
| --- | --- |
| `--quality draft` | 640 × 360 film, 8 frames per simulation second, 4 samples per pixel. Useful for testing the whole command. |
| `--quality standard` | Default 1280 × 720, 30 frames per simulation second and 24 samples. Draft movies appear first. |
| `--quality high` | 1920 × 1080, 30 frames per simulation second and 40 samples. Allow time for rendering. |
| `--width`, `--fps`, `--samples` | Override individual output parameters. Camera comparisons use their calibrated aspect ratios. |
| `--speed 2` | Encode at twice the sampled frame rate, so a 30 fps simulation plays at 60 fps. Choosing 1, 3 or 4 also works. |
| `--views all` | Film and every available calibrated comparison. Use `film` or e.g. `top,left` to shorten a run. The film is always included. |
| `--device auto` | Use a supported Cycles GPU when available, with CPU fallback. Use `gpu` to require it, or `cpu` for CPU only. |
| `--blender PATH` | Choose Blender explicitly. Otherwise the search uses `BLENDER_BIN`, `.tools/blender`, then `blender` on PATH. |
| `--renderer cycles` | Default. A config can also set `"render": {"engine": "cycles", "device": "auto"}`. The explicit legacy choice is `mujoco`. Missing Blender causes an error. |
| `--no-previews` | Skip the early drafts. |
| `--max-rounds 4` | Build replay budget. |
| `--levels 5:2,10:4,20:6,40:10 --per-level 6 --object-trials 3` | Default shifts in mm and yaw in degrees. Also test the original layout. Five target objects give 40 planned layouts. |
| `--modes-limit 8 --solve-rounds 1 --try-limit 20` | At most eight unresolved modes for the first solving session, with a suggested twenty tries per mode. Further sessions can target additional modes. The number of verified skills depends on the task. |
| `--examples-per-mode 1` | One successful pair for each controller and failure mode. Set 0 for every saved success. Multiple examples appear under their skill. |
| `--port 0`, `--no-serve` | Request any free port, or only write the offline report. |

MuJoCo advances dynamics on the original action and evidence schedule. Blender
renders the saved poses with a moving film camera or the recorded camera
calibration. Gallery speed and image quality do not change the physics.
Standalone `replay.mp4` uses Cycles at the diagnostic clock, including its
endpoint frame. Alignment keyframes, segmentation masks, contact sheets and
the interactive orbit monitor continue to use MuJoCo for measurement.

## Continue or inspect a run

Set `TWIN` to the folder printed by the build.

```bash
./run_digital_twin.sh --twin "$TWIN" --no-agent --quality draft
./run_digital_twin.sh --twin "$TWIN" --report-only --examples-per-mode 0
./run_digital_twin.sh --twin "$TWIN" --serve-only
./run_digital_twin.sh --twin "$TWIN" --status
./run_digital_twin.sh --twin "$TWIN" --stop
```

- `--status` prints the live URL, video counts and the details saved in
  `build/workflow.json`. `agent_stages` lists the build and recovery sessions
  requested for this run. It stays empty for a local replay or report.
  `render_devices` lists the backends used by the published clips, such as
  `OPTIX` or `CPU`. Each clip also records its own device in `gallery.json`.
- `--build-only` skips discovery and renders just the twin. `--no-agent` runs
  physics with built-in and saved controllers on an existing twin.
- `--report-only` checks the recorded replay and regenerates the gallery from
  saved trials without starting a model session. `--serve-only` reopens the
  existing page immediately. Repeated runs reuse verified video hashes.
- `--continue` resumes an interrupted build. `--continue-recovery` picks up the
  saved sweep. Claude can reuse its saved conversation on the same machine.
  Other drivers start a fresh session with the saved task files.
- A changed physical scene, recording or trial plan needs a separate output or
  `--force`. The latter archives the old sweep in `recovery/work/previous` and
  keeps the solution files. Unspecified sweep parameters reuse the saved plan.
  `--overwrite` explicitly allows a new build in an existing task directory.
- `build_digital_twin.sh` also runs the combined workflow. The recovery wrapper
  starts at an existing twin. `serve_digital_twin.sh` opens the detailed
  diagnostic monitor, which is separate from the video gallery.

## Python and other coding agents

Export `EPISODE` or `TWIN` in your shell before invoking Python.

```python
import os

from digital_twin.workflow import run

result = run(
    recording=os.environ["EPISODE"],
    provider="openai",
    model="gpt-6.3-astra",
    quality="standard",
    speed=2,
)
print(result.url, result.index, result.skills, result.examples, result.exit_code)
```

The synchronous API and `python -m digital_twin run` use the same validated
options. The API accepts keyword arguments using underscores. For a saved
sweep, call `run(twin=os.environ["TWIN"], report_only=True, serve=False)`.
A returned result records the outcome. Invalid input, stale data or a render
failure raises an exception. The command also sets its exit code.

The external command receives the stage playbook, prompt and JSON schema on
stdin. The process runs at the component root. It must perform the work in
`RECOVA_OUTPUT` and write a JSON report to `RECOVA_REPORT` or emit only that
JSON on stdout. Send progress to stderr. Environment variables include
`RECOVA_ROOT`, `RECOVA_STAGE` (`build` or `recover`), `RECOVA_MODEL`,
`RECOVA_EFFORT` and `RECOVA_SCHEMA` (the path of the expected JSON schema).
Use an actual coding agent with file and command access. Claude's per-tool
permission hooks are specific to its SDK. Other commands run with their own
permissions. Recova checks the report, protected file inventory, input hashes
and simulator output before publishing.

The source of the shared page is [template.html](digital_twin/gallery/template.html).
The workflow atomically writes the offline data and live catalog. To change
future galleries, edit the source template and use `--report-only` on saved runs.
