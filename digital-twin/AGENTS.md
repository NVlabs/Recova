<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Recova digital twins

For a new YAM demonstration, start in this directory and use the shared workflow.

```bash
./run_digital_twin.sh --recording "$EPISODE" --provider openai --model gpt-6.3-astra
```

Use the requested provider and model. Claude uses `--provider claude --model claude-sonnet-5-5`.
A trusted external adapter uses `--provider command --agent-command 'my-agent --model {model}' --model ID`.
See [the workflow guide](WORKFLOW.md) for the adapter contract and the Python API.

If you are the agent already working **inside** the build or solve stage, use the supplied
[builder](digital_twin/autobuild/PLAYBOOK.md) or [solver](digital_twin/autorecover/RECOVERY_PLAYBOOK.md)
playbook. Return the structured result to the parent. The parent handles the next stage,
rendering and serving. Avoid recursive runs.

For a twin you already built in this session, use `--twin "$TWIN"` in place
of `--recording`. Use `--no-agent` for a local sweep with existing and built-in
controllers, or `--report-only` for a verified saved sweep. Choose a fresh `--output`
for a new build of an existing episode. Keep source recordings and accepted tasks intact.
Place episode-specific code in the new task folder and scratch work in
its `build/work/` subfolder. Leave the shared package and tests unchanged during a build.

MuJoCo simulates the unmodified commands. Leave delivery on Blender Cycles at 2×.
Publish through [the shared template](digital_twin/gallery/template.html) and give
the user the loopback URL printed by the command. The page shows the twin, camera
comparisons and verified pairs with an instruction for each recovery. Give solutions a
short `TITLE` and a concrete `INSTRUCTION`. Keep metrics and failed attempts in the
run records. Avoid hand-writing per-episode HTML or substituting a rendering for a
successful physics test.
