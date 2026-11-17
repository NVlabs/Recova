# Reinsert-pen scene

`config.json` replays `reinsert_pen/20260920T050746052644-6d5f32ed` once
(1,164 samples, 38.8 s): the operator regrasps the pencil, reseats it in the
tray and closes the box. The template is `../assemble_pen/`; cameras,
table, YAM and D405 CAD, materials, pencil/tray/sleeve geometry, controllers
and robot base registration are unchanged. See its
[object models](../assemble_pen/OBJECT_MODELS.md). `layout.json` holds this
recording's initial poses (tray opened 185 mm, pencil tilted 0.085 rad onto
the sleeve).

`layout.json`'s `packaging_revision` adds estimated paper mechanics, applied
on top of the template:

- upright paper fold 30 mm high (same width, thickness and mass per area),
  split into three 10 mm sections joined by passive ball bends (stiffness
  0.008 Nm/rad, damping 0.00013 Nms/rad, limit 1.5 rad);
- all paper surfaces use a 2 ms normal-contact time constant with solver
  mixing weight 1000, so the paper bends at its joints instead of letting the
  fingertip penetrate it;
- a sleeve-bottom/worktop contact pair with sliding friction 0.22.

A single tall rigid paper panel caught the withdrawing finger and reopened the
tray after closure; local bending removes that failure. These are fitted
effective values, not measured materials.

Rebuild without running physics:

```bash
python -m digital_twin.builders.pencil_replay \
    --episode data/recordings/reinsert_pen/20260920T050746052644-6d5f32ed \
    --template tasks/pencil_box/assemble_pen --output tasks/pencil_box/reinsert_pen \
    --layout tasks/pencil_box/reinsert_pen/layout.json
```
