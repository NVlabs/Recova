# Pencil-box packaging models

`config.json` replays `assemble_pen/20260919T230634188063-068ea0e8` once: the
operator pulls the tray out of its sleeve, places a Pencil Pro in the recess
and closes the box. `station.xml` is the editable scene; a replay's
`round_001/model.xml` additionally contains the installed Linear 4310 gripper
profile. Keep each model's `assets/` folder beside its XML.

The pencil, sleeve and tray are independent free bodies. The paper strip has
passive ball joints at its attachment and foot and a hinge at the outer fold.
There are no object animations, grasp attachments or prescribed drawer
motions; the two equality constraints only couple each gripper's fingers.

| Component | Model | Basis |
| --- | --- | --- |
| Pencil Pro | 166 mm long, 8.9 mm diameter, 19.15 g; flat barrel face, tapered nib | [Apple specifications](https://support.apple.com/en-us/120123); profile reconstructed from RGB |
| Sleeve | 210 x 50 x 20 mm, 1.2 mm walls, 32 g | RGB estimate; separate walls leave an open cavity |
| Tray | 207 x 47 x 14 mm, 16 g; flared recess with sloped rounded entrances | RGB estimate; separate convex pieces preserve the recess |
| Paper tab | 26 x 14 mm upright fold, two 7 mm foot sections; total 0.45 g | RGB estimate; attached 5 mm off centre across the tray |

Paper stiffness: 0.04 / 0.02 Nm/rad at the attachment / foot (damping 0.0001
Nms/rad) and 0.03 Nm/rad at the fold (damping 0.00015 Nms/rad); sliding
friction 0.3. Paper and finger geoms both have contact priority 1, so their
contacts use the larger, inherited finger coefficient 0.8. These are
estimates, not measured paper properties.

Two review revisions shaped the model: a rigid tab foot hooked a fingertip
during pickup, so the attachment and foot became passive joints; and the
pencil tail rested on a false ledge where solid end blocks overlapped the
rounded recess entrance, so each end shoulder now slopes from x = 88 mm at
z = 1.6 mm to x = 94.4 mm at z = 12 mm, and the tab attachment moved 3 mm.

Cameras, table, D405 mesh, YAM geometry, arm/gripper finish and controller
settings come from the accepted ring workstation. The left base keeps its
XY registration and the original 0.750 m mounting height (`layout.json`).

Rebuild without running physics:

```bash
python -m digital_twin.builders.pencil_box \
    --episode data/recordings/assemble_pen/20260919T230634188063-068ea0e8 \
    --template tasks/rings/take --output tasks/pencil_box/assemble_pen \
    --layout tasks/pencil_box/assemble_pen/layout.json
```
