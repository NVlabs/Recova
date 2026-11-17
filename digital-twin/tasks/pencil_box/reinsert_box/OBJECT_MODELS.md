# Reinsert-box scene

`config.json` replays `reinsert_box/20260920T055511029667-b1f16059` once
(1,406 samples, 46.8 s). The pencil starts seated in a detached tray; both
hands push the tray back into its sleeve. The template is `../reinsert_pen/`,
including its three-section passive paper model and paper contact settings.

`layout.json`'s `box_fit` is an estimate fitted to the recorded grasp:

- outer tray/sleeve widths 53/56 mm (+6 mm); lengths, heights and the pencil
  recess are unchanged, and the rectangular inertias follow the new width;
- the sleeve's four wall panels taper over 6 mm at the open end through their
  1.2 mm thickness, so the tray can climb the lip from table height; the
  sleeve stays hollow;
- effective finger friction 0.3 / 0.001 / 0.00003 (sliding / torsion /
  rolling) for this packaging contact; servo gains and force limits are
  unchanged.

Rebuild without running physics:

```bash
python -m digital_twin.builders.box_replay \
    --episode data/recordings/reinsert_box/20260920T055511029667-b1f16059 \
    --template tasks/pencil_box/reinsert_pen --output tasks/pencil_box/reinsert_box \
    --layout tasks/pencil_box/reinsert_box/layout.json
```
