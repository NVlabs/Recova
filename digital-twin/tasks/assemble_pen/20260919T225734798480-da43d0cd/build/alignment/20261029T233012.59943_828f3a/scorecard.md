# Alignment scorecard (dynamic)
- run: runs/20261029T233012.59943_828f3a
- views with real masks: bottom, main
- camera calibration residual: top_camera 0.495 px, bottom_camera 0.205 px

## Static (initial scene vs real first frame)
| object | view | position error mm | yaw error deg | IoU | size ratio | visible |
| --- | --- | --- | --- | --- | --- | --- |
| apple_pencil | main | 4.5 | 0.7 | 0.50 | 1.09 | 99% |
| pencil_sleeve | main | 6.1 | -1.1 | 0.76 | 1.15 | 99% |
- skipped: pencil_tray (no real mask); pencil_tray (simulated object 4% visible (occluded or inside another object))

## Dynamic (replay vs real video, per phase)
| object | phase | frames | position error mm | real move mm | sim move mm | displacement error mm |
| --- | --- | --- | --- | --- | --- | --- |
| apple_pencil | p1 0.0-5.4 s (start -> right close) | 42 | 4.6 (max 5.1, n=30) | 0 | 0 | 0 |
| apple_pencil | p2 5.4-12.0 s (right close -> left close) | 20 | 21.8 (max 38.4, n=20) | 10 | 1 | 12 |
| apple_pencil | p3 12.0-21.8 s (left close -> left open) | 0 | n/a | n/a | n/a | n/a |
| apple_pencil | p4 21.8-24.0 s (left open -> right open) | 15 | 18.4 (max 19.0, n=15) | 1 | 1 | 3 |
| apple_pencil | p5 24.0-31.9 s (right open -> left close) | 3 | 18.3 (max 18.9, n=3) | 7 | 0 | 7 |
| apple_pencil | p6 31.9-42.3 s (left close -> left open) | 0 | n/a | n/a | n/a | n/a |
| apple_pencil | p7 42.3-45.9 s (left open -> right close+left close) | 3 | 233.9 (max 233.9, n=3) | 4 | 3 | 6 |
| apple_pencil | p8 45.9-57.5 s (right close+left close -> left open+right open) | 37 | 196.2 (max 196.7, n=37) | 31 | 21 | 12 |
| apple_pencil | p9 57.5-62.7 s (left open+right open -> end) | 47 | 186.8 (max 187.1, n=47) | 1 | 0 | 1 |
| pencil_sleeve | p1 0.0-5.4 s (start -> right close) | 65 | 6.1 (max 6.7, n=65) | 1 | 0 | 1 |
| pencil_sleeve | p2 5.4-12.0 s (right close -> left close) | 11 | 6.4 (max 6.8, n=11) | 6 | 9 | 3 |
| pencil_sleeve | p3 12.0-21.8 s (left close -> left open) | 0 | n/a | n/a | n/a | n/a |
| pencil_sleeve | p4 21.8-24.0 s (left open -> right open) | 0 | n/a | n/a | n/a | n/a |
| pencil_sleeve | p5 24.0-31.9 s (right open -> left close) | 89 | 53.0 (max 86.9, n=89) | 44 | 8 | 36 |
| pencil_sleeve | p6 31.9-42.3 s (left close -> left open) | 98 | 43.5 (max 58.7, n=98) | 14 | 9 | 7 |
| pencil_sleeve | p7 42.3-45.9 s (left open -> right close+left close) | 28 | 40.5 (max 71.6, n=28) | 72 | 9 | 64 |
| pencil_sleeve | p8 45.9-57.5 s (right close+left close -> left open+right open) | 120 | 70.7 (max 90.2, n=120) | 19 | 6 | 23 |
| pencil_sleeve | p9 57.5-62.7 s (left open+right open -> end) | 49 | 75.0 (max 75.3, n=49) | 1 | 6 | 5 |
- apple_pencil: coverage 22%; end position error 186.7 mm, end yaw error -39.9 deg; real moved 198 mm, sim moved 25 mm; lag -1.33 s; onset real/sim 6.7/6.7 s; stop real/sim 48.9/48.9 s
- pencil_sleeve: coverage 61%; end position error 74.5 mm, end yaw error -6.7 deg; real moved 62 mm, sim moved 8 mm; lag -0.42 s; onset real/sim 6.2/6.1 s; stop real/sim 55.5/40.8 s

## Robot (recorded joints vs simulation)
- left grasp site: RMS 12.2 mm, max 34.8 mm at 43.7 s; per phase p1 15.8, p2 11.4, p3 11.9, p4 11.1, p5 8.6, p6 12.5, p7 17.8, p8 12.2, p9 9.1
- right grasp site: RMS 13.1 mm, max 35.9 mm at 57.9 s; per phase p1 17.1, p2 9.6, p3 4.7, p4 11.5, p5 9.8, p6 13.4, p7 14.7, p8 14.6, p9 19.9
- right close at 5.4 s: first simulated contact 7.66 s with pencil_sleeve (+2.30 s, 6.4 N)
- left close at 12.0 s: first simulated contact 13.23 s with pencil_pull_tab (+1.27 s)
- left close at 31.9 s: no finger/object contact within 3 s of the recorded close
- right close at 45.9 s: no finger/object contact within 3 s of the recorded close

## Flags
- apple_pencil: IoU 0.50
- apple_pencil: size ratio 1.09
- pencil_sleeve: position error 6.1 mm
- pencil_sleeve: IoU 0.76
- pencil_sleeve: size ratio 1.15
- apple_pencil p2 5.4-12.0 s (right close -> left close): displacement error 12 mm
- apple_pencil p8 45.9-57.5 s (right close+left close -> left open+right open): displacement error 12 mm
- apple_pencil: end position error 187 mm
- apple_pencil: end yaw error -40 deg
- apple_pencil: motion lag -1.33 s
- pencil_sleeve p5 24.0-31.9 s (right open -> left close): displacement error 36 mm
- pencil_sleeve p7 42.3-45.9 s (left open -> right close+left close): displacement error 64 mm
- pencil_sleeve p8 45.9-57.5 s (right close+left close -> left open+right open): displacement error 23 mm
- pencil_sleeve: end position error 75 mm
- pencil_sleeve: motion lag -0.42 s
- right gripper close at 5.4 s: contact offset +2.30 s
- left gripper close at 12.0 s: contact offset +1.27 s
- left gripper close at 31.9 s: no simulated contact
- right gripper close at 45.9 s: no simulated contact
