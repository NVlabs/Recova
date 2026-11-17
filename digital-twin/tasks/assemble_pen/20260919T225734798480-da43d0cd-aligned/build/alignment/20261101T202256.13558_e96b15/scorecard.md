# Alignment scorecard (dynamic)
- run: runs/20261101T202256.13558_e96b15
- views with real masks: bottom, main
- camera calibration residual: top_camera 0.495 px, bottom_camera 0.205 px

## Static (initial scene vs real first frame)
| object | view | position error mm | yaw error deg | IoU | size ratio | visible |
| --- | --- | --- | --- | --- | --- | --- |
| apple_pencil | main | 1.1 | 2.0 | 0.51 | 1.07 | 99% |
| pencil_sleeve | main | 0.3 | -2.3 | 0.82 | 1.16 | 99% |
- skipped: pencil_tray (no real mask)

## Dynamic (replay vs real video, per phase)
| object | phase | frames | position error mm | real move mm | sim move mm | displacement error mm |
| --- | --- | --- | --- | --- | --- | --- |
| apple_pencil | p1 0.0-5.4 s (start -> right close) | 43 | 0.4 (max 4.4, n=43) | 1 | 5 | 5 |
| apple_pencil | p2 5.4-12.0 s (right close -> left close) | 23 | 19.5 (max 28.1, n=23) | 4 | 2 | 7 |
| apple_pencil | p3 12.0-21.8 s (left close -> left open) | 0 | n/a | n/a | n/a | n/a |
| apple_pencil | p4 21.8-24.0 s (left open -> right open) | 15 | 12.7 (max 13.4, n=15) | 1 | 9 | 11 |
| apple_pencil | p5 24.0-31.9 s (right open -> left close) | 3 | 14.2 (max 15.9, n=3) | 7 | 8 | 1 |
| apple_pencil | p6 31.9-42.3 s (left close -> left open) | 5 | 261.7 (max 267.7, n=5) | 10 | 2 | 12 |
| apple_pencil | p7 42.3-45.9 s (left open -> right close+left close) | 7 | 232.9 (max 251.0, n=7) | 39 | 7 | 46 |
| apple_pencil | p8 45.9-57.5 s (right close+left close -> left open+right open) | 115 | 214.0 (max 226.4, n=115) | 11 | 4 | 11 |
| apple_pencil | p9 57.5-62.7 s (left open+right open -> end) | 46 | 221.6 (max 223.4, n=46) | 1 | 3 | 3 |
| pencil_sleeve | p1 0.0-5.4 s (start -> right close) | 65 | 0.5 (max 0.7, n=55) | 0 | 0 | 0 |
| pencil_sleeve | p2 5.4-12.0 s (right close -> left close) | 25 | 5.5 (max 7.1, n=25) | 13 | 9 | 4 |
| pencil_sleeve | p3 12.0-21.8 s (left close -> left open) | 0 | n/a | n/a | n/a | n/a |
| pencil_sleeve | p4 21.8-24.0 s (left open -> right open) | 2 | 90.2 (max 91.1, n=2) | 5 | 3 | 2 |
| pencil_sleeve | p5 24.0-31.9 s (right open -> left close) | 92 | 49.5 (max 88.5, n=92) | 43 | 3 | 39 |
| pencil_sleeve | p6 31.9-42.3 s (left close -> left open) | 110 | 38.7 (max 54.4, n=110) | 20 | 8 | 14 |
| pencil_sleeve | p7 42.3-45.9 s (left open -> right close+left close) | 21 | 43.1 (max 71.2, n=21) | 65 | 8 | 57 |
| pencil_sleeve | p8 45.9-57.5 s (right close+left close -> left open+right open) | 120 | 70.3 (max 89.6, n=120) | 19 | 5 | 23 |
| pencil_sleeve | p9 57.5-62.7 s (left open+right open -> end) | 50 | 74.7 (max 75.4, n=50) | 1 | 8 | 8 |
- apple_pencil: coverage 34%; end position error 221.8 mm, end yaw error -33.2 deg; real moved 198 mm, sim moved 26 mm; lag 0.00 s; onset real/sim 7.0/8.8 s; stop real/sim 55.5/24.2 s
- pencil_sleeve: coverage 65%; end position error 74.5 mm, end yaw error -9.4 deg; real moved 62 mm, sim moved 14 mm; lag -1.17 s; onset real/sim 6.2/6.8 s; stop real/sim 55.5/35.6 s

## Robot (recorded joints vs simulation)
- left grasp site: RMS 8.0 mm, max 22.7 mm at 44.5 s; per phase p1 10.5, p2 9.4, p3 6.8, p4 8.5, p5 7.4, p6 5.9, p7 11.8, p8 7.9, p9 7.0
- right grasp site: RMS 9.9 mm, max 22.7 mm at 62.8 s; per phase p1 10.7, p2 5.5, p3 4.8, p4 8.7, p5 7.2, p6 12.6, p7 14.5, p8 10.8, p9 11.8
- right close at 5.4 s: no finger/object contact within 3 s of the recorded close
- left close at 12.0 s: first simulated contact 14.06 s with pencil_tray (+2.09 s, 2.4 N)
- left close at 31.9 s: no finger/object contact within 3 s of the recorded close
- right close at 45.9 s: no finger/object contact within 3 s of the recorded close

## Flags
- apple_pencil: IoU 0.51
- apple_pencil: size ratio 1.07
- pencil_sleeve: size ratio 1.16
- apple_pencil p4 21.8-24.0 s (left open -> right open): displacement error 11 mm
- apple_pencil p6 31.9-42.3 s (left close -> left open): displacement error 12 mm
- apple_pencil p7 42.3-45.9 s (left open -> right close+left close): displacement error 46 mm
- apple_pencil p8 45.9-57.5 s (right close+left close -> left open+right open): displacement error 11 mm
- apple_pencil: end position error 222 mm
- apple_pencil: end yaw error -33 deg
- pencil_sleeve p5 24.0-31.9 s (right open -> left close): displacement error 39 mm
- pencil_sleeve p6 31.9-42.3 s (left close -> left open): displacement error 14 mm
- pencil_sleeve p7 42.3-45.9 s (left open -> right close+left close): displacement error 57 mm
- pencil_sleeve p8 45.9-57.5 s (right close+left close -> left open+right open): displacement error 23 mm
- pencil_sleeve: end position error 75 mm
- pencil_sleeve: motion lag -1.17 s
- right gripper close at 5.4 s: no simulated contact
- left gripper close at 12.0 s: contact offset +2.09 s
- left gripper close at 31.9 s: no simulated contact
- right gripper close at 45.9 s: no simulated contact
