# Alignment scorecard (dynamic)
- run: runs/20261101T193924.62575_55db85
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
| apple_pencil | p1 0.0-5.4 s (start -> right close) | 43 | 0.4 (max 30.6, n=43) | 37 | 7 | 30 |
| apple_pencil | p2 5.4-12.0 s (right close -> left close) | 26 | 19.0 (max 35.9, n=26) | 6 | 1 | 8 |
| apple_pencil | p3 12.0-21.8 s (left close -> left open) | 0 | n/a | n/a | n/a | n/a |
| apple_pencil | p4 21.8-24.0 s (left open -> right open) | 16 | 17.6 (max 18.3, n=16) | 1 | 4 | 3 |
| apple_pencil | p5 24.0-31.9 s (right open -> left close) | 7 | 17.9 (max 55.7, n=7) | 29 | 2 | 27 |
| apple_pencil | p6 31.9-42.3 s (left close -> left open) | 1 | 244.4 (max 244.4, n=1) | n/a | n/a | n/a |
| apple_pencil | p7 42.3-45.9 s (left open -> right close+left close) | 4 | 227.8 (max 229.8, n=4) | 4 | 7 | 10 |
| apple_pencil | p8 45.9-57.5 s (right close+left close -> left open+right open) | 39 | 192.2 (max 192.8, n=39) | 31 | 29 | 4 |
| apple_pencil | p9 57.5-62.7 s (left open+right open -> end) | 49 | 184.6 (max 186.3, n=49) | 1 | 0 | 1 |
| pencil_sleeve | p1 0.0-5.4 s (start -> right close) | 65 | 0.5 (max 0.7, n=55) | 0 | 0 | 0 |
| pencil_sleeve | p2 5.4-12.0 s (right close -> left close) | 11 | 0.9 (max 2.0, n=11) | 6 | 8 | 2 |
| pencil_sleeve | p3 12.0-21.8 s (left close -> left open) | 0 | n/a | n/a | n/a | n/a |
| pencil_sleeve | p4 21.8-24.0 s (left open -> right open) | 1 | 89.9 (max 89.9, n=1) | n/a | n/a | n/a |
| pencil_sleeve | p5 24.0-31.9 s (right open -> left close) | 90 | 51.6 (max 89.2, n=90) | 43 | 5 | 38 |
| pencil_sleeve | p6 31.9-42.3 s (left close -> left open) | 108 | 39.5 (max 56.8, n=108) | 14 | 8 | 7 |
| pencil_sleeve | p7 42.3-45.9 s (left open -> right close+left close) | 29 | 36.3 (max 69.5, n=29) | 72 | 10 | 62 |
| pencil_sleeve | p8 45.9-57.5 s (right close+left close -> left open+right open) | 119 | 68.4 (max 82.8, n=119) | 16 | 13 | 26 |
| pencil_sleeve | p9 57.5-62.7 s (left open+right open -> end) | 49 | 67.6 (max 68.3, n=49) | 1 | 7 | 7 |
- apple_pencil: coverage 25%; end position error 184.8 mm, end yaw error -38.1 deg; real moved 198 mm, sim moved 31 mm; lag 0.00 s; onset real/sim 4.7/3.4 s; stop real/sim 57.3/58.4 s
- pencil_sleeve: coverage 63%; end position error 67.5 mm, end yaw error -8.6 deg; real moved 62 mm, sim moved 8 mm; lag -0.17 s; onset real/sim 6.2/6.1 s; stop real/sim 55.5/36.2 s

## Robot (recorded joints vs simulation)
- left grasp site: RMS 12.2 mm, max 34.8 mm at 43.7 s; per phase p1 15.8, p2 11.4, p3 11.8, p4 11.1, p5 8.6, p6 12.5, p7 17.8, p8 12.2, p9 9.1
- right grasp site: RMS 13.1 mm, max 35.9 mm at 57.9 s; per phase p1 17.1, p2 9.6, p3 4.7, p4 11.4, p5 9.8, p6 13.4, p7 14.7, p8 14.6, p9 19.9
- right close at 5.4 s: first simulated contact 7.66 s with pencil_sleeve (+2.29 s, 5.5 N)
- left close at 12.0 s: first simulated contact 13.09 s with pencil_tray (+1.12 s, 2.0 N)
- left close at 31.9 s: no finger/object contact within 3 s of the recorded close
- right close at 45.9 s: no finger/object contact within 3 s of the recorded close

## Flags
- apple_pencil: IoU 0.51
- apple_pencil: size ratio 1.07
- pencil_sleeve: size ratio 1.16
- apple_pencil p1 0.0-5.4 s (start -> right close): displacement error 30 mm
- apple_pencil p5 24.0-31.9 s (right open -> left close): displacement error 27 mm
- apple_pencil: end position error 185 mm
- apple_pencil: end yaw error -38 deg
- pencil_sleeve p5 24.0-31.9 s (right open -> left close): displacement error 38 mm
- pencil_sleeve p7 42.3-45.9 s (left open -> right close+left close): displacement error 62 mm
- pencil_sleeve p8 45.9-57.5 s (right close+left close -> left open+right open): displacement error 26 mm
- pencil_sleeve: end position error 67 mm
- right gripper close at 5.4 s: contact offset +2.29 s
- left gripper close at 12.0 s: contact offset +1.12 s
- left gripper close at 31.9 s: no simulated contact
- right gripper close at 45.9 s: no simulated contact
