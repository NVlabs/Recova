# Alignment scorecard (dynamic)
- run: runs/20261101T200346.17539_e25951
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
| apple_pencil | p1 0.0-5.4 s (start -> right close) | 42 | 0.4 (max 3.1, n=42) | 1 | 3 | 4 |
| apple_pencil | p2 5.4-12.0 s (right close -> left close) | 24 | 20.0 (max 33.8, n=24) | 10 | 2 | 12 |
| apple_pencil | p3 12.0-21.8 s (left close -> left open) | 0 | n/a | n/a | n/a | n/a |
| apple_pencil | p4 21.8-24.0 s (left open -> right open) | 18 | 21.2 (max 22.9, n=18) | 6 | 10 | 5 |
| apple_pencil | p5 24.0-31.9 s (right open -> left close) | 10 | 22.1 (max 52.9, n=10) | 32 | 5 | 28 |
| apple_pencil | p6 31.9-42.3 s (left close -> left open) | 5 | 235.8 (max 251.1, n=5) | 21 | 5 | 25 |
| apple_pencil | p7 42.3-45.9 s (left open -> right close+left close) | 4 | 222.8 (max 224.5, n=4) | 1 | 3 | 4 |
| apple_pencil | p8 45.9-57.5 s (right close+left close -> left open+right open) | 45 | 186.4 (max 192.3, n=45) | 31 | 5 | 27 |
| apple_pencil | p9 57.5-62.7 s (left open+right open -> end) | 48 | 196.2 (max 198.0, n=48) | 1 | 1 | 1 |
| pencil_sleeve | p1 0.0-5.4 s (start -> right close) | 65 | 0.5 (max 0.7, n=55) | 0 | 0 | 0 |
| pencil_sleeve | p2 5.4-12.0 s (right close -> left close) | 25 | 5.9 (max 7.3, n=25) | 13 | 9 | 4 |
| pencil_sleeve | p3 12.0-21.8 s (left close -> left open) | 0 | n/a | n/a | n/a | n/a |
| pencil_sleeve | p4 21.8-24.0 s (left open -> right open) | 1 | 92.3 (max 92.3, n=1) | n/a | n/a | n/a |
| pencil_sleeve | p5 24.0-31.9 s (right open -> left close) | 91 | 53.0 (max 91.9, n=91) | 43 | 4 | 39 |
| pencil_sleeve | p6 31.9-42.3 s (left close -> left open) | 111 | 41.2 (max 58.0, n=111) | 24 | 8 | 18 |
| pencil_sleeve | p7 42.3-45.9 s (left open -> right close+left close) | 29 | 35.4 (max 69.4, n=29) | 72 | 9 | 63 |
| pencil_sleeve | p8 45.9-57.5 s (right close+left close -> left open+right open) | 118 | 68.4 (max 83.4, n=118) | 29 | 44 | 62 |
| pencil_sleeve | p9 57.5-62.7 s (left open+right open -> end) | 62 | 43.4 (max 44.1, n=62) | 1 | 2 | 2 |
- apple_pencil: coverage 26%; end position error 196.3 mm, end yaw error -38.4 deg; real moved 198 mm, sim moved 3 mm; lag -0.42 s; onset real/sim 6.9/8.8 s; stop real/sim 49.7/57.5 s
- pencil_sleeve: coverage 67%; end position error 43.1 mm, end yaw error -11.3 deg; real moved 62 mm, sim moved 44 mm; lag 0.75 s; onset real/sim 6.2/6.8 s; stop real/sim 55.5/55.7 s

## Robot (recorded joints vs simulation)
- left grasp site: RMS 9.5 mm, max 31.1 mm at 43.7 s; per phase p1 11.6, p2 10.2, p3 6.8, p4 10.6, p5 8.6, p6 7.6, p7 17.9, p8 8.0, p9 9.0
- right grasp site: RMS 10.7 mm, max 22.6 mm at 23.8 s; per phase p1 11.8, p2 8.2, p3 4.3, p4 8.8, p5 9.1, p6 14.2, p7 16.1, p8 10.6, p9 10.8
- right close at 5.4 s: no finger/object contact within 3 s of the recorded close
- left close at 12.0 s: first simulated contact 14.24 s with pencil_tray (+2.27 s, 0.9 N)
- left close at 31.9 s: no finger/object contact within 3 s of the recorded close
- right close at 45.9 s: no finger/object contact within 3 s of the recorded close

## Flags
- apple_pencil: IoU 0.51
- apple_pencil: size ratio 1.07
- pencil_sleeve: size ratio 1.16
- apple_pencil p2 5.4-12.0 s (right close -> left close): displacement error 12 mm
- apple_pencil p5 24.0-31.9 s (right open -> left close): displacement error 28 mm
- apple_pencil p6 31.9-42.3 s (left close -> left open): displacement error 25 mm
- apple_pencil p8 45.9-57.5 s (right close+left close -> left open+right open): displacement error 27 mm
- apple_pencil: end position error 196 mm
- apple_pencil: end yaw error -38 deg
- apple_pencil: motion lag -0.42 s
- pencil_sleeve p5 24.0-31.9 s (right open -> left close): displacement error 39 mm
- pencil_sleeve p6 31.9-42.3 s (left close -> left open): displacement error 18 mm
- pencil_sleeve p7 42.3-45.9 s (left open -> right close+left close): displacement error 63 mm
- pencil_sleeve p8 45.9-57.5 s (right close+left close -> left open+right open): displacement error 62 mm
- pencil_sleeve: end position error 43 mm
- pencil_sleeve: end yaw error -11 deg
- pencil_sleeve: motion lag +0.75 s
- right gripper close at 5.4 s: no simulated contact
- left gripper close at 12.0 s: contact offset +2.27 s
- left gripper close at 31.9 s: no simulated contact
- right gripper close at 45.9 s: no simulated contact
