# Alignment scorecard (dynamic)
- run: runs/20261101T192420.93597_86c3a4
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
| apple_pencil | p1 0.0-5.8 s (start -> right close) | 44 | 0.4 (max 4.1, n=44) | 1 | 5 | 5 |
| apple_pencil | p2 5.8-12.0 s (right close -> left close) | 21 | 18.2 (max 28.4, n=21) | 7 | 3 | 10 |
| apple_pencil | p3 12.0-22.3 s (left close -> left open) | 5 | 14.0 (max 14.8, n=5) | 1 | 1 | 1 |
| apple_pencil | p4 22.3-24.3 s (left open -> right open) | 19 | 12.7 (max 17.9, n=19) | 13 | 0 | 12 |
| apple_pencil | p5 24.3-32.2 s (right open -> left close) | 0 | n/a | n/a | n/a | n/a |
| apple_pencil | p6 32.2-42.6 s (left close -> left open) | 3 | 259.8 (max 261.1, n=3) | 8 | 4 | 5 |
| apple_pencil | p7 42.6-46.3 s (left open -> right close+left close) | 5 | 233.9 (max 241.5, n=5) | 39 | 3 | 42 |
| apple_pencil | p8 46.3-57.8 s (right close+left close -> left open) | 86 | 206.5 (max 218.2, n=86) | 29 | 1 | 30 |
| apple_pencil | p9 57.8-58.3 s (left open -> right open) | 1 | 214.4 (max 214.4, n=1) | n/a | n/a | n/a |
| apple_pencil | p10 58.3-62.7 s (right open -> end) | 43 | 214.7 (max 216.5, n=43) | 0 | 1 | 1 |
| pencil_sleeve | p1 0.0-5.8 s (start -> right close) | 70 | 0.5 (max 0.7, n=52) | 0 | 0 | 0 |
| pencil_sleeve | p2 5.8-12.0 s (right close -> left close) | 22 | 5.3 (max 6.7, n=22) | 14 | 9 | 6 |
| pencil_sleeve | p3 12.0-22.3 s (left close -> left open) | 0 | n/a | n/a | n/a | n/a |
| pencil_sleeve | p4 22.3-24.3 s (left open -> right open) | 4 | 84.0 (max 85.4, n=4) | 3 | 6 | 3 |
| pencil_sleeve | p5 24.3-32.2 s (right open -> left close) | 94 | 47.9 (max 86.9, n=94) | 42 | 3 | 39 |
| pencil_sleeve | p6 32.2-42.6 s (left close -> left open) | 106 | 35.9 (max 53.3, n=106) | 24 | 8 | 18 |
| pencil_sleeve | p7 42.6-46.3 s (left open -> right close+left close) | 28 | 36.7 (max 64.4, n=28) | 66 | 5 | 61 |
| pencil_sleeve | p8 46.3-57.8 s (right close+left close -> left open) | 121 | 63.2 (max 81.5, n=121) | 29 | 49 | 53 |
| pencil_sleeve | p9 57.8-58.3 s (left open -> right open) | 6 | 18.3 (max 18.8, n=6) | 0 | 0 | 0 |
| pencil_sleeve | p10 58.3-62.7 s (right open -> end) | 53 | 17.9 (max 18.6, n=53) | 1 | 0 | 1 |
- apple_pencil: coverage 30%; end position error 214.9 mm, end yaw error -33.2 deg; real moved 198 mm, sim moved 17 mm; lag -2.00 s; onset real/sim 7.0/8.0 s; stop real/sim 55.8/55.8 s
- pencil_sleeve: coverage 67%; end position error 17.6 mm, end yaw error 3.4 deg; real moved 62 mm, sim moved 46 mm; lag -1.33 s; onset real/sim 6.2/6.5 s; stop real/sim 56.0/56.0 s

## Robot (recorded joints vs simulation)
- left grasp site: RMS 7.7 mm, max 33.3 mm at 57.6 s; per phase p1 8.6, p2 5.8, p3 4.0, p4 8.2, p5 5.4, p6 5.8, p7 9.1, p8 10.8, p9 15.5, p10 9.5
- right grasp site: RMS 9.3 mm, max 44.4 mm at 1.5 s; per phase p1 16.0, p2 4.1, p3 0.1, p4 12.8, p5 8.7, p6 0.1, p7 3.3, p8 10.1, p9 27.1, p10 17.8
- right close at 5.8 s: first simulated contact 7.78 s with pencil_sleeve (+1.98 s, 7.9 N)
- left close at 12.0 s: no finger/object contact within 3 s of the recorded close
- left close at 32.2 s: no finger/object contact within 3 s of the recorded close
- right close at 46.3 s: no finger/object contact within 3 s of the recorded close

## Flags
- apple_pencil: IoU 0.51
- apple_pencil: size ratio 1.07
- pencil_sleeve: size ratio 1.16
- apple_pencil p4 22.3-24.3 s (left open -> right open): displacement error 12 mm
- apple_pencil p7 42.6-46.3 s (left open -> right close+left close): displacement error 42 mm
- apple_pencil p8 46.3-57.8 s (right close+left close -> left open): displacement error 30 mm
- apple_pencil: end position error 215 mm
- apple_pencil: end yaw error -33 deg
- apple_pencil: motion lag -2.00 s
- pencil_sleeve p5 24.3-32.2 s (right open -> left close): displacement error 39 mm
- pencil_sleeve p6 32.2-42.6 s (left close -> left open): displacement error 18 mm
- pencil_sleeve p7 42.6-46.3 s (left open -> right close+left close): displacement error 61 mm
- pencil_sleeve p8 46.3-57.8 s (right close+left close -> left open): displacement error 53 mm
- pencil_sleeve: end position error 18 mm
- pencil_sleeve: motion lag -1.33 s
- right gripper close at 5.8 s: contact offset +1.98 s
- left gripper close at 12.0 s: no simulated contact
- left gripper close at 32.2 s: no simulated contact
- right gripper close at 46.3 s: no simulated contact
