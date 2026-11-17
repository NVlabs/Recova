# Alignment scorecard (dynamic)
- run: runs/20261101T181817.16811_fcca8a
- views with real masks: bottom, main
- camera calibration residual: bottom_camera 0.205 px, top_camera 0.495 px

## Static (initial scene vs real first frame)
| object | view | position error mm | yaw error deg | IoU | size ratio | visible |
| --- | --- | --- | --- | --- | --- | --- |
| apple_pencil | main | 4.5 | 0.7 | 0.50 | 1.09 | 99% |
| pencil_sleeve | main | 6.1 | -1.1 | 0.76 | 1.15 | 99% |
- skipped: pencil_tray (no real mask); pencil_tray (simulated object 5% visible (occluded or inside another object))

## Dynamic (replay vs real video, per phase)
| object | phase | frames | position error mm | real move mm | sim move mm | displacement error mm |
| --- | --- | --- | --- | --- | --- | --- |
| apple_pencil | p1 0.0-5.8 s (start -> right close) | 55 | 4.6 (max 23.6, n=55) | 37 | 22 | 15 |
| apple_pencil | p2 5.8-12.0 s (right close -> left close) | 71 | 18.1 (max 28.8, n=71) | 0 | 1 | 1 |
| apple_pencil | p3 12.0-22.3 s (left close -> left open) | 34 | 8.2 (max 18.4, n=34) | 26 | 15 | 13 |
| apple_pencil | p4 22.3-24.3 s (left open -> right open) | 24 | 14.9 (max 16.2, n=24) | 3 | 7 | 10 |
| apple_pencil | p5 24.3-32.2 s (right open -> left close) | 7 | 35.3 (max 61.9, n=7) | 48 | 4 | 44 |
| apple_pencil | p6 32.2-42.6 s (left close -> left open) | 19 | 248.2 (max 264.9, n=19) | 7 | 5 | 3 |
| apple_pencil | p7 42.6-46.3 s (left open -> right close+left close) | 15 | 201.5 (max 243.5, n=15) | 36 | 10 | 28 |
| apple_pencil | p8 46.3-57.8 s (right close+left close -> left open) | 121 | 208.6 (max 220.2, n=121) | 29 | 4 | 33 |
| apple_pencil | p9 57.8-58.3 s (left open -> right open) | 2 | 215.4 (max 217.4, n=2) | 0 | 5 | 5 |
| apple_pencil | p10 58.3-62.7 s (right open -> end) | 44 | 217.7 (max 218.0, n=44) | 0 | 0 | 1 |
| pencil_sleeve | p1 0.0-5.8 s (start -> right close) | 70 | 6.2 (max 6.7, n=70) | 1 | 0 | 1 |
| pencil_sleeve | p2 5.8-12.0 s (right close -> left close) | 75 | 8.1 (max 9.7, n=75) | 16 | 13 | 3 |
| pencil_sleeve | p3 12.0-22.3 s (left close -> left open) | 123 | 7.5 (max 83.5, n=123) | 72 | 1 | 73 |
| pencil_sleeve | p4 22.3-24.3 s (left open -> right open) | 24 | 83.3 (max 84.6, n=24) | 5 | 10 | 5 |
| pencil_sleeve | p5 24.3-32.2 s (right open -> left close) | 95 | 50.0 (max 85.8, n=95) | 42 | 5 | 37 |
| pencil_sleeve | p6 32.2-42.6 s (left close -> left open) | 124 | 36.9 (max 55.6, n=124) | 57 | 11 | 48 |
| pencil_sleeve | p7 42.6-46.3 s (left open -> right close+left close) | 45 | 27.3 (max 68.8, n=45) | 75 | 12 | 63 |
| pencil_sleeve | p8 46.3-57.8 s (right close+left close -> left open) | 136 | 68.0 (max 86.7, n=136) | 29 | 14 | 37 |
| pencil_sleeve | p9 57.8-58.3 s (left open -> right open) | 6 | 69.4 (max 71.2, n=6) | 0 | 5 | 6 |
| pencil_sleeve | p10 58.3-62.7 s (right open -> end) | 53 | 73.3 (max 73.6, n=53) | 1 | 5 | 5 |
- apple_pencil: coverage 52%; end position error 217.6 mm, end yaw error -38.8 deg; real moved 198 mm, sim moved 18 mm; lag 0.00 s; onset real/sim 3.8/3.7 s; stop real/sim 55.8/25.5 s
- pencil_sleeve: coverage 100%; end position error 72.9 mm, end yaw error -7.6 deg; real moved 62 mm, sim moved 8 mm; lag -1.42 s; onset real/sim 6.2/6.4 s; stop real/sim 57.3/57.8 s

## Robot (recorded joints vs simulation)
- left grasp site: RMS 6.7 mm, max 30.8 mm at 57.5 s; per phase p1 8.6, p2 5.8, p3 3.9, p4 8.1, p5 5.4, p6 5.8, p7 9.1, p8 6.6, p9 15.5, p10 9.5
- right grasp site: RMS 9.3 mm, max 44.4 mm at 1.5 s; per phase p1 16.0, p2 4.1, p3 0.1, p4 12.8, p5 8.7, p6 0.1, p7 3.3, p8 9.8, p9 27.1, p10 17.8
- right close at 5.8 s: first simulated contact 7.79 s with pencil_sleeve (+1.99 s, 8.9 N)
- left close at 12.0 s: first simulated contact 13.38 s with pencil_tray (+1.35 s, 0.3 N)
- left close at 32.2 s: no finger/object contact within 3 s of the recorded close
- right close at 46.3 s: no finger/object contact within 3 s of the recorded close

## Flags
- apple_pencil: IoU 0.50
- apple_pencil: size ratio 1.09
- pencil_sleeve: position error 6.1 mm
- pencil_sleeve: IoU 0.76
- pencil_sleeve: size ratio 1.15
- apple_pencil p1 0.0-5.8 s (start -> right close): displacement error 15 mm
- apple_pencil p3 12.0-22.3 s (left close -> left open): displacement error 13 mm
- apple_pencil p5 24.3-32.2 s (right open -> left close): displacement error 44 mm
- apple_pencil p7 42.6-46.3 s (left open -> right close+left close): displacement error 28 mm
- apple_pencil p8 46.3-57.8 s (right close+left close -> left open): displacement error 33 mm
- apple_pencil: end position error 218 mm
- apple_pencil: end yaw error -39 deg
- pencil_sleeve p3 12.0-22.3 s (left close -> left open): displacement error 73 mm
- pencil_sleeve p5 24.3-32.2 s (right open -> left close): displacement error 37 mm
- pencil_sleeve p6 32.2-42.6 s (left close -> left open): displacement error 48 mm
- pencil_sleeve p7 42.6-46.3 s (left open -> right close+left close): displacement error 63 mm
- pencil_sleeve p8 46.3-57.8 s (right close+left close -> left open): displacement error 37 mm
- pencil_sleeve: end position error 73 mm
- pencil_sleeve: motion lag -1.42 s
- left arm: end-effector RMS error 6.7 mm (max 30.8)
- right arm: end-effector RMS error 9.3 mm (max 44.4)
- right gripper close at 5.8 s: contact offset +1.99 s
- left gripper close at 12.0 s: contact offset +1.35 s
- left gripper close at 32.2 s: no simulated contact
- right gripper close at 46.3 s: no simulated contact
