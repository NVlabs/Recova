# Alignment scorecard (static)
- config: tasks/assemble_pen/20260919T225734798480-da43d0cd-aligned/config.json
- views with real masks: main
- camera calibration residual: top_camera 0.495 px

## Static (initial scene vs real first frame)
| object | view | position error mm | yaw error deg | IoU | size ratio | visible |
| --- | --- | --- | --- | --- | --- | --- |
| apple_pencil | main | 0.5 | 2.0 | 0.51 | 1.07 | 99% |
| pencil_sleeve | main | 0.1 | -2.2 | 0.82 | 1.16 | 99% |
- skipped: pencil_tray (no real mask)

## Flags
- apple_pencil: IoU 0.51
- apple_pencil: size ratio 1.07
- pencil_sleeve: size ratio 1.16
