# Alignment scorecard (static)
- config: tasks/assemble_pen/20260919T225734798480-da43d0cd-aligned/config.json
- views with real masks: main
- camera calibration residual: top_camera 0.495 px

## Static (initial scene vs real first frame)
| object | view | position error mm | yaw error deg | IoU | size ratio | visible |
| --- | --- | --- | --- | --- | --- | --- |
| apple_pencil | main | 5.0 | 0.7 | 0.50 | 1.08 | 99% |
| pencil_sleeve | main | 6.0 | -1.1 | 0.77 | 1.14 | 99% |
- skipped: pencil_tray (no real mask)

## Flags
- apple_pencil: IoU 0.50
- apple_pencil: size ratio 1.08
- pencil_sleeve: position error 6.0 mm
- pencil_sleeve: IoU 0.77
- pencil_sleeve: size ratio 1.14
