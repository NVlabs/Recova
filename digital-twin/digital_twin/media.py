# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Browser-playable copies of reference videos.

The monitor plays an H.264/yuv420p derivative; the original recording stays
byte-for-byte unchanged and is the only source used for evidence frames.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import imageio.v2 as imageio
import imageio_ffmpeg

from .storage import sha256, write_json

FFMPEG_TIMEOUT_S = 300


def browser_video(source, destination):
    """Transcode `source` for the browser once; reuse an existing `destination`."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.stem + ".partial.mp4")
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-nostdin", "-y", "-i", str(source),
        "-map", "0:v:0", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-movflags", "+faststart",
        "-threads", "2", str(temporary),
    ]  # fmt: skip
    result = subprocess.run(command, capture_output=True, timeout=FFMPEG_TIMEOUT_S)
    if result.returncode:
        stderr = result.stderr.decode(errors="replace")[-1500:]
        raise RuntimeError("Reference playback conversion failed: " + stderr)

    # The derivative must keep every frame and the nominal frame rate.
    readers = [imageio.get_reader(str(p)) for p in (source, temporary)]
    try:
        counts = [r.count_frames() for r in readers]
        fps = [float(r.get_meta_data()["fps"]) for r in readers]
        if counts[0] != counts[1] or abs(fps[0] - fps[1]) > 0.01:
            raise ValueError("Browser conversion changed frame count or nominal frame rate")
    finally:
        for reader in readers:
            reader.close()
    temporary.replace(destination)
    write_json(
        destination.with_suffix(".json"),
        {
            "purpose": "Browser playback derivative only; original video is used for evidence extraction.",
            "source_sha256": sha256(source),
            "playback_sha256": sha256(destination),
            "codec": "H.264",
            "pixel_format": "yuv420p",
            "crf": 18,
            "frame_count": counts[0],
            "fps": fps[0],
            "limits": "Lossy colour/chroma conversion for browser compatibility; not a replacement for the source evidence.",
        },
    )
    return destination
