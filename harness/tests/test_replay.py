# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay viewer and session browser: timeline mapping, HTTP API, player logic."""

import json
import re
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from failrecover.replay import browse, viewer

from .conftest import INSTRUCTION, TASK

PLAYER_JS = Path(__file__).parent / "player_js"


def serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def get(url):
    return urllib.request.urlopen(url, timeout=10).read()


def expect_404(url):
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(url, timeout=10)
    assert err.value.code == 404


@pytest.fixture(scope="module")
def reader(recorded_session):
    bag = viewer.BagReader(recorded_session["bag_dir"])
    yield bag
    bag.close()


def test_events_map_onto_the_gated_timeline(recorded_session, reader):
    assert reader.duration > 0
    assert all(0 <= e["rel_t"] <= reader.duration + 0.001 for e in reader.events)
    # Recompute the mapping from the raw spans.jsonl so a reader bug cannot
    # confirm itself through its own _wall_to_video.
    lines = (recorded_session["bag_dir"] / "video" / "spans.jsonl").read_text().splitlines()
    spans = sorted((r["wall_t"], r["video_f"]) for r in map(json.loads, lines))

    def expected(t):
        video_t = 0.0
        for k, (wall_t, video_f) in enumerate(spans):
            if t < wall_t:
                break
            nxt = spans[k + 1][1] / reader.fps if k + 1 < len(spans) else float("inf")
            video_t = min(video_f / reader.fps + (t - wall_t), nxt)
        return min(round(video_t, 3), round(reader.duration, 3))

    assert all(abs(e["rel_t"] - expected(e["t"])) <= 0.002 for e in reader.events)
    ordered = [e["rel_t"] for e in sorted(reader.events, key=lambda e: e["t"])]
    assert ordered == sorted(ordered)
    assert len({round(r, 1) for r in ordered}) >= 3
    assert reader.tasks == [TASK]


def test_viewer_http_api(recorded_session, reader):
    task_info = viewer.load_task_info(reader.tasks, recorded_session["meta_dir"])
    server, base = serve(viewer.build_handler(reader, task_info))
    try:
        frames = json.loads(get(base + "/frames?t=0.5"))
        assert set(frames) == {"top", "bottom", "left", "right"}
        meta = json.loads(get(base + "/meta"))
        assert meta["duration"] > 0 and meta["tasks"][TASK]["task"] == INSTRUCTION
        files = next(e["files"] for e in reader.events if e["type"] == "vlm")
        assert get(base + f"/file/{files['dir']}/{files['images'][0]}")[:2] == b"\xff\xd8"
        expect_404(base + "/file/../events.jsonl")
        page = get(base + "/").decode()
        for marker in (
            'id="actor"',
            'id="n-success"',
            'id="btn-holds"',
            'id="n-policy_recovered"',
            'id="skills"',
            'id="learned"',
            'id="btn-filter"',
            'data-v="20"',
            'class="sect"',
            "whoLabel",
            'id="task-instr"',
            "auto-play",
        ):
            assert marker in page, marker
    finally:
        server.shutdown()


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_player_panel_and_filter_logic(tmp_path):
    script = re.search(r"<script>(.*)</script>", viewer.PLAYER_HTML, re.S).group(1)
    test_js = tmp_path / "player_logic_test.js"
    test_js.write_text(
        (PLAYER_JS / "stubs.js").read_text() + script + (PLAYER_JS / "checks.js").read_text()
    )
    result = subprocess.run(["node", str(test_js)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, (result.stdout + result.stderr)[-2000:]


def test_session_browser(recorded_session):
    root, session_dir = recorded_session["root"], recorded_session["session_dir"]
    sessions = browse.scan_sessions(root)
    assert [s["name"] for s in sessions] == [session_dir.name]
    assert sessions[0]["counts"] == {"success": 1, "recover": 1, "expand": 1}
    assert sessions[0]["tasks"] == [TASK] and sessions[0]["bags"] == ["bag"]
    handler = browse.build_handler(root, browse.ReaderCache(meta_dir=recorded_session["meta_dir"]))
    server, base = serve(handler)
    try:
        index = get(base + "/").decode()
        assert session_dir.name in index and TASK in index
        assert f'href="/s/{session_dir.name}/bag/"' in index
        page = get(base + f"/s/{session_dir.name}/bag").decode()  # 301 -> trailing slash
        assert 'id="actor"' in page and 'fetch("meta")' in page
        meta = json.loads(get(base + f"/s/{session_dir.name}/bag/meta"))
        assert meta["duration"] > 0 and meta["tasks"][TASK]["task"] == INSTRUCTION
        frames = json.loads(get(base + f"/s/{session_dir.name}/bag/frames?t=0.5"))
        assert set(frames) == {"top", "bottom", "left", "right"}
        for bad in (
            f"/s/../{session_dir.name}/bag/meta",
            "/s/%2e%2e/x/bag/meta",
            f"/s/{session_dir.name}/bag/file/../events.jsonl",
            f"/s/{session_dir.name}/notabag/meta",
        ):
            expect_404(base + bad)
    finally:
        server.shutdown()
