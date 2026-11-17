# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Browse the DAgger collection sessions under a data root and replay their bags.

The index lists each session with its episode counts per bucket
(success / recover / expand), task names and replay bags; opening a bag shows
the full replay player (viewer.py) mounted at /s/<session>/<bag>/.

    python -m failrecover.replay.browse --data-root data/failrecover [--port 8895]

The server binds to 127.0.0.1 by default; pass --host 0.0.0.0 to share it on
a trusted network.
"""

from __future__ import annotations

import argparse
import collections
import html
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from . import viewer

LABELS = ("success", "recover", "expand")
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def scan_sessions(data_root: Path) -> list:
    """Newest first: [{name, counts, tasks, bags}] for every session directory."""
    sessions = []
    if not data_root.is_dir():
        return sessions
    for sd in sorted((p for p in data_root.iterdir() if p.is_dir()), reverse=True):
        counts, tasks = {}, set()
        for label in LABELS:
            bucket = sd / label
            eps = [p for p in bucket.iterdir() if p.is_dir()] if bucket.is_dir() else []
            counts[label] = len(eps)
            for ep in eps[:3]:  # a few episodes are enough to learn the task name
                try:
                    meta = json.loads((ep / "metadata.json").read_text())
                    name = (meta.get("failrecover") or {}).get("task_name")
                    if name:
                        tasks.add(name)
                except (OSError, json.JSONDecodeError):
                    continue
        if not any(counts.values()) and not any(sd.glob("bag*")):
            continue  # not a session directory
        bags = sorted(p.name for p in sd.glob("bag*") if (p / "video" / "meta.json").is_file())
        sessions.append({"name": sd.name, "counts": counts, "tasks": sorted(tasks), "bags": bags})
    return sessions


INDEX_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>YAM · DAgger data</title>
<style>
  :root {{ --bg:#0c0d10; --panel:#111318; --card:#16181e; --line:#22252c;
          --text:#e8eaed; --muted:#878e9a; --faint:#565d68;
          --green:#3dd68c; --amber:#f5a524; --violet:#a78bfa; }}
  * {{ box-sizing:border-box; margin:0; }}
  body {{ background:var(--bg); color:var(--text); min-height:100vh;
         font:14px/1.5 -apple-system,"Segoe UI",Roboto,sans-serif;
         padding:32px 40px; }}
  .wordmark {{ font-size:15px; font-weight:650; margin-bottom:4px; }}
  .wordmark span {{ color:var(--faint); font-weight:400; }}
  .sub {{ color:var(--muted); font-size:12.5px; margin-bottom:24px; }}
  table {{ border-collapse:collapse; width:100%; max-width:1080px; }}
  th {{ text-align:left; font-size:10.5px; font-weight:600;
       letter-spacing:.14em; text-transform:uppercase; color:var(--faint);
       padding:6px 14px; }}
  td {{ background:var(--card); border-top:1px solid var(--line);
       padding:10px 14px; font-size:13.5px; }}
  tr td:first-child {{ border-radius:8px 0 0 8px; }}
  tr td:last-child {{ border-radius:0 8px 8px 0; }}
  .n {{ font-variant-numeric:tabular-nums; font-weight:650; }}
  .n.success {{ color:var(--green); }} .n.recover {{ color:var(--violet); }}
  .n.expand {{ color:var(--amber); }}
  .task {{ color:var(--muted); }}
  a.bag {{ display:inline-block; background:var(--panel); color:var(--text);
          border:1px solid var(--line); border-radius:6px; padding:3px 12px;
          margin:2px 6px 2px 0; text-decoration:none; font-size:12.5px; }}
  a.bag:hover {{ border-color:var(--green); color:var(--green); }}
  .none {{ color:var(--faint); }}
</style></head><body>
<div class="wordmark">YAM <span>/</span> Fail-Recover <span>/</span> DAgger data</div>
<div class="sub">{root} · {n} sessions · counts are episodes on disk ·
open a bag to replay the session (4 cameras, dialog, VLM checks, stats)</div>
<table>
<tr><th>session</th><th>task</th><th>success</th><th>recover</th>
<th>expand</th><th>replay bags</th></tr>
{rows}
</table></body></html>"""


def index_page(data_root: Path) -> bytes:
    rows = []
    for s in scan_sessions(data_root):
        bags = (
            " ".join(
                f'<a class="bag" href="/s/{s["name"]}/{b}/">{html.escape(b)}</a>' for b in s["bags"]
            )
            or '<span class="none">no bag</span>'
        )
        rows.append(
            "<tr>"
            f"<td>{html.escape(s['name'])}</td>"
            f'<td class="task">{html.escape(", ".join(s["tasks"]) or "—")}</td>'
            + "".join(f'<td class="n {lb}">{s["counts"][lb]}</td>' for lb in LABELS)
            + f"<td>{bags}</td></tr>"
        )
    page = INDEX_HTML.format(root=html.escape(str(data_root)), n=len(rows), rows="\n".join(rows))
    return page.encode()


class ReaderCache:
    """A few open BagReaders (they hold VideoCaptures), evicted LRU."""

    def __init__(self, limit: int = 4, meta_dir: Path | None = None):
        self.meta_dir = meta_dir or viewer.DEFAULT_META_DIR
        self.limit = limit
        self._lock = threading.Lock()
        self._readers = collections.OrderedDict()

    def get(self, bag_dir: Path) -> viewer.BagReader:
        key = str(bag_dir)
        with self._lock:
            if key in self._readers:
                self._readers.move_to_end(key)
                return self._readers[key]
        reader = viewer.BagReader(bag_dir)  # slow: outside the lock
        reader.task_info = viewer.load_task_info(reader.tasks, self.meta_dir)
        with self._lock:
            self._readers[key] = reader
            self._readers.move_to_end(key)
            while len(self._readers) > self.limit:
                _, old = self._readers.popitem(last=False)
                old.close()
        return reader


def build_handler(data_root: Path, cache: ReaderCache):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send(self, body: bytes, ctype: str, code: int = 200, location: str | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if location:
                self.send_header("Location", location)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path in ("", "/"):
                self._send(index_page(data_root), "text/html; charset=utf-8")
                return
            parts = url.path.split("/")  # /s/<session>/<bag>/<rest...>
            if len(parts) >= 3 and parts[1] == "s":
                session, bag = parts[2], parts[3] if len(parts) > 3 else ""
                if not (
                    SAFE_NAME.match(session) and SAFE_NAME.match(bag) and bag.startswith("bag")
                ):
                    self._send(b"not found", "text/plain", 404)
                    return
                if len(parts) == 4:  # /s/x/y -> /s/x/y/ (relative assets)
                    self._send(b"", "text/plain", 301, location=url.path + "/")
                    return
                bag_dir = (data_root / session / bag).resolve()
                if (
                    not str(bag_dir).startswith(str(data_root.resolve()))
                    or not (bag_dir / "video" / "meta.json").is_file()
                ):
                    self._send(b"not found", "text/plain", 404)
                    return
                try:
                    reader = cache.get(bag_dir)
                except Exception as e:
                    self._send(f"bag unreadable: {e}".encode(), "text/plain", 500)
                    return
                body, ctype, code = viewer.bag_response(
                    reader, "/".join(parts[4:]), url.query, getattr(reader, "task_info", None)
                )
                self._send(body, ctype, code)
                return
            self._send(b"not found", "text/plain", 404)

    return Handler


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data-root", type=Path, default=Path("data/failrecover"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8895)
    ap.add_argument(
        "--meta-dir",
        type=Path,
        default=viewer.DEFAULT_META_DIR,
        help="task meta files (task + completion requirement shown in the replay panel)",
    )
    args = ap.parse_args()

    n = len(scan_sessions(args.data_root))
    print(f"serving {n} sessions from {args.data_root}")
    server = ThreadingHTTPServer(
        (args.host, args.port), build_handler(args.data_root, ReaderCache(meta_dir=args.meta_dir))
    )
    server.daemon_threads = True
    print(f"listening on http://{args.host}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
