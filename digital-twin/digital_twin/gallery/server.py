# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Loopback-only report server. Keep scrubbing and the latest report available after a build."""

from __future__ import annotations

import argparse
import errno
import http.client
import re
import secrets
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from ..storage import read_json, safe_file, write_json

HOST = "127.0.0.1"
DEFAULT_PORT = 8768
TYPES = {
    ".mp4": "video/mp4",
    ".jpg": "image/jpeg",
    ".html": "text/html; charset=utf-8",
    ".json": "application/json",
}
MEDIA = re.compile(r"media/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+\.(mp4|jpg)")


class Review(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self._serve(True)

    def do_HEAD(self):
        self._serve(False)

    def do_POST(self):
        # A page, including a different localhost tab, cannot stop this server.
        if self.path != "/stop" or not secrets.compare_digest(
            self.headers.get("X-Recova-Stop", ""), self.server.key
        ):
            self.send_error(404)
            return
        self.send_response(204)
        self.end_headers()
        threading.Thread(target=self.server.shutdown, daemon=True).start()

    def _serve(self, body):
        path = urlsplit(self.path).path.lstrip("/") or "index.html"
        if path not in ("gallery.json", "index.html") and not MEDIA.fullmatch(path):
            self.send_error(404)
            return
        try:
            stream = safe_file(self.server.root, path).open("rb")
        except (OSError, ValueError):
            self.send_error(404)
            return
        with stream:
            size = stream.seek(0, 2)
            start, stop = 0, size - 1
            hit = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            partial = hit and any(hit.groups())
            if partial:
                first, last = hit.groups()
                start = int(first) if first else max(0, size - int(last))
                stop = min(stop, int(last)) if first and last else stop
                if start > stop:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
            self.send_response(206 if partial else 200)
            if partial:
                self.send_header("Content-Range", f"bytes {start}-{stop}/{size}")
            self.send_header("Content-Type", TYPES[Path(path).suffix])
            self.send_header("Content-Length", str(stop - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Recova-Server", self.server.identity)
            self.end_headers()
            if not body:
                return
            stream.seek(start)
            try:
                while start <= stop:
                    block = stream.read(min(262144, stop - start + 1))
                    if not block:
                        break
                    self.wfile.write(block)
                    start += len(block)
            except (BrokenPipeError, ConnectionResetError):
                pass


def _live(directory, stop=False):
    state = Path(directory) / ".server.json"
    if not state.is_file():
        return None
    info = read_json(state)
    conn = http.client.HTTPConnection(HOST, info["port"], timeout=1)
    try:
        conn.request("HEAD", "/")
        response = conn.getresponse()
        response.read()
        if response.getheader("X-Recova-Server") != info["identity"]:
            return None
        if stop:
            conn.request("POST", "/stop", headers={"X-Recova-Stop": info["key"]})
            if conn.getresponse().status != 204:
                raise RuntimeError("Cannot stop this report server")
        return info["port"]
    except (OSError, http.client.HTTPException):
        return None
    finally:
        conn.close()


def live_url(directory):
    """Resolve this running server independently of the port used when the job started."""
    port = _live(directory)
    return f"http://localhost:{port}/" if port else None


def stop_server(directory):
    return _live(directory, stop=True) is not None


def serve(directory, port=None):
    """Start or reuse only this report's server. An omitted port may move if 8768 is taken."""
    root = Path(directory).resolve()
    if not (root / "index.html").is_file():
        raise FileNotFoundError(f"No gallery yet in {root}")
    running = _live(root)
    if running and port not in (None, 0, running):
        raise ValueError(f"This gallery is on port {running}. Stop it first to change ports.")
    if not running:
        argv = [sys.executable, "-m", "digital_twin.gallery.server", str(root)]
        if port is not None:
            argv.extend(["--port", str(port)])
        # Only the readiness handshake is piped. The retained process serves static files.
        with (root / ".server.log").open("a") as log:
            child = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
                start_new_session=True,
            )
            with child.stdout:
                ready = child.stdout.readline()
        if not ready:
            child.wait()
            raise RuntimeError(
                f"Cannot serve the gallery. Check {root / '.server.log'} or use --port 0."
            )
        running = int(ready)
    return f"http://localhost:{running}/"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    try:
        httpd = ThreadingHTTPServer(
            (HOST, DEFAULT_PORT if args.port is None else args.port), Review
        )
    except OSError as error:
        if args.port is not None or error.errno != errno.EADDRINUSE:
            raise
        httpd = ThreadingHTTPServer((HOST, 0), Review)
    with httpd:
        httpd.root = args.root.resolve()
        httpd.identity = secrets.token_hex(16)
        httpd.key = secrets.token_hex(24)
        write_json(
            httpd.root / ".server.json",
            {
                "port": httpd.server_port,
                "identity": httpd.identity,
                "key": httpd.key,
            },
        )
        print(httpd.server_port, flush=True)
        httpd.serve_forever(poll_interval=0.1)


if __name__ == "__main__":
    main()
