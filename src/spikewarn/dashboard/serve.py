"""Serve runs/ with the live training page at http://localhost:8765/.

    .venv/Scripts/python -m spikewarn.dashboard.serve runs    # replay or watch a run
"""
from __future__ import annotations

import functools
import shutil
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class _NoCache(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args) -> None:  # keep the training console readable
        pass


def serve(runs_dir: Path, port: int = 8765) -> ThreadingHTTPServer:
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__).with_name("live.html"), runs_dir / "index.html")
    handler = functools.partial(_NoCache, directory=str(runs_dir))
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


if __name__ == "__main__":
    server = serve(Path(sys.argv[1] if len(sys.argv) > 1 else "runs"))
    print(f"Dashboard: http://localhost:{server.server_address[1]}/  (Ctrl+C to stop)")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        server.shutdown()
        server.server_close()
