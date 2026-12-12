"""Serve the disposable evidence fixture to the installed web Playwright client."""

from __future__ import annotations

import json
import socket
import subprocess
import threading
import time
from pathlib import Path


def check_reader(conv: str, work: Path) -> dict:
    import uvicorn

    from server import app

    script = Path(__file__).with_name("check_local_reader.mjs").resolve()
    if not (script.parents[2] / "web" / "dist" / "index.html").is_file():
        raise RuntimeError("Build the web frontend before checking a reader journey")
    # Bind first, so no other process can take the port between discovery
    # and startup. Skip unrelated startup and background jobs in this profile.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", log_level="error", lifespan="off"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 15
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Local reader server did not start")
                time.sleep(0.05)
            run = subprocess.run(
                ["node", str(script)], cwd=work, check=True, timeout=210,
                input=json.dumps({"port": sock.getsockname()[1], "conv": conv}),
                text=True, encoding="utf-8", stdout=subprocess.PIPE,
            )
            return json.loads(run.stdout)
        finally:
            server.should_exit = True
            thread.join(timeout=15)
            if thread.is_alive():
                raise RuntimeError("Local reader server did not stop")
