#!/usr/bin/env python3
"""Local FastAPI server for the React interface."""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any

import app as legacy
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse

ROOT = Path(__file__).resolve().parent
WEB_DIST = ROOT / "frontend" / "dist"

app = FastAPI(title="AOI Analyzer", docs_url=None, redoc_url=None)


def _call_api(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"{type(exc).__name__}: {exc}",
        ) from exc


@app.get("/api/browse")
def browse(path: str = "", kind: str = "gaze") -> dict[str, Any]:
    return _call_api(legacy.api_browse, {"path": [path], "kind": [kind]})


@app.get("/api/catalogue")
def catalogue() -> dict[str, Any]:
    return _call_api(legacy.api_catalogue, {})


@app.get("/api/progress")
def progress(job: str = "") -> dict[str, Any]:
    return _call_api(legacy.api_progress, {"job": [job]})


@app.post("/api/inspect")
def inspect_files(body: dict[str, Any]) -> dict[str, Any]:
    return _call_api(legacy.api_inspect, body)


@app.post("/api/run")
def run_analysis(body: dict[str, Any]) -> dict[str, Any]:
    return _call_api(legacy.api_run, body)


@app.post("/api/batch")
def run_batch(body: dict[str, Any]) -> dict[str, Any]:
    return _call_api(legacy.api_run_batch, body)


@app.get("/api/open-folder")
def open_folder(path: str = Query(default="")) -> dict[str, bool]:
    if not path or not os.path.isdir(path):
        raise HTTPException(status_code=400, detail="Output folder does not exist.")
    try:
        if os.name == "nt":
            os.startfile(path)
        else:
            command = ["open", path] if sys.platform == "darwin" else ["xdg-open", path]
            subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not open the output folder: {exc}",
        ) from exc
    return {"ok": True}


@app.get("/{asset_path:path}")
def frontend(asset_path: str = ""):
    index = WEB_DIST / "index.html"
    if not index.is_file():
        return HTMLResponse(
            "<h1>AOI Analyzer frontend is not built yet</h1>"
            "<p>From the frontend folder, run <code>npm install</code> and "
            "<code>npm run build</code>, then restart the app.</p>",
            status_code=503,
        )

    dist_root = WEB_DIST.resolve()
    candidate = (WEB_DIST / asset_path).resolve() if asset_path else index
    if candidate.is_relative_to(dist_root) and candidate.is_file():
        return FileResponse(candidate)
    return FileResponse(index)


def _free_port(start: int) -> int:
    for port in range(start, start + 40):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError(f"No free local port found between {start} and {start + 39}.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the local AOI Analyzer web app.")
    parser.add_argument("--port", type=int, help="port to use (default: first free from 8731)")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser")
    args = parser.parse_args()

    port = args.port or _free_port(8731)
    url = f"http://127.0.0.1:{port}/"

    print("\n  AOI Analyzer")
    print(f"  running locally at {url}")
    print("  files stay on this machine; press Ctrl-C to stop\n")

    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
