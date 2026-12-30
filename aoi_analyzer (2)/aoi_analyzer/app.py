#!/usr/bin/env python3
"""Legacy single-file browser interface and analysis API helpers.

The React/FastAPI local app is launched with ``python web_server.py``.
Running this module directly still starts the previous built-in interface.
"""

from __future__ import annotations

import importlib
import json
import os
import socket
import subprocess
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

# --------------------------------------------------------- dependencies ----
# Checked before anything else is imported. A missing library should produce a
# clear instruction, or an offer to fix it, rather than a traceback.

REQUIRED = [("pandas", "pandas"), ("numpy", "numpy"),
            ("matplotlib", "matplotlib"), ("openpyxl", "openpyxl"),
            ("fastapi", "fastapi"), ("uvicorn", "uvicorn")]


def _missing() -> list[str]:
    out = []
    for module, package in REQUIRED:
        try:
            importlib.import_module(module)
        except ImportError:
            out.append(package)
    return out


def _ensure_dependencies() -> None:
    missing = _missing()
    if not missing:
        return

    print("\n  AOI Analyzer needs a few Python libraries that aren't installed:")
    for m in missing:
        print(f"      {m}")
    print(f"\n  Install them now? [Y/n] ", end="", flush=True)

    try:
        answer = input().strip().lower()
    except EOFError:
        answer = "n"

    if answer in ("", "y", "yes"):
        print("\n  Installing. This takes a minute or two the first time.\n")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
        except subprocess.CalledProcessError:
            print("\n  The install did not finish. Try running this yourself:\n")
            print(f"      {sys.executable} -m pip install " + " ".join(missing))
            sys.exit(1)
        still = _missing()
        if still:
            print("\n  Still missing: " + ", ".join(still))
            print("  Close this window, install them, and start the app again.")
            sys.exit(1)
        print("\n  Done.\n")
    else:
        print("\n  Run this, then start the app again:\n")
        print(f"      {sys.executable} -m pip install " + " ".join(missing) + "\n")
        sys.exit(1)


_ensure_dependencies()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.aoi import describe_aois, load_aoi_key, load_aois_json          # noqa: E402
from core.batch import BatchConfig, process_participant, run_batch        # noqa: E402
from core.clean import CleanConfig                                        # noqa: E402
from core.clicks import SectionConfig, load_clicks                        # noqa: E402
from core.health import analysis_health, batch_health, inspect_health     # noqa: E402
from core.ingest import ColumnMap, load_gaze                              # noqa: E402

STATE: dict = {"last_report": None, "out_dir": None}

GAZE_EXTS = (".csv", ".tsv", ".txt", ".xlsx", ".xls")
AOI_EXTS = (".csv", ".xlsx", ".xls", ".aois")


# ============================================================== handlers ====

def api_catalogue(params: dict) -> dict:
    """The feature catalogue, grouped for the picker."""
    from core.catalogue import CATALOGUE, PAPERS, summary

    LEVELS = [
        ("fixation", "Fixations and saccades"),
        ("aoi", "Areas of interest"),
        ("visit", "Visits"),
        ("scanpath", "Scanpath and transitions"),
        ("episode", "Decisions"),
        ("session", "Whole session"),
        ("cohort", "Across participants"),
    ]
    groups: list[dict] = []
    for key, title in LEVELS:
        items = [{
            "id": f.id, "name": f.name, "construct": f.construct,
            "how": f.how, "status": f.status, "needs": f.needs,
            "contested": f.contested, "papers": f.papers,
            "readings": [{"paper": p, "claim": c} for p, c in f.readings],
        } for f in CATALOGUE if f.level == key]
        if items:
            groups.append({"key": key, "title": title, "items": items})
    return {"papers": PAPERS, "groups": groups, "summary": summary()}


# Progress is published per job id and polled by the browser. Polling rather
# than a persistent stream keeps this working through the stdlib server without
# holding a worker thread open for the whole run.
JOBS: dict[str, dict] = {}


def api_progress(params: dict) -> dict:
    job = params.get("job", [""])[0]
    return JOBS.get(job, {"stage": "waiting", "frac": 0.0, "done": False})


def _publish(job: str, stage: str, frac: float, **extra) -> None:
    if not job:
        return
    JOBS[job] = {"stage": stage, "frac": round(float(frac), 3),
                 "done": False, **extra}


def api_browse(params: dict) -> dict:
    """List one directory. Used by the built-in file picker."""
    path = params.get("path", [""])[0] or os.path.expanduser("~")
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(path):
        path = os.path.dirname(path) or os.path.expanduser("~")

    kind = params.get("kind", ["gaze"])[0]
    exts = AOI_EXTS if kind == "aoi" else GAZE_EXTS

    dirs, files = [], []
    try:
        for name in sorted(os.listdir(path), key=str.lower):
            if name.startswith("."):
                continue
            full = os.path.join(path, name)
            if os.path.isdir(full):
                dirs.append({"name": name, "path": full})
            elif name.lower().endswith(exts):
                try:
                    size = os.path.getsize(full)
                except OSError:
                    size = 0
                files.append({"name": name, "path": full, "size": size})
    except PermissionError:
        return {"error": f"No permission to read {path}"}

    parent = os.path.dirname(path)
    return {"path": path,
            "parent": parent if parent != path else None,
            "dirs": dirs, "files": files}


def api_inspect(body: dict) -> dict:
    """Detect columns and summarise each file, without processing anything."""
    out: dict = {}

    gaze_path = body.get("gaze")
    if gaze_path:
        gaze = load_gaze(gaze_path, strict=False)
        out["gaze"] = {
            "report": gaze.report,
            "columns": [str(c) for c in gaze.raw.columns],
            "chosen": gaze.colmap.chosen,
            "ambiguous": gaze.colmap.ambiguous,
            "missing": gaze.colmap.missing_required,
            "candidates": {k: [[c.column, c.score] for c in v]
                           for k, v in gaze.colmap.candidates.items()},
        }

    click_path = body.get("clicks")
    if click_path:
        cd = load_clicks(click_path, strict=False)
        labels = []
        if "label" in cd.df:
            labels = [str(x) for x in cd.df["label"].dropna().unique()[:40]]
        out["clicks"] = {
            "report": cd.report,
            "columns": [str(c) for c in cd.raw.columns],
            "chosen": cd.colmap.chosen,
            "ambiguous": cd.colmap.ambiguous,
            "labels": labels,
        }

    aoi_path = body.get("aoi")
    if aoi_path:
        aois = (load_aois_json(aoi_path) if aoi_path.lower().endswith(".aois")
                else load_aoi_key(aoi_path))
        info = describe_aois(aois)
        info["merged_ids"] = {k: v for k, v in (info.get("merged_ids") or {}).items()}
        out["aoi"] = info

    out["health_checks"] = inspect_health(out)
    return out


def _build_config(body: dict) -> BatchConfig:
    c = body.get("clean", {})
    s = body.get("sections", {})
    return BatchConfig(
        gaze_dir=os.path.dirname(body.get("gaze", "")) or ".",
        click_dir=(os.path.dirname(body["clicks"]) if body.get("clicks") else None),
        aoi_key=body.get("aoi", ""),
        output_dir=body.get("out") or os.path.join(os.getcwd(), "aoi_output"),
        use_embedded_clicks=bool(body.get("embedded")),
        margin_px=float(body.get("margin") or 0),
        primary_strategy=body.get("primary", "smallest"),
        trim_pre_task=bool(c.get("trim_pre_task", True)),
        clean_config=CleanConfig(
            require_eye_tracker_sensor=bool(c.get("sensor", True)),
            exclude_calibration=bool(c.get("calibration", True)),
            require_named_stimulus=bool(c.get("stimulus", True)),
            require_valid_eye=bool(c.get("validity", True)),
            require_both_eyes=bool(c.get("both_eyes", False)),
            filter_movement_type=bool(c.get("movement", True)),
            check_bounds=bool(c.get("bounds", True)),
            min_fixation_ms=(float(c["min_fix"]) if c.get("min_fix") else None),
            max_fixation_ms=(float(c["max_fix"]) if c.get("max_fix") else None),
        ),
        section_config=SectionConfig(
            start_pattern=s.get("start") or r"initiali[sz]e",
            advance_pattern=s.get("advance") or r"next\s*section",
        ),
    )


def api_run(body: dict) -> dict:
    """Process a single participant, publishing progress as it goes."""
    job = str(body.get("job") or "")
    cfg = _build_config(body)

    _publish(job, "Reading the AOI key", 0.03)
    aois = (load_aois_json(cfg.aoi_key) if cfg.aoi_key.lower().endswith(".aois")
            else load_aoi_key(cfg.aoi_key))

    _publish(job, "Loading the recording", 0.08)
    res = process_participant(str(body.get("participant") or "1"),
                              body["gaze"], body.get("clicks"), aois, cfg,
                              progress=lambda s, f: _publish(job, s, 0.08 + 0.52 * f))
    if not res.ok:
        JOBS[job] = {"stage": "failed", "frac": 1.0, "done": True}
        return {"ok": False, "error": res.error}

    report = res.report

    wanted = body.get("features") or []
    if wanted:
        from core.features import compute
        _publish(job, "Computing features", 0.62)
        fs = compute(
            wanted,
            fixations=res.extras["fixations"],
            samples=res.extras["samples"],
            aois=aois,
            primary=res.extras["fix_primary"],
            clicks=res.extras["clicks"],
            sections=res.extras["bounds"] or None,
            screen=res.extras["screen"],
            sample_hz=res.extras["sample_hz"],
            raw=res.extras["raw"],
            progress=lambda s, f: _publish(job, s, 0.62 + 0.36 * f),
        )
        report["features"] = fs.values
        report["features_skipped"] = fs.skipped
        report["visits"] = fs.visits.to_dict("records")

        import pandas as _pd
        _pd.DataFrame(fs.visits).to_csv(
            os.path.join(cfg.output_dir, f"visits_{res.participant}.csv"), index=False)

    JOBS[job] = {"stage": "Done", "frac": 1.0, "done": True}
    STATE["last_report"] = report
    STATE["out_dir"] = cfg.output_dir
    return {
        "ok": True,
        "report": report,
        "out_dir": cfg.output_dir,
        "health_checks": analysis_health(report, cfg.output_dir, wanted),
    }


def api_run_batch(body: dict) -> dict:
    """Process a directory of participants."""
    cfg = _build_config(body)
    cfg.gaze_dir = body["gaze_dir"]
    cfg.click_dir = body.get("click_dir")
    cfg.id_pattern = body.get("id_pattern") or r"(\d+)"

    result = run_batch(cfg)
    STATE["out_dir"] = cfg.output_dir
    response = {
        "ok": True,
        "processed": result["processed"],
        "failed": result["failed"],
        "issues": result["issues"],
        "summary_file": result["summary_file"],
        "combined_file": result["combined_file"],
        "reports": [r.report if r.ok
                    else {"participant": r.participant,
                          "error": r.error.splitlines()[0]}
                    for r in result["results"]],
        "out_dir": cfg.output_dir,
    }
    response["health_checks"] = batch_health(result)
    return response


ROUTES_GET = {"/api/browse": api_browse,
               "/api/catalogue": api_catalogue,
               "/api/progress": api_progress}
ROUTES_POST = {"/api/inspect": api_inspect,
               "/api/run": api_run,
               "/api/batch": api_run_batch}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):        # keep the console readable
        pass

    def _send(self, code: int, payload, ctype="application/json"):
        data = (payload if isinstance(payload, bytes)
                else json.dumps(payload, default=str).encode("utf-8"))
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            return self._send(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
        if u.path == "/api/open-folder":
            _open_folder(parse_qs(u.query).get("path", [""])[0])
            return self._send(200, {"ok": True})
        fn = ROUTES_GET.get(u.path)
        if fn:
            try:
                return self._send(200, fn(parse_qs(u.query)))
            except Exception as exc:
                return self._send(200, {"error": f"{type(exc).__name__}: {exc}"})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        fn = ROUTES_POST.get(u.path)
        if not fn:
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            return self._send(200, fn(body))
        except Exception as exc:
            traceback.print_exc()
            return self._send(200, {"ok": False,
                                    "error": f"{type(exc).__name__}: {exc}"})


def _open_folder(path: str) -> None:
    if not path or not os.path.isdir(path):
        return
    try:
        if sys.platform == "darwin":
            os.system(f'open "{path}"')
        elif os.name == "nt":
            os.startfile(path)                                # type: ignore
        else:
            os.system(f'xdg-open "{path}" >/dev/null 2>&1 &')
    except Exception:
        pass


def _free_port(start: int = 8731) -> int:
    for p in range(start, start + 40):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return start


# ================================================================== HTML ====

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AOI Analyzer</title>
<style>
:root{
  --paper:#eef0f3; --card:#fbfcfd; --ink:#141c2b; --ink-2:#4a5568;
  --line:#d3d8e0; --line-2:#e6eaef;
  --keep:#0f766e; --keep-soft:#d3e9e6;
  --drop:#a8b0bd; --drop-soft:#dfe3e9;
  --warn:#a1620a; --warn-soft:#f7e9cf;
  --bad:#9b2226;
  --mono:ui-monospace,"SF Mono",SFMono-Regular,"JetBrains Mono",Menlo,Consolas,monospace;
  --sans:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
}
*{box-sizing:border-box}
html,body{margin:0;height:100%}
body{background:var(--paper);color:var(--ink);font-family:var(--sans);font-size:14px;line-height:1.55}
button,input,select{font:inherit;color:inherit}

.shell{display:grid;grid-template-columns:236px 1fr;min-height:100vh}

/* ---- rail ---- */
.rail{background:var(--ink);color:#c9d2e0;padding:22px 0;position:sticky;top:0;height:100vh;overflow:auto}
.brand{padding:0 22px 20px;border-bottom:1px solid #263047;margin-bottom:14px}
.brand h1{margin:0;font-size:15px;letter-spacing:.02em;color:#fff;font-weight:600}
.brand p{margin:5px 0 0;font-family:var(--mono);font-size:10.5px;letter-spacing:.11em;text-transform:uppercase;color:#6d7c96}
.step{display:flex;gap:11px;align-items:baseline;padding:9px 22px;cursor:pointer;border-left:2px solid transparent;transition:background .12s}
.step:hover{background:#1c2537}
.step[aria-current="true"]{background:#1c2537;border-left-color:var(--keep);color:#fff}
.step[disabled]{opacity:.34;pointer-events:none}
.step .n{font-family:var(--mono);font-size:10.5px;color:#61708c;min-width:15px}
.step[aria-current="true"] .n{color:var(--keep)}
.step .t{font-size:13px}
.rail-foot{padding:16px 22px 0;margin-top:16px;border-top:1px solid #263047;font-family:var(--mono);font-size:10.5px;color:#5c6a82;line-height:1.7}

/* ---- main ---- */
.main{padding:34px 42px 80px;max-width:1080px}
.panel{display:none}.panel.on{display:block}
.eyebrow{font-family:var(--mono);font-size:10.5px;letter-spacing:.13em;text-transform:uppercase;color:var(--ink-2);margin-bottom:7px}
h2{margin:0 0 6px;font-size:23px;letter-spacing:-.012em;font-weight:600}
.lede{color:var(--ink-2);margin:0 0 26px;max-width:60ch}

.card{background:var(--card);border:1px solid var(--line);border-radius:9px;padding:20px;margin-bottom:16px}
.card h3{margin:0 0 4px;font-size:14px;font-weight:600}
.card .sub{color:var(--ink-2);font-size:13px;margin:0 0 15px}

/* file rows */
.frow{display:grid;grid-template-columns:132px 1fr auto;gap:11px;align-items:center;margin-bottom:10px}
.frow label{font-family:var(--mono);font-size:11px;letter-spacing:.05em;text-transform:uppercase;color:var(--ink-2)}
.frow .val{font-family:var(--mono);font-size:12px;background:#fff;border:1px solid var(--line);border-radius:6px;padding:8px 11px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--ink-2)}
.frow .val.set{color:var(--ink)}
.opt{font-family:var(--mono);font-size:10px;color:var(--ink-2);letter-spacing:.06em}

button{background:#fff;border:1px solid var(--line);border-radius:6px;padding:8px 14px;cursor:pointer;transition:border-color .12s,background .12s}
button:hover{border-color:var(--ink-2)}
button:focus-visible{outline:2px solid var(--keep);outline-offset:2px}
.primary{background:var(--ink);color:#fff;border-color:var(--ink);font-weight:500}
.primary:hover{background:#232f47}
.primary[disabled]{opacity:.4;cursor:not-allowed}
.ghost{background:transparent}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.spacer{flex:1}

/* readout */
.readout{display:grid;grid-template-columns:repeat(auto-fit,minmax(148px,1fr));gap:1px;background:var(--line-2);border:1px solid var(--line);border-radius:8px;overflow:hidden}
.readout div{background:var(--card);padding:13px 15px}
.readout .k{font-family:var(--mono);font-size:10px;letter-spacing:.1em;text-transform:uppercase;color:var(--ink-2)}
.readout .v{font-family:var(--mono);font-size:17px;margin-top:3px}
.readout .v small{font-size:11px;color:var(--ink-2)}

/* THE CASCADE — signature element */
.cascade{margin-top:6px}
.cstep{display:grid;grid-template-columns:158px 1fr 118px;gap:13px;align-items:center;padding:5px 0}
.cstep .cname{font-family:var(--mono);font-size:11px;color:var(--ink-2);text-align:right;letter-spacing:.03em}
.cbar{height:19px;background:var(--drop-soft);border-radius:3px;overflow:hidden;position:relative}
.cbar i{display:block;height:100%;background:var(--keep);border-radius:3px 0 0 3px;transition:width .5s cubic-bezier(.22,1,.36,1)}
.cstep .cnum{font-family:var(--mono);font-size:12px;text-align:right}
.cstep .cnum b{font-weight:600}
.cstep .cnum s{color:var(--bad);text-decoration:none;font-size:11px}
.cstep.head .cbar{background:var(--keep);}
.legend{display:flex;gap:16px;font-family:var(--mono);font-size:10.5px;color:var(--ink-2);margin-top:12px;padding-left:171px}
.legend span{display:flex;align-items:center;gap:6px}
.swatch{width:10px;height:10px;border-radius:2px}

/* tables */
table{width:100%;border-collapse:collapse;font-size:13px}
th{font-family:var(--mono);font-size:10px;letter-spacing:.09em;text-transform:uppercase;color:var(--ink-2);text-align:left;font-weight:500;padding:7px 9px;border-bottom:1px solid var(--line)}
td{padding:7px 9px;border-bottom:1px solid var(--line-2)}
td.num,th.num{text-align:right;font-family:var(--mono)}
tr:last-child td{border-bottom:none}
.mono{font-family:var(--mono);font-size:12px}

/* column mapping */
.map{display:grid;grid-template-columns:repeat(auto-fill,minmax(292px,1fr));gap:9px}
.mapitem{border:1px solid var(--line);border-radius:7px;padding:9px 11px;background:#fff}
.mapitem.amb{border-color:var(--warn);background:var(--warn-soft)}
.mapitem .role{font-family:var(--mono);font-size:10px;letter-spacing:.08em;text-transform:uppercase;color:var(--ink-2);margin-bottom:5px}
.mapitem select{width:100%;padding:5px 7px;border:1px solid var(--line);border-radius:5px;background:#fbfcfd;font-family:var(--mono);font-size:11.5px}
.flag{font-family:var(--mono);font-size:10px;color:var(--warn);margin-top:5px;letter-spacing:.04em}

/* toggles */
.toggles{display:grid;grid-template-columns:repeat(auto-fill,minmax(238px,1fr));gap:7px}
.tg{display:flex;gap:9px;align-items:flex-start;padding:9px 11px;border:1px solid var(--line);border-radius:7px;background:#fff;cursor:pointer}
.tg:hover{border-color:var(--ink-2)}
.tg input{margin:3px 0 0}
.tg .lab{font-size:13px}
.tg .hint{font-size:11.5px;color:var(--ink-2);margin-top:2px;line-height:1.4}

.field{margin-bottom:12px}
.field label{display:block;font-family:var(--mono);font-size:10px;letter-spacing:.09em;text-transform:uppercase;color:var(--ink-2);margin-bottom:5px}
.field input,.field select{width:100%;padding:8px 11px;border:1px solid var(--line);border-radius:6px;background:#fff;font-family:var(--mono);font-size:12.5px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:13px}

/* notes */
.note{border-left:3px solid var(--line);padding:10px 14px;margin:13px 0;font-size:13px;color:var(--ink-2);background:#f6f8fa;border-radius:0 6px 6px 0}
.note.warn{border-left-color:var(--warn);background:var(--warn-soft);color:#6b4406}
.note.bad{border-left-color:var(--bad);background:#f7e4e4;color:#7a1c1f}
.note.good{border-left-color:var(--keep);background:var(--keep-soft);color:#0b5b54}
.note b{color:inherit}

/* feature picker */
.fgroup{margin-bottom:9px;border:1px solid var(--line);border-radius:8px;background:var(--card);overflow:hidden}
.fgroup>summary{padding:11px 15px;cursor:pointer;font-weight:600;font-size:13.5px;list-style:none;display:flex;align-items:center;gap:10px}
.fgroup>summary::-webkit-details-marker{display:none}
.fgroup>summary::before{content:"▸";color:var(--ink-2);font-size:11px;transition:transform .15s}
.fgroup[open]>summary::before{transform:rotate(90deg)}
.fgroup>summary .cnt{margin-left:auto;font-family:var(--mono);font-size:10.5px;color:var(--ink-2);font-weight:400}
.frow2{display:flex;gap:11px;padding:10px 15px;border-top:1px solid var(--line-2);align-items:flex-start}
.frow2.off{opacity:.55}
.frow2 input{margin:3px 0 0}
.frow2 .body{flex:1;min-width:0}
.frow2 .nm{font-size:13px;font-weight:500;display:flex;align-items:center;gap:7px;flex-wrap:wrap}
.frow2 .how{font-size:12px;color:var(--ink-2);margin-top:3px;line-height:1.45}
.pill{font-family:var(--mono);font-size:9.5px;letter-spacing:.07em;text-transform:uppercase;padding:2px 6px;border-radius:3px;background:var(--drop-soft);color:var(--ink-2)}
.pill.dis{background:var(--warn-soft);color:var(--warn)}
.pill.con{background:#e4e0f2;color:#4c3d8f}
.reads{margin-top:7px;font-size:12px}
.reads summary{cursor:pointer;font-family:var(--mono);font-size:10.5px;letter-spacing:.06em;color:var(--keep)}
.reads ul{margin:7px 0 0;padding-left:16px}
.reads li{margin-bottom:5px;color:var(--ink-2);line-height:1.45}
.reads b{font-family:var(--mono);font-size:10.5px;color:var(--ink)}

/* progress */
.prog{margin:16px 0;padding:15px 17px;border:1px solid var(--line);border-radius:8px;background:var(--card);display:none}
.prog.on{display:block}
.prog .stage{font-family:var(--mono);font-size:12px;margin-bottom:9px;display:flex}
.prog .stage .pct{margin-left:auto;color:var(--ink-2)}
.ptrack{height:6px;background:var(--drop-soft);border-radius:3px;overflow:hidden}
.ptrack i{display:block;height:100%;background:var(--keep);width:0;transition:width .3s ease}
.plog{margin-top:11px;font-family:var(--mono);font-size:11px;color:var(--ink-2);max-height:112px;overflow:auto;line-height:1.75}
.plog div::before{content:"✓ ";color:var(--keep)}

/* modal */
.veil{position:fixed;inset:0;background:rgba(20,28,43,.42);display:none;align-items:center;justify-content:center;z-index:50;padding:22px}
.veil.on{display:flex}
.modal{background:var(--card);border-radius:11px;width:min(760px,100%);max-height:82vh;display:flex;flex-direction:column;overflow:hidden;box-shadow:0 22px 60px rgba(20,28,43,.3)}
.modal header{padding:15px 20px;border-bottom:1px solid var(--line);display:flex;align-items:center;gap:12px}
.modal header .p{flex:1;font-family:var(--mono);font-size:11.5px;color:var(--ink-2);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;direction:rtl;text-align:left}
.modal .list{overflow:auto;padding:7px 0}
.item{display:flex;gap:11px;align-items:center;padding:8px 20px;cursor:pointer;font-family:var(--mono);font-size:12.5px}
.item:hover{background:var(--keep-soft)}
.item .ic{color:var(--ink-2);width:15px}
.item .sz{margin-left:auto;font-size:10.5px;color:var(--ink-2)}
.modal footer{padding:13px 20px;border-top:1px solid var(--line);display:flex;gap:10px;align-items:center}
.modal footer input{flex:1;padding:8px 11px;border:1px solid var(--line);border-radius:6px;font-family:var(--mono);font-size:11.5px}

.busy{display:none;align-items:center;gap:11px;font-family:var(--mono);font-size:12px;color:var(--ink-2);padding:11px 0}
.busy.on{display:flex}
.dot{width:8px;height:8px;border-radius:50%;background:var(--keep);animation:p 1.1s ease-in-out infinite}
.dot:nth-child(2){animation-delay:.16s}.dot:nth-child(3){animation-delay:.32s}
@keyframes p{0%,100%{opacity:.22;transform:scale(.8)}50%{opacity:1;transform:scale(1)}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
@media (max-width:820px){.shell{grid-template-columns:1fr}.rail{position:static;height:auto}.main{padding:24px 18px 60px}.grid2{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="shell">
  <nav class="rail">
    <div class="brand"><h1>AOI Analyzer</h1><p>Gaze &middot; Clicks &middot; Areas</p></div>
    <div class="step" data-go="0" aria-current="true"><span class="n">01</span><span class="t">Choose files</span></div>
    <div class="step" data-go="1" disabled><span class="n">02</span><span class="t">Confirm columns</span></div>
    <div class="step" data-go="2" disabled><span class="n">03</span><span class="t">Set filters</span></div>
    <div class="step" data-go="3" disabled><span class="n">04</span><span class="t">Choose features</span></div>
    <div class="step" data-go="4" disabled><span class="n">05</span><span class="t">Results</span></div>
    <div class="rail-foot">Files stay on this<br>machine. Nothing is<br>uploaded anywhere.</div>
  </nav>

  <main class="main">

    <!-- 1 FILES -->
    <section class="panel on" id="p0">
      <div class="eyebrow">Step one</div>
      <h2>Choose your files</h2>
      <p class="lede">A gaze recording and an AOI key are required. A clickstream is optional, but without one there are no section boundaries, and AOIs from different sections will overlap.</p>

      <div class="card">
        <h3>Single participant</h3>
        <p class="sub">Point at the files on disk. They are read directly, not copied.</p>
        <div class="frow"><label>Gaze recording</label><div class="val" id="v-gaze">No file chosen</div><button data-pick="gaze" data-kind="gaze">Browse</button></div>
        <div class="frow"><label>AOI key</label><div class="val" id="v-aoi">No file chosen</div><button data-pick="aoi" data-kind="aoi">Browse</button></div>
        <div class="frow"><label>Clickstream <span class="opt">OPT</span></label><div class="val" id="v-clicks">No file chosen</div><button data-pick="clicks" data-kind="gaze">Browse</button></div>
        <div class="row" style="margin-top:15px">
          <label class="tg" style="border:none;padding:0;background:none">
            <input type="checkbox" id="embedded">
            <span><span class="lab">Use mouse clicks from the gaze file</span>
            <span class="hint">Tobii logs clicks inline, on the same clock. No sync needed.</span></span>
          </label>
        </div>
        <div class="row" style="margin-top:16px">
          <button class="primary" id="btn-inspect" disabled>Read files</button>
          <div class="spacer"></div>
          <button class="ghost" id="btn-batch-mode">Process a folder instead</button>
        </div>
        <div class="busy" id="busy0"><span class="dot"></span><span class="dot"></span><span class="dot"></span><span>Reading</span></div>
        <div id="err0"></div>
      </div>

      <div class="card" id="card-batch" style="display:none">
        <h3>Whole cohort</h3>
        <p class="sub">Participants are paired by an ID read from the filename, so <span class="mono">Recording10</span> pairs with <span class="mono">clickstream_10</span> and not with whatever happens to sort next to it.</p>
        <div class="frow"><label>Gaze folder</label><div class="val" id="v-gdir">No folder chosen</div><button data-pick="gaze_dir" data-kind="gaze" data-dir="1">Browse</button></div>
        <div class="frow"><label>Click folder <span class="opt">OPT</span></label><div class="val" id="v-cdir">No folder chosen</div><button data-pick="click_dir" data-kind="gaze" data-dir="1">Browse</button></div>
        <div class="field" style="max-width:290px;margin-top:12px"><label>ID pattern</label><input id="idpat" value="(\d+)"></div>
        <button class="primary" id="btn-batch">Run the cohort</button>
        <div class="busy" id="busyB"><span class="dot"></span><span class="dot"></span><span class="dot"></span><span>Processing</span></div>
      </div>
    </section>

    <!-- 2 COLUMNS -->
    <section class="panel" id="p1">
      <div class="eyebrow">Step two</div>
      <h2>Confirm the columns</h2>
      <p class="lede">Detection is a proposal, not a verdict. Anything highlighted had two close candidates and is worth a look before it feeds the numbers.</p>
      <div id="detected"></div>
      <div class="card"><h3>Gaze columns</h3><p class="sub">Change any that look wrong.</p><div class="map" id="map-gaze"></div></div>
      <div class="card" id="card-clickcols" style="display:none"><h3>Clickstream columns</h3><p class="sub">The label column is what section detection reads.</p><div class="map" id="map-click"></div><div id="labelbox"></div></div>
      <div id="aoibox"></div>
      <div class="row"><button class="primary" data-go="2">Continue to filters</button><button class="ghost" data-go="0">Back</button></div>
    </section>

    <!-- 3 FILTERS -->
    <section class="panel" id="p2">
      <div class="eyebrow">Step three</div>
      <h2>Set the filters</h2>
      <p class="lede">These are methodological choices, so they are yours to make. Nothing is deleted either way — every removed row keeps a reason you can inspect afterwards.</p>

      <div class="card">
        <h3>Which samples count</h3>
        <p class="sub">Applied in order. Each one is reported separately in the results.</p>
        <div class="toggles">
          <label class="tg"><input type="checkbox" id="f-sensor" checked><span><span class="lab">Eye tracker samples only</span><span class="hint">Drops rows logged by the mouse</span></span></label>
          <label class="tg"><input type="checkbox" id="f-calib" checked><span><span class="lab">Exclude calibration</span><span class="hint">Calibration and validation screens</span></span></label>
          <label class="tg"><input type="checkbox" id="f-stim" checked><span><span class="lab">Require a named stimulus</span><span class="hint">Rows with no stimulus can't map to AOIs</span></span></label>
          <label class="tg"><input type="checkbox" id="f-valid" checked><span><span class="lab">Require a valid eye</span><span class="hint">At least one eye tracked</span></span></label>
          <label class="tg"><input type="checkbox" id="f-both"><span><span class="lab">Require both eyes</span><span class="hint">Stricter; removes more</span></span></label>
          <label class="tg"><input type="checkbox" id="f-move" checked><span><span class="lab">Fixations and saccades only</span><span class="hint">Drops unclassified samples</span></span></label>
          <label class="tg"><input type="checkbox" id="f-bounds" checked><span><span class="lab">Drop gaze off the screen</span><span class="hint">Never clamped to the edge — that invents fixations at the border</span></span></label>
          <label class="tg"><input type="checkbox" id="f-pretask" checked><span><span class="lab">Drop gaze before the first click</span><span class="hint">Time before the task began</span></span></label>
        </div>
      </div>

      <div class="card">
        <h3>Fixation duration</h3>
        <p class="sub">Left empty, nothing is removed and the distribution is reported so you can decide afterwards.</p>
        <div class="grid2">
          <div class="field"><label>Minimum (ms)</label><input id="minfix" placeholder="none"></div>
          <div class="field"><label>Maximum (ms)</label><input id="maxfix" placeholder="none"></div>
        </div>
      </div>

      <div class="card">
        <h3>Sections</h3>
        <p class="sub">Section boundaries are read from the click labels. Adjust these if your logger words them differently.</p>
        <div class="grid2">
          <div class="field"><label>First section marker</label><input id="secstart" value="initiali[sz]e"></div>
          <div class="field"><label>Advance marker</label><input id="secadv" value="next\s*section"></div>
        </div>
        <div class="note">AOIs in different sections sit at the same screen coordinates. Without boundaries a single gaze point can register on eight AOIs at once; with them, at most two — and that two is a question containing its own option.</div>
      </div>

      <div class="card">
        <h3>Areas of interest</h3>
        <div class="grid2">
          <div class="field"><label>Margin (px)</label><input id="margin" value="0"><span class="hint" style="font-size:11.5px;color:var(--ink-2)">Widens every AOI to absorb tracker error</span></div>
          <div class="field"><label>When AOIs overlap</label>
            <select id="primary">
              <option value="smallest">Smallest wins — an option beats its question box</option>
              <option value="largest">Largest wins</option>
              <option value="none">Keep the first listed</option>
            </select>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="field"><label>Output folder</label><input id="outdir" placeholder="aoi_output"></div>
      </div>

      <div class="row"><button class="primary" data-go="3">Continue to features</button><button class="ghost" data-go="1">Back</button></div>
    </section>

    <!-- 4 FEATURES -->
    <section class="panel" id="p3">
      <div class="eyebrow">Step four</div>
      <h2>Choose features</h2>
      <p class="lede">Measures drawn from nine published studies. Each shows how it is computed and what the papers claim it means &mdash; those claims are attributed, and several papers disagree with each other.</p>
      <div id="cat-summary"></div>
      <div class="row" style="margin:14px 0">
        <button id="sel-ready">Select everything computable</button>
        <button class="ghost" id="sel-core">Select a core set</button>
        <button class="ghost" id="sel-none">Clear</button>
        <div class="spacer"></div>
        <span class="mono" id="sel-count" style="font-size:12px;color:var(--ink-2)"></span>
      </div>
      <div id="catalogue"></div>
      <div class="row"><button class="primary" id="btn-run">Run the analysis</button><button class="ghost" data-go="2">Back</button></div>
      <div id="prog"></div>
      <div id="err2"></div>
    </section>

    <!-- 4 RESULTS -->
    <section class="panel" id="p4">
      <div class="eyebrow">Step five</div>
      <h2>Results</h2>
      <p class="lede" id="res-lede"></p>
      <div id="results"></div>
    </section>
  </main>
</div>

<div class="veil" id="veil">
  <div class="modal">
    <header><strong id="mtitle">Choose a file</strong><span class="p" id="mpath"></span><button id="mup">Up</button></header>
    <div class="list" id="mlist"></div>
    <footer><input id="mmanual" placeholder="Or type a full path"><button id="museman">Use this</button><button class="ghost" id="mclose">Cancel</button></footer>
  </div>
</div>

<script>
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
const S={files:{},insp:null,pickDir:false,pickKey:null,dirMode:false};
const fmt=n=>(n==null?'—':n.toLocaleString());
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

/* nav */
function go(i){
  $$('.panel').forEach((p,k)=>p.classList.toggle('on',k===i));
  $$('.step').forEach((s,k)=>s.setAttribute('aria-current',k===i?'true':'false'));
  window.scrollTo(0,0);
}
function unlock(i){ $$('.step')[i].removeAttribute('disabled'); }
document.addEventListener('click',e=>{
  const t=e.target.closest('[data-go]'); if(!t||t.hasAttribute('disabled'))return;
  go(+t.dataset.go);
});

/* file picker */
let pickTarget=null;
async function browse(path){
  const kind=pickTarget?.kind||'gaze';
  const r=await fetch(`/api/browse?path=${encodeURIComponent(path||'')}&kind=${kind}`).then(r=>r.json());
  if(r.error){ $('#mlist').innerHTML=`<div class="item">${esc(r.error)}</div>`; return; }
  $('#mpath').textContent=r.path; $('#mpath').dataset.cur=r.path;
  $('#mup').disabled=!r.parent; $('#mup').dataset.p=r.parent||'';
  let h='';
  if(S.dirMode) h+=`<div class="item" data-use="${esc(r.path)}"><span class="ic">✓</span><b>Use this folder</b></div>`;
  h+=r.dirs.map(d=>`<div class="item" data-dir="${esc(d.path)}"><span class="ic">▸</span>${esc(d.name)}</div>`).join('');
  if(!S.dirMode) h+=r.files.map(f=>`<div class="item" data-file="${esc(f.path)}"><span class="ic">·</span>${esc(f.name)}<span class="sz">${(f.size/1048576).toFixed(1)} MB</span></div>`).join('');
  $('#mlist').innerHTML=h||'<div class="item">Nothing here to open</div>';
}
$$('[data-pick]').forEach(b=>b.onclick=()=>{
  pickTarget={key:b.dataset.pick,kind:b.dataset.kind};
  S.dirMode=b.dataset.dir==='1';
  $('#mtitle').textContent=S.dirMode?'Choose a folder':'Choose a file';
  $('#veil').classList.add('on'); browse(S.files[pickTarget.key]||'');
});
$('#mlist').onclick=e=>{
  const it=e.target.closest('.item'); if(!it)return;
  if(it.dataset.dir) return browse(it.dataset.dir);
  const p=it.dataset.file||it.dataset.use; if(p) choose(p);
};
$('#mup').onclick=()=>browse($('#mup').dataset.p);
$('#mclose').onclick=()=>$('#veil').classList.remove('on');
$('#museman').onclick=()=>{const v=$('#mmanual').value.trim(); if(v)choose(v);};
$('#veil').onclick=e=>{if(e.target.id==='veil')$('#veil').classList.remove('on')};

function choose(p){
  S.files[pickTarget.key]=p;
  const map={gaze:'#v-gaze',aoi:'#v-aoi',clicks:'#v-clicks',gaze_dir:'#v-gdir',click_dir:'#v-cdir'};
  const el=$(map[pickTarget.key]); el.textContent=p.split(/[\\/]/).pop()||p; el.classList.add('set'); el.title=p;
  $('#veil').classList.remove('on');
  $('#btn-inspect').disabled=!(S.files.gaze&&S.files.aoi);
}

$('#btn-batch-mode').onclick=()=>{
  const c=$('#card-batch'); const on=c.style.display==='none';
  c.style.display=on?'block':'none';
  $('#btn-batch-mode').textContent=on?'Hide folder mode':'Process a folder instead';
};

/* inspect */
$('#btn-inspect').onclick=async()=>{
  $('#busy0').classList.add('on'); $('#err0').innerHTML='';
  try{
    const body={gaze:S.files.gaze,aoi:S.files.aoi};
    if(S.files.clicks && !$('#embedded').checked) body.clicks=S.files.clicks;
    const r=await fetch('/api/inspect',{method:'POST',body:JSON.stringify(body)}).then(r=>r.json());
    if(r.error) throw new Error(r.error);
    S.insp=r; renderInspect(r); unlock(1); unlock(2); unlock(3); go(1);
  }catch(e){ $('#err0').innerHTML=`<div class="note bad">Could not read the files. ${esc(e.message)}</div>`; }
  finally{ $('#busy0').classList.remove('on'); }
};

function renderInspect(r){
  const g=r.gaze, rep=g.report;
  const conf=rep.time_confidence;
  $('#detected').innerHTML=`
    <div class="readout">
      <div><div class="k">Samples</div><div class="v">${fmt(rep.rows)}</div></div>
      <div><div class="k">Columns</div><div class="v">${rep.source_columns}</div></div>
      <div><div class="k">Sampling rate</div><div class="v">${rep.sample_hz??'—'} <small>Hz</small></div></div>
      <div><div class="k">Duration</div><div class="v">${rep.duration_s} <small>s</small></div></div>
      <div><div class="k">Screen</div><div class="v">${rep.screen?rep.screen.join('×'):'—'}</div></div>
      <div><div class="k">Time unit</div><div class="v">${rep.time_unit}</div></div>
    </div>
    <div class="note ${conf==='high'?'good':'warn'}">Timestamps read as <b>${rep.time_unit}</b> — ${esc(rep.time_reason)}.</div>`;

  $('#map-gaze').innerHTML=Object.entries(g.chosen).map(([role,col])=>{
    const amb=g.ambiguous.includes(role);
    const opts=['<option value="">(not used)</option>'].concat(
      g.columns.map(c=>`<option value="${esc(c)}"${c===col?' selected':''}>${esc(c)}</option>`)).join('');
    return `<div class="mapitem ${amb?'amb':''}"><div class="role">${role}</div>
      <select data-role="${role}">${opts}</select>
      ${amb?'<div class="flag">Two close matches — check this one</div>':''}</div>`;
  }).join('');

  if(r.clicks){
    $('#card-clickcols').style.display='block';
    const c=r.clicks;
    $('#map-click').innerHTML=Object.entries(c.chosen).map(([role,col])=>{
      const opts=['<option value="">(not used)</option>'].concat(
        c.columns.map(x=>`<option value="${esc(x)}"${x===col?' selected':''}>${esc(x)}</option>`)).join('');
      return `<div class="mapitem"><div class="role">${role}</div><select data-crole="${role}">${opts}</select></div>`;
    }).join('');
    const kind=c.report.time_kind;
    let lb=`<div class="note ${kind==='absolute'?'good':'warn'}">${c.report.events} click events. Timestamps are <b>${kind}</b>${kind==='absolute'?' — these align exactly with the recording clock, no estimation needed.':' — no wall clock, so alignment will be approximate.'}</div>`;
    if(c.labels.length){
      const hit=c.labels.filter(l=>/initiali[sz]e|next\s*section/i.test(l));
      lb+=`<div class="note ${hit.length?'good':'warn'}">${hit.length?`Section markers found: <b>${hit.map(esc).join('</b>, <b>')}</b>`:'No section markers matched the default patterns. Set them in step three, or sections will not be detected.'}</div>`;
      lb+=`<div style="margin-top:8px" class="mono">${c.labels.slice(0,14).map(esc).join(' · ')}</div>`;
    }
    $('#labelbox').innerHTML=lb;
  }

  if(r.aoi){
    const a=r.aoi, merged=Object.entries(a.merged_ids||{});
    $('#aoibox').innerHTML=`<div class="card"><h3>Areas of interest</h3>
      <div class="readout" style="margin-bottom:12px">
        <div><div class="k">AOIs</div><div class="v">${a.count}</div></div>
        <div><div class="k">Sections</div><div class="v">${(a.sections||[]).length}</div></div>
        <div><div class="k">Rectangles</div><div class="v">${a.rectangles}</div></div>
        <div><div class="k">Polygons</div><div class="v">${a.polygons}</div></div>
        <div><div class="k">Moving</div><div class="v">${a.dynamic}</div></div>
      </div>
      ${merged.length?`<div class="note">${merged.length} IDs appeared more than once with identical geometry and were counted once each: <b>${merged.map(m=>esc(m[0])).join('</b>, <b>')}</b>. Left separate, their dwell would have been counted twice over.</div>`:''}
      ${(a.sections||[]).length<2?'<div class="note warn">Fewer than two sections in this key — section gating will not do much.</div>':''}
    </div>`;
  }
}

/* run */
function cfg(){
  return {
    gaze:S.files.gaze, aoi:S.files.aoi,
    clicks:($('#embedded').checked?null:S.files.clicks||null),
    embedded:$('#embedded').checked,
    participant:'1',
    margin:$('#margin').value||0,
    primary:$('#primary').value,
    out:$('#outdir').value||null,
    clean:{sensor:$('#f-sensor').checked,calibration:$('#f-calib').checked,
           stimulus:$('#f-stim').checked,validity:$('#f-valid').checked,
           both_eyes:$('#f-both').checked,movement:$('#f-move').checked,
           bounds:$('#f-bounds').checked,trim_pre_task:$('#f-pretask').checked,
           min_fix:$('#minfix').value||null,max_fix:$('#maxfix').value||null},
    sections:{start:$('#secstart').value,advance:$('#secadv').value}
  };
}

/* ---- feature catalogue ---- */
const CORE=['fix_duration_mean','fix_duration_median','fix_count_total','fix_rate',
  'fix_short_66_150','fix_medium_300_500','fix_long_1000','aoi_dwell_time','aoi_fix_count',
  'aoi_dwell_pct','aoi_ttff','aoi_revisits','scanpath_collapsed','repetitive_aoi_patterns',
  'transition_matrix','transition_entropy','response_time','last_aoi_before_click',
  'unviewed_options','correct_vs_incorrect_dwell','click_revision','whitespace_pct'];
let CAT=null;

async function loadCatalogue(){
  if(CAT) return;
  CAT=await fetch('/api/catalogue').then(r=>r.json());
  const su=CAT.summary;
  $('#cat-summary').innerHTML=`<div class="readout">
    <div><div class="k">Features</div><div class="v">${su.features}</div></div>
    <div><div class="k">Computable here</div><div class="v">${su.by_status.ready||0}</div></div>
    <div><div class="k">Papers</div><div class="v">${su.papers}</div></div>
    <div><div class="k">Papers disagree on</div><div class="v">${su.contested}</div></div>
  </div>
  <div class="note">Where papers disagree, both readings are kept and attributed. A long fixation is read as deeper processing by one study and as confusion or overload by another — the number alone does not decide between them.</div>`;

  const why={rate:'Needs a faster tracker',external:'Needs data from outside the tracker',cohort:'Needs several participants'};
  $('#catalogue').innerHTML=CAT.groups.map((g,gi)=>{
    const ready=g.items.filter(i=>i.status==='ready').length;
    return `<details class="fgroup"${gi<2?' open':''}>
      <summary>${esc(g.title)}<span class="cnt">${ready} of ${g.items.length} computable</span></summary>
      ${g.items.map(f=>{
        const dis=f.status!=='ready';
        return `<label class="frow2 ${dis?'off':''}">
          <input type="checkbox" class="fchk" value="${f.id}" ${dis?'disabled':''}>
          <span class="body">
            <span class="nm">${esc(f.name)}
              ${f.contested?'<span class="pill con">papers disagree</span>':''}
              ${dis?`<span class="pill dis">${esc(why[f.status]||f.status)}</span>`:''}
              <span class="pill">${f.papers.join(' ')}</span></span>
            <span class="how">${esc(f.how)}</span>
            ${f.needs?`<span class="how" style="color:var(--warn)">${esc(f.needs)}</span>`:''}
            ${f.readings.length?`<details class="reads"><summary>What the papers claim it means</summary>
              <ul>${f.readings.map(r=>`<li><b>${r.paper}</b> ${esc(r.claim)}</li>`).join('')}</ul></details>`:''}
          </span></label>`;}).join('')}
    </details>`;}).join('');

  $$('.fchk').forEach(c=>c.onchange=countSel);
  setSel(CORE); 
}
function setSel(list){ $$('.fchk').forEach(c=>c.checked=list.includes(c.value)); countSel(); }
function countSel(){
  const n=$$('.fchk:checked').length;
  $('#sel-count').textContent=`${n} selected`;
  $('#btn-run').disabled=n===0;
}
$('#sel-ready').onclick=()=>{ $$('.fchk').forEach(c=>c.checked=!c.disabled); countSel(); };
$('#sel-core').onclick=()=>setSel(CORE);
$('#sel-none').onclick=()=>setSel([]);

const origGo=go;
go=function(i){ origGo(i); if(i===3) loadCatalogue(); };

/* ---- progress ---- */
let pollTimer=null;
function progStart(job){
  $('#prog').innerHTML=`<div class="prog on"><div class="stage"><span id="pstage">Starting</span><span class="pct" id="ppct">0%</span></div>
    <div class="ptrack"><i id="pbar"></i></div><div class="plog" id="plog"></div></div>`;
  const seen=new Set();
  pollTimer=setInterval(async()=>{
    try{
      const p=await fetch('/api/progress?job='+job).then(r=>r.json());
      $('#pstage').textContent=p.stage;
      $('#ppct').textContent=Math.round((p.frac||0)*100)+'%';
      $('#pbar').style.width=((p.frac||0)*100)+'%';
      if(p.stage&&!seen.has(p.stage)&&p.stage!=='Done'){
        seen.add(p.stage);
        const l=$('#plog'); l.insertAdjacentHTML('beforeend',`<div>${esc(p.stage)}</div>`); l.scrollTop=l.scrollHeight;
      }
    }catch(e){}
  },250);
}
function progStop(){ if(pollTimer){clearInterval(pollTimer);pollTimer=null;} }

$('#btn-run').onclick=async()=>{
  $('#err2').innerHTML='';
  const job='j'+Date.now();
  const body=Object.assign(cfg(),{job:job,features:$$('.fchk:checked').map(c=>c.value)});
  progStart(job);
  try{
    const r=await fetch('/api/run',{method:'POST',body:JSON.stringify(body)}).then(r=>r.json());
    if(!r.ok) throw new Error(r.error||'unknown');
    $('#pstage').textContent='Done'; $('#ppct').textContent='100%'; $('#pbar').style.width='100%';
    renderResults(r.report,r.out_dir); unlock(4); go(4);
  }catch(e){ $('#err2').innerHTML=`<div class="note bad">The run stopped. ${esc(String(e.message).split('\n')[0])}</div>`; }
  finally{ progStop(); }
};

$('#btn-batch').onclick=async()=>{
  $('#busyB').classList.add('on');
  try{
    const b=Object.assign(cfg(),{gaze_dir:S.files.gaze_dir,click_dir:S.files.click_dir||null,id_pattern:$('#idpat').value});
    const r=await fetch('/api/batch',{method:'POST',body:JSON.stringify(b)}).then(r=>r.json());
    if(!r.ok) throw new Error(r.error||'unknown');
    renderBatch(r); unlock(4); go(4);
  }catch(e){ alert('Batch failed: '+e.message); }
  finally{ $('#busyB').classList.remove('on'); }
};

/* the cascade */
function cascade(steps,raw){
  let h=`<div class="cascade"><div class="cstep head"><span class="cname">recorded</span><div class="cbar"><i style="width:100%"></i></div><span class="cnum"><b>${fmt(raw)}</b></span></div>`;
  for(const [name,removed,remaining] of steps){
    const pct=(remaining/raw*100).toFixed(1);
    h+=`<div class="cstep"><span class="cname">${esc(name)}</span>
      <div class="cbar"><i style="width:${pct}%"></i></div>
      <span class="cnum"><b>${fmt(remaining)}</b> ${removed?`<s>−${fmt(removed)}</s>`:''}</span></div>`;
  }
  h+=`</div><div class="legend">
    <span><i class="swatch" style="background:var(--keep)"></i>kept</span>
    <span><i class="swatch" style="background:var(--drop-soft)"></i>removed, with a reason</span></div>`;
  return h;
}

function renderResults(rep,out){
  const h=rep.hits, thin=(rep.coverage||[]).filter(c=>c.coverage_pct!=null&&c.coverage_pct<50);
  $('#res-lede').textContent=`Participant ${rep.participant} — ${rep.gaze_file}`;
  let s='';

  s+=`<div class="card"><h3>What survived cleaning</h3>
    <p class="sub">Every step is reversible: removed rows keep a reason in the output file.</p>
    ${cascade(rep.cleaning_steps,rep.raw_rows)}</div>`;

  s+=`<div class="readout" style="margin-bottom:16px">
    <div><div class="k">Retained</div><div class="v">${rep.retained_pct.toFixed(1)}<small>%</small></div></div>
    <div><div class="k">Fixations</div><div class="v">${fmt(rep.fixations)}</div></div>
    <div><div class="k">Clicks</div><div class="v">${rep.clicks}</div></div>
    <div><div class="k">Gaze in an AOI</div><div class="v">${h.pct_any}<small>%</small></div></div>
    <div><div class="k">Max overlap</div><div class="v">${h.max_simultaneous}</div></div>
  </div>`;

  if(h.max_simultaneous>2) s+=`<div class="note warn">A single gaze point landed in <b>${h.max_simultaneous}</b> AOIs at once. That usually means section boundaries were not detected, so AOIs from different sections are all being tested at the same time. Check the section markers in step three.</div>`;

  if(rep.sections&&Object.keys(rep.sections).length){
    s+=`<div class="card"><h3>Sections</h3><p class="sub">Read from the click labels — no manual entry.</p>
      <table><thead><tr><th>Section</th><th class="num">From</th><th class="num">To</th><th class="num">Length</th></tr></thead><tbody>`;
    for(const [k,v] of Object.entries(rep.sections)){
      const end=v[1], len=end==null?null:(end-v[0])/1000;
      s+=`<tr><td class="mono">${esc(k)}</td><td class="num">${(v[0]/1000).toFixed(1)}s</td><td class="num">${end==null?'end':(end/1000).toFixed(1)+'s'}</td><td class="num">${len==null?'—':len.toFixed(1)+'s'}</td></tr>`;
    }
    s+='</tbody></table></div>';
  } else {
    s+=`<div class="note warn">No sections were detected, so every AOI was tested at every moment. If your task has sections, set the markers in step three.</div>`;
  }

  if(thin.length) s+=`<div class="card"><h3>Clicks with thin gaze behind them</h3>
    <p class="sub">These decisions have little recorded looking in the seconds before them, so they cannot support claims about what preceded the choice.</p>
    <table><thead><tr><th>Click</th><th>Label</th><th class="num">Coverage</th></tr></thead><tbody>
    ${thin.map(c=>`<tr><td class="mono">${c.click_index}</td><td>${esc(c.label)}</td><td class="num" style="color:var(--warn)">${c.coverage_pct}%</td></tr>`).join('')}
    </tbody></table></div>`;

  const top=Object.entries(rep.aoi_dwell_samples||{}).filter(e=>e[0]&&e[0]!=='None').slice(0,14);
  if(top.length){
    const max=top[0][1];
    s+=`<div class="card"><h3>Most looked-at areas</h3><p class="sub">Sample counts after overlap was resolved.</p>
      <table><thead><tr><th>AOI</th><th class="num">Samples</th><th style="width:36%"></th></tr></thead><tbody>
      ${top.map(([k,v])=>`<tr><td class="mono">${esc(k)}</td><td class="num">${fmt(v)}</td>
        <td><div class="cbar" style="height:8px"><i style="width:${v/max*100}%"></i></div></td></tr>`).join('')}
      </tbody></table></div>`;
  }

  if(rep.features) s+=renderFeatures(rep.features,rep.features_skipped||{});

  s+=`<div class="card"><h3>For your methods section</h3><p class="sub">Generated from what actually happened in this run.</p>
    <div style="background:#f6f8fa;border:1px solid var(--line-2);border-radius:7px;padding:14px;font-size:13px" id="methods">${esc(rep.methods_paragraph)}</div>
    <div class="row" style="margin-top:12px"><button id="copy">Copy text</button>
    <button class="ghost" onclick="fetch('/api/open-folder?path=${encodeURIComponent(out)}')">Open output folder</button></div>
    <p class="sub" style="margin-top:12px">Written to <span class="mono">${esc(out)}</span></p></div>`;

  $('#results').innerHTML=s;
  const cb=$('#copy'); if(cb) cb.onclick=()=>{navigator.clipboard.writeText(rep.methods_paragraph);cb.textContent='Copied';setTimeout(()=>cb.textContent='Copy text',1600);};
}

function findFeature(id){
  if(!CAT) return null;
  for(const g of CAT.groups){ const f=g.items.find(x=>x.id===id); if(f) return f; }
  return null;
}
function fmtVal(v){
  if(v==null) return '—';
  if(typeof v==='number') return Number.isInteger(v)?v.toLocaleString():v.toFixed(2);
  if(typeof v==='object'&&v.count!=null) return `${v.count} (${v.pct}%)`;
  return String(v);
}
function readingsBlock(id){
  const f=findFeature(id); if(!f||!f.readings.length) return '';
  return `<details class="reads"><summary>What the papers claim ${f.contested?'— and they disagree':''}</summary>
    <ul>${f.readings.map(r=>`<li><b>${r.paper}</b> ${esc(r.claim)}</li>`).join('')}</ul></details>`;
}

function renderFeatures(F,skipped){
  let s='';
  const scalars=Object.entries(F).filter(([k,v])=>
    !k.startsWith('_')&&!['aoi_table','episodes','transition_matrix','scanpath_string',
    'scanpath_collapsed','repetitive_aoi_patterns','saccade_amplitude'].includes(k));

  if(scalars.length){
    s+=`<div class="card"><h3>Measured features</h3>
      <p class="sub">Every value below is arithmetic. What it means is a separate question, and the papers are cited on each row.</p>
      <table><thead><tr><th>Feature</th><th class="num">Value</th><th>Papers</th></tr></thead><tbody>`;
    for(const [k,v] of scalars){
      const f=findFeature(k);
      s+=`<tr><td>${esc(f?f.name:k)}${readingsBlock(k)}</td>
        <td class="num">${fmtVal(v)}</td>
        <td class="mono" style="font-size:11px">${f?f.papers.join(' '):''}</td></tr>`;
    }
    s+='</tbody></table>';
    if(F._blink_note) s+=`<div class="note">${esc(F._blink_note)}</div>`;
    s+='</div>';
  }

  if(F.saccade_amplitude){
    const a=F.saccade_amplitude;
    s+=`<div class="card"><h3>Saccade amplitude</h3>
      <p class="sub">Measured in degrees of visual angle using the tracker's own eye-position data, so the viewing distance is the real one rather than an assumption.</p>
      <div class="readout">
        <div><div class="k">Mean</div><div class="v">${a.mean_deg}<small>°</small></div></div>
        <div><div class="k">Median</div><div class="v">${a.median_deg}<small>°</small></div></div>
        <div><div class="k">Viewing distance</div><div class="v">${a.viewing_distance_mm}<small>mm</small></div></div>
      </div>${readingsBlock('saccade_amplitude')}</div>`;
  }

  if(F.aoi_table&&F.aoi_table.length){
    s+=`<div class="card"><h3>Per area of interest</h3>
      <table><thead><tr><th>AOI</th><th>Role</th><th class="num">Dwell</th><th class="num">Share</th>
      <th class="num">Fixations</th><th class="num">Visits</th><th class="num">First seen</th></tr></thead><tbody>
      ${F.aoi_table.slice(0,25).map(r=>`<tr><td class="mono">${esc(r.aoi)}</td><td>${esc(r.role||'')}</td>
        <td class="num">${(r.dwell_ms/1000).toFixed(2)}s</td><td class="num">${r.dwell_pct??'—'}%</td>
        <td class="num">${r.fix_count}</td><td class="num">${r.visits}</td>
        <td class="num">${(r.ttff_ms/1000).toFixed(1)}s</td></tr>`).join('')}
      </tbody></table>${readingsBlock('aoi_dwell_time')}</div>`;
  }

  if(F.scanpath_collapsed){
    s+=`<div class="card"><h3>Scanpath</h3><p class="sub">Areas visited in order, with immediate repeats collapsed.</p>
      <div class="mono" style="background:#f6f8fa;border:1px solid var(--line-2);border-radius:7px;padding:12px;font-size:11.5px;line-height:1.9;word-break:break-word">${esc(F.scanpath_collapsed)}</div>`;
    const rp=F.repetitive_aoi_patterns||{};
    if(Object.keys(rp).length) s+=`<p class="sub" style="margin-top:12px">Repeated patterns: ${Object.entries(rp).slice(0,8).map(([k,v])=>`<span class="mono">${esc(k)}</span> ×${v}`).join(' · ')}</p>${readingsBlock('repetitive_aoi_patterns')}`;
    s+='</div>';
  }

  if(F.episodes&&F.episodes.length){
    s+=`<div class="card"><h3>Decision episodes</h3>
      <p class="sub">One per click: the gaze that preceded that decision. Description only — no judgement about what it means.</p>`;
    for(const e of F.episodes){
      const dw=Object.entries(e.dwell_by_aoi||{}).slice(0,6);
      s+=`<details class="fgroup" style="margin-bottom:7px"><summary>${esc(e.label)} at ${(e.window_ms[1]/1000).toFixed(1)}s
        <span class="cnt">${e.n_fixations} fixations · ${(e.response_time_ms/1000).toFixed(1)}s window</span></summary>
        <div style="padding:12px 15px">
          <div class="mono" style="font-size:11.5px;margin-bottom:9px">${e.visits.length?e.visits.map(v=>`${esc(v.aoi)} ${(v.dur_ms/1000).toFixed(2)}s`).join('  →  '):'no gaze recorded in this window'}</div>
          ${dw.length?`<table><thead><tr><th>AOI</th><th class="num">Dwell</th></tr></thead><tbody>
            ${dw.map(([k,v])=>`<tr><td class="mono">${esc(k)}</td><td class="num">${(v/1000).toFixed(2)}s</td></tr>`).join('')}</tbody></table>`:''}
          ${e.dwell_by_role?`<p class="sub" style="margin-top:10px">By role: ${Object.entries(e.dwell_by_role).map(([k,v])=>`${esc(k)} ${(v/1000).toFixed(2)}s`).join(' · ')}</p>`:''}
          ${e.last_aoi_before_click?`<p class="sub">Last area fixated before the click: <span class="mono">${esc(e.last_aoi_before_click)}</span></p>`:''}
        </div></details>`;
    }
    s+='</div>';
  }

  const sk=Object.entries(skipped);
  if(sk.length) s+=`<div class="card"><h3>Not computed</h3>
    <table><tbody>${sk.map(([k,v])=>{const f=findFeature(k);
      return `<tr><td>${esc(f?f.name:k)}</td><td style="color:var(--ink-2)">${esc(v)}</td></tr>`;}).join('')}</tbody></table></div>`;
  return s;
}

function renderBatch(r){
  $('#res-lede').textContent=`${r.processed} participants processed, ${r.failed} failed`;
  let s='';
  const iss=Object.entries(r.issues||{}).filter(([k,v])=>v&&v.length);
  if(iss.length) s+=`<div class="note warn">${iss.map(([k,v])=>`<b>${esc(k.replace(/_/g,' '))}</b>: ${v.map(esc).join(', ')}`).join('<br>')}</div>`;
  s+=`<div class="card"><h3>Participants</h3><table><thead><tr><th>ID</th><th class="num">Retained</th><th class="num">Fixations</th><th class="num">Clicks</th><th class="num">Sections</th><th class="num">Max overlap</th></tr></thead><tbody>`;
  for(const rep of r.reports){
    if(rep.error){ s+=`<tr><td class="mono">${esc(rep.participant)}</td><td colspan="5" style="color:var(--bad)">${esc(rep.error)}</td></tr>`; continue; }
    s+=`<tr><td class="mono">${esc(rep.participant)}</td><td class="num">${rep.retained_pct.toFixed(1)}%</td>
      <td class="num">${fmt(rep.fixations)}</td><td class="num">${rep.clicks}</td>
      <td class="num">${Object.keys(rep.sections||{}).length}</td>
      <td class="num">${rep.hits.max_simultaneous}</td></tr>`;
  }
  s+=`</tbody></table></div>
    <div class="card"><h3>Files</h3><p class="sub">Written to <span class="mono">${esc(r.out_dir)}</span></p>
    <button onclick="fetch('/api/open-folder?path=${encodeURIComponent(r.out_dir)}')">Open output folder</button></div>`;
  $('#results').innerHTML=s;
}
</script>
</body>
</html>"""


# ================================================================== main ====

def main() -> int:
    if sys.version_info < (3, 10):
        print(f"\n  This needs Python 3.10 or newer. You have "
              f"{sys.version_info.major}.{sys.version_info.minor}.")
        print("  Get a current version from python.org/downloads\n")
        return 1

    port = _free_port()
    url = f"http://127.0.0.1:{port}/"
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)

    print("\n  AOI Analyzer")
    print(f"  running at {url}")
    print("  press Ctrl-C to stop\n")

    threading.Timer(0.7, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("  stopped\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
