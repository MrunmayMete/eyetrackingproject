# AOI Analyzer

Eye-gaze area-of-interest analysis with clickstream integration.

---

## 1. Install

Needs Python 3.10 or newer.

```bash
cd aoi_analyzer
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`openpyxl` is only needed if your exports are Excel files. FastAPI and Uvicorn
power the local browser interface.

## 2. Local browser app

Double-click `Start AOI Analyzer.bat` on Windows or `start-aoi-analyzer.command`
on macOS/Linux. The app starts a server bound to `127.0.0.1` and opens the UI
in your browser. Keep the terminal window open while using it.

To start it from a terminal:

```bash
python web_server.py
```

The React interface is built into `frontend/dist` and served by the Python
app. Node.js is only needed by developers rebuilding the interface:

```bash
cd frontend
npm install
npm run build
```

Files are selected and processed locally; they are not uploaded to a remote
service. The command-line interface remains available through `run.py`.

The welcome screen offers **Analyze data** and a **Testing profile**. The
Testing profile runs health checks as you manually inspect and process your
own files. Checks identify the relevant component and distinguish likely input
problems from app/output failures; warnings do not automatically mean a code
defect.

Optional command-line check:

```bash
python run.py --help
```

---

## 3. Look before you leap

`inspect` reads your files and shows what it found. It processes nothing and
writes nothing, so it is always safe to run first.

```bash
python run.py inspect "Recording2.csv" \
    --clicks "clickstream_record_2.csv" \
    --aoi "AOI_Analysis_key.csv"
```

You get the detected timestamp unit, sampling rate, screen size, and the full
column mapping. **Read the mapping before going further.** Anything marked
`<-- AMBIGUOUS` had two near-equal candidates and is worth checking by eye.

---

## 4. One participant

```bash
python run.py single "Recording2.csv" "AOI_Analysis_key.csv" \
    --clicks "clickstream_record_2.csv" \
    --participant 2 \
    --out results/
```

Prints the cleaning summary, inferred section boundaries, AOI hit counts and
any coverage warnings. Writes `events_2.csv`, `clicks_2.csv` and
`report_2.json` into `results/`.

No separate clickstream file? Use the mouse events already inside the Tobii
export — same clock, no synchronisation needed:

```bash
python run.py single "Recording2.csv" "AOI_Analysis_key.csv" --embedded-clicks
```

---

## 5. A whole cohort

```bash
python run.py batch gaze_folder/ "AOI_Analysis_key.csv" \
    --click-dir clickstream_folder/ \
    --out results/
```

Participants are paired by an ID **parsed out of the filename**, not by sorting
two folder listings side by side. Sorted pairing breaks silently at ten
participants, because `Recording10` sorts before `Recording2` and everyone
after that point gets analysed against someone else's clicks.

The default pattern `(\d+)` takes the first run of digits. If your names need
something else:

```bash
--id-pattern "P(\d+)_session"
```

Outputs: `events_<id>.csv` per participant, `all_participants_events.csv`
combined, and `batch_summary.txt` covering the whole run.

---

## 6. Section boundaries

Sections are read from the click labels — the participant advances the task by
clicking, so those clicks *are* the boundaries. Defaults match `Initialize` and
`Next Section`. If your logger words them differently:

```bash
--section-start "start[_ ]task" --section-advance "continue|proceed"
```

This matters more than it looks. AOIs in different sections sit at the same
screen coordinates, so **without section boundaries a single gaze point
registers on up to eight AOIs at once.** With them, the maximum drops to two —
and that two is the legitimate question-contains-option nesting, which
`--primary` resolves.

---

## 7. Options worth knowing

| Flag | Effect |
|---|---|
| `--margin N` | Expand every AOI by N px to absorb tracker spatial error |
| `--primary smallest` | When AOIs nest, the smallest wins (default) — an option beats its question box |
| `--both-eyes` | Require both eyes valid; default accepts either |
| `--no-bounds-check` | Keep gaze recorded outside the screen rectangle |
| `--keep-pre-task` | Keep gaze from before the first click |
| `--participants 2 3 7` | Process only these IDs |

---

## 8. Reading the output

`events_<id>.csv`, one row per retained gaze sample:

| Column | Meaning |
|---|---|
| `t_ms` | Time from recording start |
| `gaze_x`, `gaze_y` | Screen coordinates |
| `movement_type` | Fixation or Saccade |
| `movement_index` | Fixation ID — group by this for fixation-level analysis |
| `primary_aoi` | The resolved AOI, or blank |
| `n_aoi` | How many AOIs contained this point |
| `active_click_label` | The most recent preceding click |
| `active_section` | Inferred section |
| `t_since_click_ms` | How far into the current episode |

**Check the coverage warnings.** A click with little gaze behind it cannot
support any claim about what preceded that decision. On the sample recording
the first two clicks have zero coverage because calibration was still running.

---

## 9. Using it as a library

```python
from core.ingest import load_gaze
from core.clean import clean, CleanConfig
from core.aoi import load_aoi_key
from core.hits import detect_hits, resolve_primary
from core.clicks import load_clicks, sync_wall_clock, infer_sections

gaze    = load_gaze("Recording2.csv")
cleaned = clean(gaze, CleanConfig(require_both_eyes=False))
aois    = load_aoi_key("AOI_Analysis_key.csv")

clicks  = load_clicks("clickstream_record_2.csv")
synced  = sync_wall_clock(gaze, clicks)
sections, bounds = infer_sections(synced.clicks)

s    = cleaned.samples
hits = detect_hits(s["gaze_x"], s["gaze_y"], aois,
                   t_ms=s["t_ms"], sections=bounds)
primary = resolve_primary(hits, aois)

print(cleaned.methods_paragraph())
```

Nothing in `core/` imports any UI, so it stays usable from a notebook, a
script, or the local browser app.

---

## 10. Notes

**Nothing is deleted.** `cleaned.df` keeps every original row with a `retained`
flag and a `drop_reason`, so you can always ask what was removed and why.
`cleaned.samples` is the filtered view.

**Timestamp units are inferred, not assumed.** Tobii's "Recording timestamp"
is microseconds despite the name; reading it as milliseconds inflates every
duration a thousandfold.

**AOI files.** Both the flat key CSV and Tobii's native `.aois` export are
supported. The `.aois` path keeps all vertices and all keyframes, so polygons
stay polygons and moving AOIs stay moving.

---
## 11. Features from the literature

Step four offers 56 measures drawn from nine published studies. Each shows how
it is computed and what the papers claim it means.

**The two are kept apart on purpose.** How a feature is computed is arithmetic.
What it means is contested — and on 18 of these features the papers disagree
with each other. A long fixation is read as deeper processing by one study and
as confusion, overload or boredom by another. The tool reports the number, then
shows every attributed reading, rather than picking one and presenting it as
the finding.

Features are marked when your data can't support them:

| Mark | Meaning |
|---|---|
| Needs a faster tracker | Microsaccades, saccade velocity, pupil fluctuation indices need roughly 250 Hz |
| Needs data from outside the tracker | Test scores, stimulus onset markers, reading-line geometry |
| Needs several participants | Gaze synchrony, MultiMatch, inter-subject correlation |

42 of the 56 are computable from a single Tobii recording, including pupil
diameter, a blink proxy from tracking loss, and saccade amplitude in true
degrees of visual angle (using the tracker's own eye-position data rather than
an assumed viewing distance).

Decision episodes are described, never judged: which areas were looked at, in
what order, for how long, and what was fixated last before each click. No
thresholds, no clustering, no adjectives.
