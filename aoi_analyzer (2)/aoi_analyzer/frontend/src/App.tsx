import { useEffect, useMemo, useState, type ReactNode } from "react";

type FileKey = "gaze" | "aoi" | "clicks" | "gaze_dir" | "click_dir";
type FileSelections = Partial<Record<FileKey, string>>;
type BrowseEntry = { name: string; path: string; size?: number };
type BrowseResult = {
  path: string;
  parent: string | null;
  dirs: BrowseEntry[];
  files: BrowseEntry[];
  error?: string;
};
type Inspection = {
  gaze: {
    report: {
      rows: number;
      source_columns: number;
      sample_hz: number | null;
      duration_s: number;
      screen: number[] | null;
      time_unit: string;
      time_confidence: string;
      time_reason: string;
    };
    columns: string[];
    chosen: Record<string, string | null>;
    ambiguous: string[];
    missing: string[];
  };
  clicks?: {
    report: { events: number; time_kind: string };
    chosen: Record<string, string | null>;
    labels: string[];
  };
  aoi?: {
    count: number;
    sections: string[];
    rectangles: number;
    polygons: number;
    dynamic: number;
    merged_ids?: Record<string, unknown>;
  };
  health_checks: HealthCheck[];
};
type Feature = {
  id: string;
  name: string;
  construct: string;
  how: string;
  status: string;
  needs: string | null;
  contested: boolean;
  papers: string[];
  readings: { paper: string; claim: string }[];
};
type Catalogue = {
  papers: unknown[];
  groups: { key: string; title: string; items: Feature[] }[];
  summary: {
    features: number;
    papers: number;
    contested: number;
    by_status: Record<string, number>;
  };
};
type Report = {
  participant: string;
  gaze_file: string;
  raw_rows: number;
  retained_pct: number;
  fixations: number;
  clicks: number;
  hits: {
    pct_any: number;
    max_simultaneous: number;
    in_any_aoi: number;
  };
  sections: Record<string, [number, number | null]>;
  coverage: { click_index: number; label: string; coverage_pct: number | null }[];
  aoi_dwell_samples: Record<string, number>;
  cleaning_steps: [string, number, number][];
  methods_paragraph: string;
  features?: FeatureValues;
  features_skipped?: Record<string, string>;
  error?: string;
};
type BatchResponse = {
  processed: number;
  failed: number;
  issues: Record<string, string[]>;
  reports: Report[];
  out_dir: string;
  health_checks: HealthCheck[];
};
type HealthCheck = {
  id: string;
  title: string;
  component: string;
  status: "running" | "passed" | "warning" | "failed" | "skipped";
  detail: string;
  category: string;
  recommendation?: string;
};
type AoiFeatureRow = {
  aoi: string;
  role?: string;
  dwell_ms: number;
  dwell_pct: number | null;
  fix_count: number;
  visits: number;
  ttff_ms: number;
};
type EpisodeVisit = { aoi: string; dur_ms: number };
type DecisionEpisode = {
  label: string;
  window_ms: [number, number];
  n_fixations: number;
  response_time_ms: number;
  visits: EpisodeVisit[];
  dwell_by_aoi: Record<string, number>;
  dwell_by_role?: Record<string, number>;
  last_aoi_before_click?: string;
};
type FeatureValues = Record<string, unknown> & {
  aoi_table?: AoiFeatureRow[];
  episodes?: DecisionEpisode[];
  saccade_amplitude?: { mean_deg: number; median_deg: number; viewing_distance_mm: number };
  scanpath_collapsed?: string;
  repetitive_aoi_patterns?: Record<string, number>;
  _blink_note?: string;
};
type Progress = { stage: string; frac: number; done: boolean };
type Settings = {
  sensor: boolean;
  calibration: boolean;
  stimulus: boolean;
  validity: boolean;
  bothEyes: boolean;
  movement: boolean;
  bounds: boolean;
  trimPreTask: boolean;
  minFix: string;
  maxFix: string;
  start: string;
  advance: string;
  margin: string;
  primary: string;
  out: string;
};

const STEPS = ["Choose files", "Review data", "Configure", "Features", "Results"];
const CORE_FEATURES = [
  "fix_duration_mean", "fix_duration_median", "fix_count_total", "fix_rate",
  "fix_short_66_150", "fix_medium_300_500", "fix_long_1000", "aoi_dwell_time",
  "aoi_fix_count", "aoi_dwell_pct", "aoi_ttff", "aoi_revisits",
  "scanpath_collapsed", "repetitive_aoi_patterns", "transition_matrix",
  "transition_entropy", "response_time", "last_aoi_before_click",
  "unviewed_options", "correct_vs_incorrect_dwell", "click_revision",
  "whitespace_pct",
];
const INITIAL_SETTINGS: Settings = {
  sensor: true,
  calibration: true,
  stimulus: true,
  validity: true,
  bothEyes: false,
  movement: true,
  bounds: true,
  trimPreTask: true,
  minFix: "",
  maxFix: "",
  start: "initiali[sz]e",
  advance: "next\\s*section",
  margin: "0",
  primary: "smallest",
  out: "aoi_output",
};
const FILE_LABELS: Record<FileKey, string> = {
  gaze: "Gaze recording",
  aoi: "AOI key",
  clicks: "Clickstream (optional)",
  gaze_dir: "Gaze folder",
  click_dir: "Click folder (optional)",
};

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    ...init,
    headers: {
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...init?.headers,
    },
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof data.detail === "string" ? data.detail : response.statusText;
    throw new Error(detail || "Request failed.");
  }
  return data as T;
}

function formatNumber(value: number | null | undefined): string {
  return value == null ? "—" : value.toLocaleString();
}

function formatSize(bytes: number): string {
  return `${(bytes / 1048576).toFixed(1)} MB`;
}

function App() {
  const [started, setStarted] = useState(false);
  const [testingProfile, setTestingProfile] = useState(false);
  const [healthChecks, setHealthChecks] = useState<HealthCheck[]>([]);
  const [files, setFiles] = useState<FileSelections>({});
  const [folderMode, setFolderMode] = useState(false);
  const [idPattern, setIdPattern] = useState("(\\d+)");
  const [embedded, setEmbedded] = useState(false);
  const [inspection, setInspection] = useState<Inspection | null>(null);
  const [settings, setSettings] = useState(INITIAL_SETTINGS);
  const [step, setStep] = useState(0);
  const [unlocked, setUnlocked] = useState(0);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [picker, setPicker] = useState<{ key: FileKey; kind: string; directory: boolean; path: string } | null>(null);
  const [listing, setListing] = useState<BrowseResult | null>(null);
  const [pickerError, setPickerError] = useState("");
  const [manualPath, setManualPath] = useState("");
  const [catalogue, setCatalogue] = useState<Catalogue | null>(null);
  const [selectedFeatures, setSelectedFeatures] = useState<string[]>(CORE_FEATURES);
  const [jobId, setJobId] = useState("");
  const [progress, setProgress] = useState<Progress | null>(null);
  const [report, setReport] = useState<Report | null>(null);
  const [outputDir, setOutputDir] = useState("aoi_output");
  const [batchResult, setBatchResult] = useState<BatchResponse | null>(null);

  useEffect(() => {
    if (!picker) return;
    let active = true;
    setPickerError("");
    request<BrowseResult>(
      `/api/browse?path=${encodeURIComponent(picker.path)}&kind=${encodeURIComponent(picker.kind)}`,
    )
      .then((result) => {
        if (active) {
          setListing(result);
        }
      })
      .catch((cause: Error) => {
        if (active) setPickerError(cause.message);
      });
    return () => {
      active = false;
    };
  }, [picker]);

  useEffect(() => {
    if (!jobId) return;
    let active = true;
    const timer = window.setInterval(() => {
      request<Progress>(`/api/progress?job=${encodeURIComponent(jobId)}`)
        .then((result) => {
          if (active) setProgress(result);
        })
        .catch(() => undefined);
    }, 350);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [jobId]);

  useEffect(() => {
    if (step !== 3 || catalogue) return;
    request<Catalogue>("/api/catalogue")
      .then(setCatalogue)
      .catch((cause: Error) => setError(`Could not load the feature list: ${cause.message}`));
  }, [step, catalogue]);

  const readyFeatures = useMemo(
    () => catalogue?.groups.flatMap((group) => group.items.filter((item) => item.status === "ready").map((item) => item.id)) ?? [],
    [catalogue],
  );

  function chooseFile(key: FileKey, path: string) {
    setFiles((current) => ({ ...current, [key]: path }));
    setPicker(null);
    setListing(null);
    setPickerError("");
  }

  function openPicker(key: FileKey, kind: string, directory = false) {
    const path = files[key] ?? "";
    setManualPath(path);
    setPicker({ key, kind, directory, path });
    setListing(null);
    setPickerError("");
  }

  function updateSetting<K extends keyof Settings>(key: K, value: Settings[K]) {
    setSettings((current) => ({ ...current, [key]: value }));
  }

  function goTo(next: number) {
    if (next > unlocked) return;
    setStep(next);
    setError("");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function mergeHealthChecks(incoming: HealthCheck[]) {
    setHealthChecks((current) => {
      const merged = new Map(current.map((check) => [check.id, check]));
      incoming.forEach((check) => merged.set(check.id, check));
      return [...merged.values()];
    });
  }

  function recordHealthFailure(id: string, title: string, fallbackComponent: string, detail: string) {
    const sourceFile = detail.match(/core[\\/](\w+)\.py/i)?.[1];
    mergeHealthChecks([{
      id,
      title,
      component: sourceFile ? `core.${sourceFile}` : fallbackComponent,
      status: "failed",
      detail: detail.split("\n")[0],
      category: "app_or_input",
      recommendation: "Check the selected data and settings; if they are valid, inspect the server traceback for this component.",
    }]);
  }

  async function inspect() {
    if (!files.gaze || !files.aoi) return;
    setBusy("inspect");
    setError("");
    if (testingProfile) mergeHealthChecks([{
      id: "api-inspect",
      title: "File inspection request",
      component: "FastAPI / inspection API",
      status: "running",
      detail: "Checking file access and parser responses…",
      category: "app",
    }]);
    try {
      const body: Record<string, string> = { gaze: files.gaze, aoi: files.aoi };
      if (files.clicks && !embedded) body.clicks = files.clicks;
      const result = await request<Inspection>("/api/inspect", {
        method: "POST",
        body: JSON.stringify(body),
      });
      setInspection(result);
      if (testingProfile) setHealthChecks(result.health_checks);
      setUnlocked((current) => Math.max(current, 3));
      setStep(1);
    } catch (cause) {
      const message = cause instanceof Error ? cause.message : "Could not read the selected files.";
      setError(message);
      if (testingProfile) recordHealthFailure("api-inspect", "File inspection request", "FastAPI / core.ingest", message);
    } finally {
      setBusy("");
    }
  }

  function buildConfig(): Record<string, unknown> {
    return {
      gaze: files.gaze,
      aoi: files.aoi,
      clicks: embedded ? null : files.clicks ?? null,
      embedded,
      participant: "1",
      margin: settings.margin || 0,
      primary: settings.primary,
      out: settings.out || null,
      clean: {
        sensor: settings.sensor,
        calibration: settings.calibration,
        stimulus: settings.stimulus,
        validity: settings.validity,
        both_eyes: settings.bothEyes,
        movement: settings.movement,
        bounds: settings.bounds,
        trim_pre_task: settings.trimPreTask,
        min_fix: settings.minFix || null,
        max_fix: settings.maxFix || null,
      },
      sections: { start: settings.start, advance: settings.advance },
    };
  }

  async function runSingle() {
    if (!files.gaze || !files.aoi || selectedFeatures.length === 0) return;
    const job = `j${Date.now()}${Math.random().toString(16).slice(2, 8)}`;
    setJobId(job);
    setProgress({ stage: "Starting analysis", frac: 0, done: false });
    setBusy("run");
    setError("");
    setReport(null);
    setBatchResult(null);
    if (testingProfile) mergeHealthChecks([{
      id: "analysis-returned",
      title: "Analysis pipeline completed",
      component: "core.batch.process_participant",
      status: "running",
      detail: "Running cleaning, click/section, and AOI checks…",
      category: "app",
    }]);
    try {
      const result = await request<{ ok: boolean; error?: string; report?: Report; out_dir: string; health_checks: HealthCheck[] }>("/api/run", {
        method: "POST",
        body: JSON.stringify({ ...buildConfig(), job, features: selectedFeatures }),
      });
      if (!result.ok || !result.report) throw new Error(result.error || "The analysis did not complete.");
      setReport(result.report);
      setOutputDir(result.out_dir);
      if (testingProfile) mergeHealthChecks(result.health_checks);
      setProgress({ stage: "Done", frac: 1, done: true });
      setUnlocked(4);
      setStep(4);
    } catch (cause) {
      const message = cause instanceof Error ? cause.message : "The analysis failed.";
      setError(message);
      if (testingProfile) recordHealthFailure("analysis-returned", "Analysis pipeline completed", "core.batch.process_participant", message);
    } finally {
      setBusy("");
      setJobId("");
    }
  }

  async function runBatch() {
    if (!files.gaze_dir) return;
    setBusy("batch");
    setError("");
    setReport(null);
    setBatchResult(null);
    if (testingProfile) mergeHealthChecks([{
      id: "batch-processing",
      title: "Cohort processing",
      component: "core.batch.run_batch",
      status: "running",
      detail: "Matching files and processing participants…",
      category: "app",
    }]);
    try {
      const result = await request<BatchResponse>("/api/batch", {
        method: "POST",
        body: JSON.stringify({
          ...buildConfig(),
          gaze_dir: files.gaze_dir,
          click_dir: files.click_dir ?? null,
          id_pattern: idPattern || "(\\d+)",
        }),
      });
      setBatchResult(result);
      setOutputDir(result.out_dir);
      if (testingProfile) mergeHealthChecks(result.health_checks);
      setUnlocked(4);
      setStep(4);
    } catch (cause) {
      const message = cause instanceof Error ? cause.message : "The batch failed.";
      setError(message);
      if (testingProfile) recordHealthFailure("batch-processing", "Cohort processing", "core.batch.run_batch", message);
    } finally {
      setBusy("");
    }
  }

  async function openOutputFolder(path: string) {
    try {
      await request(`/api/open-folder?path=${encodeURIComponent(path)}`);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not open the output folder.");
    }
  }

  function toggleFeature(id: string) {
    setSelectedFeatures((current) => current.includes(id)
      ? current.filter((value) => value !== id)
      : [...current, id]);
  }

  if (!started) {
    return (
      <div className="welcome-shell">
        <header className="welcome-top">
          <div className="welcome-brand"><span className="brand-mark">A</span><strong>AOI Analyzer</strong></div>
          <span className="privacy-chip"><span className="local-dot" /> LOCAL ONLY</span>
        </header>
        <main className="welcome-main">
          <PageHeading eyebrow="EYE-TRACKING WORKSPACE" title="Welcome to AOI Analyzer"
            subtitle="Analyze gaze, clicks, and areas of interest on this computer. Choose how you want to enter the app." />
          <div className="welcome-options">
            <article className="welcome-option">
              <span className="welcome-option-icon">↗</span>
              <span className="eyebrow">ANALYSIS WORKFLOW</span>
              <h2>Analyze data</h2>
              <p>Inspect a recording, choose cleaning and feature settings, then review participant or cohort results.</p>
              <button className="button primary" onClick={() => { setTestingProfile(false); setStarted(true); }}>
                Start analysis <span aria-hidden="true">→</span>
              </button>
            </article>
            <article className="welcome-option test-option">
              <span className="welcome-option-icon">✓</span>
              <span className="eyebrow">MANUAL TESTING</span>
              <h2>Testing profile</h2>
              <p>Use your own data through the same workflow and see live health checks for file reading, analysis components, and output files.</p>
              <button className="button primary" onClick={() => { setTestingProfile(true); setHealthChecks([]); setStarted(true); }}>
                Test app health <span aria-hidden="true">→</span>
              </button>
            </article>
          </div>
          <div className="welcome-privacy"><span className="local-dot" /><span><strong>Your recordings stay local.</strong> The app reads files on this device; this profile reports checks, not a separate benchmark.</span></div>
        </main>
      </div>
    );
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#" onClick={(event) => event.preventDefault()}>
          <span className="brand-mark">A</span>
          <span><strong>AOI Analyzer</strong><small>Eye-tracking workspace</small></span>
        </a>
        <div className="side-label">WORKFLOW</div>
        <nav className="step-list" aria-label="Analysis workflow">
          {STEPS.map((label, index) => (
            <button
              className={`step-link${step === index ? " active" : ""}${index > unlocked ? " locked" : ""}`}
              key={label}
              onClick={() => goTo(index)}
              disabled={index > unlocked}
              aria-current={step === index ? "step" : undefined}
            >
              <span className="step-num">{index < step ? "✓" : `0${index + 1}`}</span>
              <span>{label}</span>
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <span className="local-dot" />
          <div><strong>Running locally</strong><small>Your files stay on this device.</small></div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <span className="crumb">Workspace <span>/</span> {STEPS[step]}</span>
          <div className="topbar-right">
            {testingProfile && <span className="testing-chip">TEST PROFILE</span>}
            <button className="text-button home-button" onClick={() => { setStarted(false); setStep(0); }}>Welcome</button>
            <span className="privacy-chip"><span className="local-dot" /> LOCAL ONLY</span>
          </div>
        </header>
        <div className="content">
          {testingProfile && <HealthPanel checks={healthChecks} />}
          {step === 0 && (
            <section>
              <PageHeading eyebrow="START AN ANALYSIS" title="Bring your recordings together"
                subtitle="Choose your eye-tracking files. They are read from your computer and are never uploaded." />
              <div className="mode-tabs">
                <button className={!folderMode ? "selected" : ""} onClick={() => setFolderMode(false)}>Single participant</button>
                <button className={folderMode ? "selected" : ""} onClick={() => setFolderMode(true)}>Participant cohort</button>
              </div>
              {!folderMode ? (
                <div className="panel-card">
                  <div className="card-heading"><div><h2>Analysis files</h2><p>Choose the gaze recording and AOI key to begin.</p></div><span className="card-index">01</span></div>
                  <FileRow label="Gaze recording" value={files.gaze} onBrowse={() => openPicker("gaze", "gaze")} required />
                  <FileRow label="AOI key" value={files.aoi} onBrowse={() => openPicker("aoi", "aoi")} required />
                  <FileRow label="Clickstream" value={files.clicks} onBrowse={() => openPicker("clicks", "gaze")} optional />
                  <label className="check-row embedded-option">
                    <input type="checkbox" checked={embedded} onChange={(event) => setEmbedded(event.target.checked)} />
                    <span><strong>Use clicks embedded in the gaze file</strong><small>Tobii mouse events share the recording clock, so no sync file is needed.</small></span>
                  </label>
                  <div className="card-actions">
                    <span className="muted small">Supported gaze: CSV, TSV, TXT, XLSX, XLS · AOI: CSV, XLSX, XLS, AOIS</span>
                    <button className="button primary" disabled={!files.gaze || !files.aoi || busy === "inspect"} onClick={inspect}>
                      {busy === "inspect" ? <><span className="spinner" /> Reading files…</> : <>Inspect files <span aria-hidden="true">→</span></>}
                    </button>
                  </div>
                  {error && <ErrorBanner message={error} />}
                </div>
              ) : (
                <div className="panel-card">
                  <div className="card-heading"><div><h2>Participant cohort</h2><p>Match gaze and click files by participant ID parsed from filenames.</p></div><span className="card-index">01</span></div>
                  <FileRow label="Gaze folder" value={files.gaze_dir} onBrowse={() => openPicker("gaze_dir", "gaze", true)} required />
                  <FileRow label="AOI key" value={files.aoi} onBrowse={() => openPicker("aoi", "aoi")} required />
                  <FileRow label="Click folder" value={files.click_dir} onBrowse={() => openPicker("click_dir", "gaze", true)} optional />
                  <div className="form-grid one-col">
                    <Field label="Participant ID pattern"><input value={idPattern} onChange={(e) => setIdPattern(e.target.value)} /></Field>
                  </div>
                  <div className="card-actions">
                    <span className="muted small">The first capture group identifies a participant.</span>
                    <button className="button primary" disabled={!files.gaze_dir || !files.aoi || busy === "batch"} onClick={runBatch}>
                      {busy === "batch" ? <><span className="spinner" /> Processing…</> : <>Process cohort <span aria-hidden="true">→</span></>}
                    </button>
                  </div>
                  {error && <ErrorBanner message={error} />}
                </div>
              )}
              <div className="info-strip"><span className="info-icon">i</span><p><strong>Data remains on your computer.</strong> The local app reads files in place and writes analysis outputs to the folder you choose.</p></div>
            </section>
          )}

          {step === 1 && inspection && (
            <section>
              <PageHeading eyebrow="FILE INSPECTION" title="Review what was detected"
                subtitle="Check the automatically detected recording details and column assignments before analysis." />
              <div className="metric-grid">
                <Metric label="Gaze samples" value={formatNumber(inspection.gaze.report.rows)} />
                <Metric label="Sampling rate" value={inspection.gaze.report.sample_hz == null ? "—" : `${inspection.gaze.report.sample_hz} Hz`} />
                <Metric label="Duration" value={`${inspection.gaze.report.duration_s ?? "—"} s`} />
                <Metric label="Time unit" value={inspection.gaze.report.time_unit} />
              </div>
              <div className={`notice ${inspection.gaze.report.time_confidence === "high" ? "success" : "warning"}`}>
                Timestamp interpretation: <strong>{inspection.gaze.report.time_unit}</strong> — {inspection.gaze.report.time_reason}
              </div>
              <div className="panel-card">
                <CardTitle title="Detected gaze columns" subtitle="Ambiguous assignments are highlighted for review." />
                <ColumnList chosen={inspection.gaze.chosen} ambiguous={inspection.gaze.ambiguous} missing={inspection.gaze.missing} />
              </div>
              {inspection.clicks && (
                <div className="panel-card">
                  <CardTitle title="Clickstream" subtitle={`${inspection.clicks.report.events} events · ${inspection.clicks.report.time_kind} timestamps`} />
                  <ColumnList chosen={inspection.clicks.chosen} ambiguous={[]} missing={[]} />
                  {inspection.clicks.labels.length > 0 && <p className="label-list">Labels: {inspection.clicks.labels.slice(0, 14).join(" · ")}</p>}
                </div>
              )}
              {inspection.aoi && (
                <div className="panel-card">
                  <CardTitle title="Areas of interest" subtitle="AOI key structure detected." />
                  <div className="mini-metrics">
                    <Metric label="AOIs" value={formatNumber(inspection.aoi.count)} />
                    <Metric label="Sections" value={formatNumber(inspection.aoi.sections.length)} />
                    <Metric label="Rectangles" value={formatNumber(inspection.aoi.rectangles)} />
                    <Metric label="Polygons" value={formatNumber(inspection.aoi.polygons)} />
                    <Metric label="Dynamic" value={formatNumber(inspection.aoi.dynamic)} />
                  </div>
                </div>
              )}
              <div className="bottom-actions">
                <button className="button secondary" onClick={() => goTo(0)}>Back to files</button>
                <button className="button primary" onClick={() => goTo(2)}>Configure analysis <span>→</span></button>
              </div>
            </section>
          )}

          {step === 2 && (
            <section>
              <PageHeading eyebrow="ANALYSIS SETTINGS" title="Choose your cleaning rules"
                subtitle="These methodological choices are applied to the data and reported in the results." />
              <div className="panel-card">
                <CardTitle title="Sample filters" subtitle="Each filter is reported separately so you can see what changed." />
                <div className="checks-grid">
                  <Toggle checked={settings.sensor} onChange={(v) => updateSetting("sensor", v)} title="Eye tracker samples only" hint="Drop rows logged by the mouse." />
                  <Toggle checked={settings.calibration} onChange={(v) => updateSetting("calibration", v)} title="Exclude calibration" hint="Remove calibration and validation screens." />
                  <Toggle checked={settings.stimulus} onChange={(v) => updateSetting("stimulus", v)} title="Require a named stimulus" hint="Rows without stimulus metadata cannot map to AOIs." />
                  <Toggle checked={settings.validity} onChange={(v) => updateSetting("validity", v)} title="Require a valid eye" hint="Keep samples where at least one eye is tracked." />
                  <Toggle checked={settings.bothEyes} onChange={(v) => updateSetting("bothEyes", v)} title="Require both eyes" hint="Stricter validity filter; removes more samples." />
                  <Toggle checked={settings.movement} onChange={(v) => updateSetting("movement", v)} title="Fixations and saccades only" hint="Drop unclassified samples." />
                  <Toggle checked={settings.bounds} onChange={(v) => updateSetting("bounds", v)} title="Drop gaze off screen" hint="Do not clamp off-screen gaze to the edge." />
                  <Toggle checked={settings.trimPreTask} onChange={(v) => updateSetting("trimPreTask", v)} title="Drop gaze before first click" hint="Exclude time before the task began." />
                </div>
              </div>
              <div className="panel-card">
                <CardTitle title="Fixation duration" subtitle="Leave either value empty to apply no duration limit." />
                <div className="form-grid">
                  <Field label="Minimum (ms)"><input type="number" min="0" value={settings.minFix} onChange={(e) => updateSetting("minFix", e.target.value)} placeholder="No minimum" /></Field>
                  <Field label="Maximum (ms)"><input type="number" min="0" value={settings.maxFix} onChange={(e) => updateSetting("maxFix", e.target.value)} placeholder="No maximum" /></Field>
                </div>
              </div>
              <div className="panel-card">
                <CardTitle title="Sections and AOIs" subtitle="Section markers are inferred from the clickstream labels." />
                <div className="form-grid">
                  <Field label="First section marker"><input value={settings.start} onChange={(e) => updateSetting("start", e.target.value)} /></Field>
                  <Field label="Advance marker"><input value={settings.advance} onChange={(e) => updateSetting("advance", e.target.value)} /></Field>
                  <Field label="AOI margin (px)"><input type="number" min="0" value={settings.margin} onChange={(e) => updateSetting("margin", e.target.value)} /></Field>
                  <Field label="Resolve overlaps"><select value={settings.primary} onChange={(e) => updateSetting("primary", e.target.value)}><option value="smallest">Smallest AOI wins</option><option value="largest">Largest AOI wins</option><option value="none">Keep all matches</option><option value="priority">Use AOI priority</option></select></Field>
                  <Field label="Output folder"><input value={settings.out} onChange={(e) => updateSetting("out", e.target.value)} placeholder="aoi_output" /></Field>
                </div>
                <div className="notice warning">Without detected section boundaries, AOIs from different sections may overlap at the same screen coordinates.</div>
              </div>
              <div className="bottom-actions">
                <button className="button secondary" onClick={() => goTo(1)}>Back</button>
                <button className="button primary" onClick={() => goTo(3)}>Choose features <span>→</span></button>
              </div>
            </section>
          )}

          {step === 3 && (
            <section>
              <PageHeading eyebrow="MEASURES" title="Select the features to compute"
                subtitle="Choose from measures in the literature. Where papers disagree about interpretation, the app keeps the readings attributed." />
              {catalogue && (
                <>
                  <div className="metric-grid">
                    <Metric label="Features" value={formatNumber(catalogue.summary.features)} />
                    <Metric label="Computable" value={formatNumber(catalogue.summary.by_status.ready ?? 0)} />
                    <Metric label="Research papers" value={formatNumber(catalogue.summary.papers)} />
                    <Metric label="Contested readings" value={formatNumber(catalogue.summary.contested)} />
                  </div>
                  <div className="feature-actions">
                    <button className="button secondary" onClick={() => setSelectedFeatures(readyFeatures)}>Select computable</button>
                    <button className="button secondary" onClick={() => setSelectedFeatures(CORE_FEATURES.filter((id) => readyFeatures.includes(id)))}>Select core set</button>
                    <button className="text-button" onClick={() => setSelectedFeatures([])}>Clear</button>
                    <span className="selected-count">{selectedFeatures.length} selected</span>
                  </div>
                  <div className="feature-groups">
                    {catalogue.groups.map((group) => (
                      <details className="feature-group" key={group.key} open={group.key === "fixation" || group.key === "aoi"}>
                        <summary>{group.title}<span>{group.items.filter((item) => item.status === "ready").length} computable</span></summary>
                        <div className="feature-list">
                          {group.items.map((feature) => {
                            const unavailable = feature.status !== "ready";
                            return (
                              <label className={`feature-row${unavailable ? " unavailable" : ""}`} key={feature.id}>
                                <input type="checkbox" disabled={unavailable} checked={selectedFeatures.includes(feature.id)} onChange={() => toggleFeature(feature.id)} />
                                <span className="feature-copy">
                                  <span className="feature-name">{feature.name}
                                    {feature.contested && <em className="tag purple">Papers disagree</em>}
                                    {unavailable && <em className="tag amber">{feature.status}</em>}
                                  </span>
                                  <span className="feature-how">{feature.how}</span>
                                  {feature.needs && <span className="feature-needs">{feature.needs}</span>}
                                  {feature.readings.length > 0 && (
                                    <details className="feature-readings"><summary>Attributed interpretations · {feature.papers.join(", ")}</summary>
                                      <ul>{feature.readings.map((reading) => <li key={`${feature.id}-${reading.paper}`}><strong>{reading.paper}</strong> {reading.claim}</li>)}</ul>
                                    </details>
                                  )}
                                </span>
                              </label>
                            );
                          })}
                        </div>
                      </details>
                    ))}
                  </div>
                </>
              )}
              {!catalogue && !error && <div className="loading-line"><span className="spinner" /> Loading feature catalogue…</div>}
              <div className="bottom-actions">
                <button className="button secondary" onClick={() => goTo(2)}>Back</button>
                <button className="button primary" disabled={!selectedFeatures.length || busy === "run"} onClick={runSingle}>
                  {busy === "run" ? <><span className="spinner" /> Running analysis…</> : <>Run analysis <span>→</span></>}
                </button>
              </div>
              {busy === "run" && <ProgressCard progress={progress} />}
              {error && <ErrorBanner message={error} />}
            </section>
          )}

          {step === 4 && (
            <section>
              <PageHeading eyebrow="ANALYSIS COMPLETE" title={batchResult ? "Cohort results" : "Participant results"}
                subtitle={batchResult ? `${batchResult.processed} processed · ${batchResult.failed} failed` : (report ? `Participant ${report.participant} · ${report.gaze_file}` : "Your analysis results are ready.")} />
              {report && <SingleResults report={report} outDir={outputDir} catalogue={catalogue} onOpenFolder={openOutputFolder} />}
              {batchResult && <BatchResults result={batchResult} onOpenFolder={openOutputFolder} />}
              <div className="bottom-actions">
                <button className="button secondary" onClick={() => goTo(0)}>Start another analysis</button>
                <button className="button primary" onClick={() => goTo(folderMode ? 0 : 2)}>Adjust settings</button>
              </div>
              {error && <ErrorBanner message={error} />}
            </section>
          )}
        </div>
      </main>

      {picker && (
        <div className="modal-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) setPicker(null); }}>
          <section className="file-modal" role="dialog" aria-modal="true" aria-labelledby="picker-title">
            <header><div><h2 id="picker-title">{picker.directory ? "Choose a folder" : `Choose ${FILE_LABELS[picker.key].toLowerCase()}`}</h2><p>Browse files on this computer. Nothing is uploaded.</p></div><button className="icon-button" onClick={() => setPicker(null)} aria-label="Close">×</button></header>
            <div className="path-bar">
              <button className="button secondary compact" disabled={!listing?.parent} onClick={() => { if (listing?.parent) { setManualPath(listing.parent); setPicker({ ...picker, path: listing.parent }); } }}>↑ Up</button>
              <span title={listing?.path}>{listing?.path ?? "Loading folder…"}</span>
            </div>
            {pickerError && <ErrorBanner message={pickerError} />}
            <div className="file-list">
              {picker.directory && listing && <button className="file-entry use-folder" onClick={() => chooseFile(picker.key, listing.path)}><span className="file-symbol">✓</span><strong>Use this folder</strong></button>}
              {listing?.dirs.map((entry) => <button className="file-entry" key={entry.path} onClick={() => { setManualPath(entry.path); setPicker({ ...picker, path: entry.path }); }}><span className="file-symbol">▸</span><span>{entry.name}</span><small>Folder</small></button>)}
              {!picker.directory && listing?.files.map((entry) => <button className="file-entry" key={entry.path} onClick={() => chooseFile(picker.key, entry.path)}><span className="file-symbol">▤</span><span>{entry.name}</span><small>{formatSize(entry.size ?? 0)}</small></button>)}
              {listing && listing.dirs.length === 0 && (picker.directory || listing.files.length === 0) && <p className="empty-files">No supported {picker.directory ? "folders" : "files"} here.</p>}
              {!listing && !pickerError && <p className="empty-files"><span className="spinner" /> Loading…</p>}
            </div>
            <footer>
              <input value={manualPath} onChange={(event) => setManualPath(event.target.value)} aria-label="Full path" placeholder="Or enter a full path" onKeyDown={(event) => { if (event.key === "Enter" && manualPath.trim()) chooseFile(picker.key, manualPath.trim()); }} />
              <button className="button primary compact" disabled={!manualPath.trim()} onClick={() => chooseFile(picker.key, manualPath.trim())}>Use path</button>
            </footer>
          </section>
        </div>
      )}
    </div>
  );
}

function formatFeatureValue(value: unknown): string {
  if (typeof value === "number") return Number.isInteger(value) ? formatNumber(value) : value.toFixed(2);
  if (typeof value === "string") return value;
  if (value && typeof value === "object" && "count" in value && "pct" in value) {
    return `${String(value.count)} (${String(value.pct)}%)`;
  }
  return String(value);
}

function PageHeading({ eyebrow, title, subtitle }: { eyebrow: string; title: string; subtitle: string }) {
  return <div className="page-heading"><span className="eyebrow">{eyebrow}</span><h1>{title}</h1><p>{subtitle}</p></div>;
}

function CardTitle({ title, subtitle }: { title: string; subtitle: string }) {
  return <div className="card-title"><div><h2>{title}</h2><p>{subtitle}</p></div></div>;
}

function Metric({ label, value }: { label: string; value: string }) {
  return <div className="metric"><span>{label}</span><strong>{value}</strong></div>;
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return <label className="field"><span>{label}</span>{children}</label>;
}

function FileRow({ label, value, onBrowse, required, optional }: { label: string; value?: string; onBrowse: () => void; required?: boolean; optional?: boolean }) {
  return (
    <div className="file-row">
      <div className="file-label">{label}{required && <span className="required">*</span>}{optional && <span className="optional">OPTIONAL</span>}</div>
      <div className={`file-value${value ? " has-value" : ""}`} title={value}>{value || "No file selected"}</div>
      <button className="button secondary compact" onClick={onBrowse}>Browse</button>
    </div>
  );
}

function Toggle({ checked, onChange, title, hint }: { checked: boolean; onChange: (value: boolean) => void; title: string; hint: string }) {
  return <label className="toggle"><input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} /><span><strong>{title}</strong><small>{hint}</small></span></label>;
}

function ColumnList({ chosen, ambiguous, missing }: { chosen: Record<string, string | null>; ambiguous: string[]; missing: string[] }) {
  return (
    <>
      <div className="column-grid">{Object.entries(chosen).map(([role, column]) => (
        <div className={`column-item${ambiguous.includes(role) ? " ambiguous" : ""}`} key={role}>
          <span>{role.replaceAll("_", " ")}</span><strong>{column || "Not detected"}</strong>
          {ambiguous.includes(role) && <small>Several close matches — verify in source data.</small>}
          {missing.includes(role) && <small>Required column was not detected.</small>}
        </div>
      ))}</div>
      {missing.length > 0 && <div className="notice danger">Required fields missing: {missing.join(", ")}</div>}
    </>
  );
}

function ErrorBanner({ message }: { message: string }) {
  return <div className="error-banner" role="alert"><span>!</span><p>{message}</p></div>;
}

function HealthPanel({ checks }: { checks: HealthCheck[] }) {
  const counts = checks.reduce<Record<HealthCheck["status"], number>>((summary, check) => {
    summary[check.status] += 1;
    return summary;
  }, { running: 0, passed: 0, warning: 0, failed: 0, skipped: 0 });
  const overall = counts.failed > 0 ? "Needs attention" : counts.warning > 0 ? "Warnings to review" : checks.length > 0 ? "Checks passing" : "Waiting for data";
  const overallClass = counts.failed > 0 ? "health-failed" : counts.warning > 0 ? "health-warning" : checks.length > 0 ? "health-passed" : "health-idle";

  return (
    <details className="health-panel" open>
      <summary>
        <span className={`health-indicator ${overallClass}`} />
        <span className="health-summary"><strong>App health · {overall}</strong><small>{checks.length ? `${counts.passed} passed · ${counts.warning} warnings · ${counts.failed} failed` : "Checks appear here as you test with your data."}</small></span>
        <span className="health-expand">Details</span>
      </summary>
      {checks.length === 0 ? (
        <p className="health-empty">Start by inspecting a gaze file and AOI key. Each result will identify the component checked and any suggested next step.</p>
      ) : (
        <div className="health-check-list">
          {checks.map((check) => (
            <article className={`health-check health-${check.status}`} key={check.id}>
              <span className="health-status">{check.status === "passed" ? "PASS" : check.status === "warning" ? "WARN" : check.status === "failed" ? "FAIL" : check.status === "running" ? "RUN" : "N/A"}</span>
              <div className="health-check-content">
                <strong>{check.title}</strong>
                <span className="health-component">{check.component} · {check.category}</span>
                <p>{check.detail}</p>
                {check.recommendation && <p className="health-recommendation">Next: {check.recommendation}</p>}
              </div>
            </article>
          ))}
        </div>
      )}
    </details>
  );
}

function ProgressCard({ progress }: { progress: Progress | null }) {
  const percentage = Math.round((progress?.frac ?? 0) * 100);
  return (
    <div className="progress-card" aria-live="polite">
      <div className="progress-heading"><strong>{progress?.stage || "Starting analysis"}</strong><span>{percentage}%</span></div>
      <div className="progress-track"><span style={{ width: `${percentage}%` }} /></div>
      <p>Analysis runs locally. Larger recordings may take a little while.</p>
    </div>
  );
}

function SingleResults({ report, outDir, catalogue, onOpenFolder }: { report: Report; outDir: string; catalogue: Catalogue | null; onOpenFolder: (path: string) => void }) {
  const topAreas = Object.entries(report.aoi_dwell_samples ?? {}).filter(([name]) => name && name !== "None").slice(0, 12);
  const maxArea = Math.max(1, ...topAreas.map(([, count]) => count));
  const thinCoverage = (report.coverage ?? []).filter((item) => item.coverage_pct != null && item.coverage_pct < 50);
  const featureValues = report.features ?? {};
  const structuralKeys = new Set(["aoi_table", "episodes", "saccade_amplitude", "scanpath_collapsed", "repetitive_aoi_patterns", "transition_matrix", "scanpath_string"]);
  const features = Object.entries(featureValues).filter(([key, value]) => !key.startsWith("_") && !structuralKeys.has(key) && value !== null && typeof value !== "object");
  const featureById = new Map(catalogue?.groups.flatMap((group) => group.items.map((feature) => [feature.id, feature] as const)) ?? []);
  const aoiFeatures = featureValues.aoi_table ?? [];
  const episodes = featureValues.episodes ?? [];
  const skipped = Object.entries(report.features_skipped ?? {});

  return (
    <>
      <div className="metric-grid result-metrics">
        <Metric label="Retained samples" value={`${report.retained_pct.toFixed(1)}%`} />
        <Metric label="Fixations" value={formatNumber(report.fixations)} />
        <Metric label="Clicks" value={formatNumber(report.clicks)} />
        <Metric label="Gaze in an AOI" value={`${report.hits.pct_any}%`} />
        <Metric label="Maximum AOI overlap" value={formatNumber(report.hits.max_simultaneous)} />
      </div>
      {report.hits.max_simultaneous > 2 && <div className="notice warning">A sample landed in {report.hits.max_simultaneous} AOIs. This can indicate missing section markers; check the marker patterns and click labels.</div>}

      <div className="panel-card">
        <CardTitle title="Cleaning summary" subtitle={`${formatNumber(report.raw_rows)} raw samples · removed rows retain a reason in the output.`} />
        <div className="cleaning-list">
          {report.cleaning_steps.map(([name, removed, remaining]) => (
            <div className="cleaning-row" key={name}>
              <span>{name}</span><div className="bar-track"><i style={{ width: `${Math.min(100, report.raw_rows ? remaining / report.raw_rows * 100 : 0)}%` }} /></div>
              <strong>{formatNumber(remaining)}</strong><small>{removed ? `−${formatNumber(removed)}` : "kept"}</small>
            </div>
          ))}
        </div>
      </div>

      {Object.keys(report.sections ?? {}).length > 0 && (
        <div className="panel-card">
          <CardTitle title="Task sections" subtitle="Section boundaries inferred from click labels." />
          <div className="table-wrap"><table><thead><tr><th>Section</th><th>Starts</th><th>Ends</th></tr></thead><tbody>
            {Object.entries(report.sections).map(([name, [start, end]]) => <tr key={name}><td>{name}</td><td>{(start / 1000).toFixed(1)} s</td><td>{end == null ? "End" : `${(end / 1000).toFixed(1)} s`}</td></tr>)}
          </tbody></table></div>
        </div>
      )}

      {thinCoverage.length > 0 && (
        <div className="panel-card">
          <CardTitle title="Clicks with limited gaze coverage" subtitle="Under 50% coverage in the five seconds before the click." />
          <div className="table-wrap"><table><thead><tr><th>Click</th><th>Label</th><th>Coverage</th></tr></thead><tbody>
            {thinCoverage.map((item) => <tr key={`${item.click_index}-${item.label}`}><td>{item.click_index}</td><td>{item.label}</td><td className="warning-text">{item.coverage_pct}%</td></tr>)}
          </tbody></table></div>
        </div>
      )}

      {topAreas.length > 0 && (
        <div className="panel-card">
          <CardTitle title="Most viewed AOIs" subtitle="Gaze sample counts after overlap resolution." />
          <div className="area-list">{topAreas.map(([name, count]) => (
            <div className="area-row" key={name}><span>{name}</span><div className="bar-track"><i style={{ width: `${count / maxArea * 100}%` }} /></div><strong>{formatNumber(count)}</strong></div>
          ))}</div>
        </div>
      )}

      {features.length > 0 && (
        <div className="panel-card">
          <CardTitle title="Selected feature values" subtitle="Values are measurements; their interpretation depends on the research context." />
          <div className="table-wrap"><table><thead><tr><th>Feature</th><th>Value</th></tr></thead><tbody>
            {features.map(([name, value]) => {
              const metadata = featureById.get(name);
              return <tr key={name}><td><strong>{metadata?.name ?? name.replaceAll("_", " ")}</strong>
                {metadata && <details className="result-reading"><summary>Method and interpretation</summary><p>{metadata.how}</p>
                  {metadata.readings.map((reading) => <p key={`${name}-${reading.paper}`}><b>{reading.paper}</b> {reading.claim}</p>)}</details>}
              </td><td>{formatFeatureValue(value)}</td></tr>;
            })}
          </tbody></table></div>
          {featureValues._blink_note && <div className="notice">{featureValues._blink_note}</div>}
        </div>
      )}

      {featureValues.saccade_amplitude && (
        <div className="panel-card">
          <CardTitle title="Saccade amplitude" subtitle="Visual angle uses the tracker's eye-position data for viewing distance." />
          <div className="mini-metrics">
            <Metric label="Mean" value={`${featureValues.saccade_amplitude.mean_deg}°`} />
            <Metric label="Median" value={`${featureValues.saccade_amplitude.median_deg}°`} />
            <Metric label="Viewing distance" value={`${featureValues.saccade_amplitude.viewing_distance_mm} mm`} />
          </div>
        </div>
      )}

      {aoiFeatures.length > 0 && (
        <div className="panel-card">
          <CardTitle title="Feature measures by AOI" subtitle="Dwell time, fixation counts, visits, and time to first fixation." />
          <div className="table-wrap"><table><thead><tr><th>AOI</th><th>Role</th><th>Dwell</th><th>Share</th><th>Fixations</th><th>Visits</th><th>First seen</th></tr></thead><tbody>
            {aoiFeatures.slice(0, 25).map((item) => <tr key={item.aoi}><td>{item.aoi}</td><td>{item.role || "—"}</td><td>{(item.dwell_ms / 1000).toFixed(2)} s</td><td>{item.dwell_pct ?? "—"}%</td><td>{formatNumber(item.fix_count)}</td><td>{formatNumber(item.visits)}</td><td>{(item.ttff_ms / 1000).toFixed(1)} s</td></tr>)}
          </tbody></table></div>
        </div>
      )}

      {featureValues.scanpath_collapsed && (
        <div className="panel-card">
          <CardTitle title="Scanpath" subtitle="Areas visited in order, with immediate repeats collapsed." />
          <p className="scanpath">{featureValues.scanpath_collapsed}</p>
          {Object.keys(featureValues.repetitive_aoi_patterns ?? {}).length > 0 && (
            <p className="muted small">Repeated patterns: {Object.entries(featureValues.repetitive_aoi_patterns ?? {}).slice(0, 8).map(([pattern, count]) => `${pattern} ×${count}`).join(" · ")}</p>
          )}
        </div>
      )}

      {episodes.length > 0 && (
        <div className="panel-card">
          <CardTitle title="Decision episodes" subtitle="Gaze immediately preceding each click; descriptive, not evaluative." />
          <div className="episode-list">{episodes.map((episode, index) => (
            <details className="episode" key={`${episode.label}-${index}`}>
              <summary><strong>{episode.label || `Click ${index + 1}`}</strong><span>{episode.n_fixations} fixations · {(episode.response_time_ms / 1000).toFixed(1)} s</span></summary>
              <p className="scanpath">{episode.visits.length ? episode.visits.map((visit) => `${visit.aoi} ${(visit.dur_ms / 1000).toFixed(2)} s`).join(" → ") : "No gaze recorded in this window."}</p>
              {Object.keys(episode.dwell_by_aoi).length > 0 && <div className="episode-dwell">{Object.entries(episode.dwell_by_aoi).slice(0, 8).map(([aoi, dwell]) => <span key={aoi}>{aoi}<b>{(dwell / 1000).toFixed(2)} s</b></span>)}</div>}
              {episode.last_aoi_before_click && <p className="muted small">Last area fixated before click: <strong>{episode.last_aoi_before_click}</strong></p>}
            </details>
          ))}</div>
        </div>
      )}

      {skipped.length > 0 && (
        <div className="panel-card">
          <CardTitle title="Not computed" subtitle="These measures could not be calculated from this recording." />
          <div className="table-wrap"><table><tbody>{skipped.map(([name, reason]) => <tr key={name}><td>{featureById.get(name)?.name ?? name.replaceAll("_", " ")}</td><td>{reason}</td></tr>)}</tbody></table></div>
        </div>
      )}

      <div className="panel-card methods-card">
        <CardTitle title="Methods note" subtitle="Generated from the processing steps actually applied." />
        <p>{report.methods_paragraph}</p>
        <div className="output-actions"><span>Results saved to <code>{outDir}</code></span><button className="button secondary compact" onClick={() => onOpenFolder(outDir)}>Open output folder</button></div>
      </div>
    </>
  );
}

function BatchResults({ result, onOpenFolder }: { result: BatchResponse; onOpenFolder: (path: string) => void }) {
  const issues = Object.entries(result.issues ?? {}).filter(([, values]) => values.length > 0);
  return (
    <>
      <div className="metric-grid result-metrics">
        <Metric label="Processed" value={formatNumber(result.processed)} />
        <Metric label="Failed" value={formatNumber(result.failed)} />
        <Metric label="Participants" value={formatNumber(result.reports.length)} />
      </div>
      {issues.length > 0 && <div className="notice warning">{issues.map(([key, values]) => <div key={key}><strong>{key.replaceAll("_", " ")}:</strong> {values.join(", ")}</div>)}</div>}
      <div className="panel-card">
        <CardTitle title="Participant summary" subtitle="Processing status and key quality measures for this cohort." />
        <div className="table-wrap"><table><thead><tr><th>Participant</th><th>Retained</th><th>Fixations</th><th>Clicks</th><th>Sections</th><th>Max overlap</th></tr></thead><tbody>
          {result.reports.map((item, index) => (
            <tr key={`${item.participant}-${index}`}><td>{item.participant}</td>
              {item.error ? <td colSpan={5} className="error-text">{item.error}</td> : <>
                <td>{item.retained_pct?.toFixed(1)}%</td><td>{formatNumber(item.fixations)}</td><td>{formatNumber(item.clicks)}</td>
                <td>{formatNumber(Object.keys(item.sections ?? {}).length)}</td><td>{formatNumber(item.hits?.max_simultaneous)}</td>
              </>}
            </tr>
          ))}
        </tbody></table></div>
      </div>
      <div className="panel-card output-actions"><span>Batch output folder: <code>{result.out_dir}</code></span><button className="button secondary compact" onClick={() => onOpenFolder(result.out_dir)}>Open output folder</button></div>
    </>
  );
}

export default App;
