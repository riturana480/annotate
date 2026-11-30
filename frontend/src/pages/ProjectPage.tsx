import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, ClassInput, fmtNum, fmtPct, ImageRow, Job, modelLabel, ModelVersion, Project, Stats } from "../api";
import { Bars, LineChart } from "../components/Charts";
import { ClassSuggestions } from "../components/ClassSuggestions";
import { ClassEditor, Toast, TopBar } from "../components/Shell";

type Tab = "images" | "model" | "effort" | "export" | "settings";

export default function ProjectPage() {
  const pid = Number(useParams().pid);
  const nav = useNavigate();
  const [project, setProject] = useState<Project | null>(null);
  const [tab, setTab] = useState<Tab>("images");
  const [jobs, setJobs] = useState<Job[]>([]);
  const [toast, setToast] = useState<{ msg: string; bad?: boolean } | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const refresh = useCallback(() => {
    api.project(pid).then(setProject).catch((e) => setErr(e.message));
    api.jobs(pid).then(setJobs).catch(() => undefined);
  }, [pid]);

  useEffect(refresh, [refresh]);
  const running = jobs.some((j) => j.status === "queued" || j.status === "running");
  useEffect(() => {
    if (!running) return;
    const t = setInterval(refresh, 2500);
    return () => clearInterval(t);
  }, [running, refresh]);

  const startLabelling = async () => {
    const { image_id } = await api.next(pid);
    if (image_id) nav(`/projects/${pid}/annotate/${image_id}`);
    else setToast({ msg: project?.counts.total ? "Every image is labelled. Upload more or export the dataset." : "Upload images first." });
  };

  if (err) return (<><TopBar /><main className="page"><div className="error">{err}</div></main></>);
  if (!project) return <TopBar />;

  return (
    <>
      <TopBar>
        <Link to="/">Projects</Link>/<span>{project.name}</span>
      </TopBar>
      <main className="page">
        <div className="project-head">
          <div>
            <h1>{project.name}</h1>
            <div className="facts">
              <div><b>{project.counts.done}</b><span>labelled</span></div>
              <div><b>{project.counts.new}</b><span>to do</span></div>
              <div><b>{project.counts.annotations}</b><span>objects</span></div>
              <div>
                <b><span className={`badge ${project.active_model === "zero_shot" ? "ai" : "ok"}`} style={{ fontSize: "0.9rem" }}>{modelLabel(project.active_model)}</span></b>
                <span>suggests labels</span>
              </div>
            </div>
          </div>
          <div className="row">
            {project.study_mode && <span className="badge bad">User-study mode</span>}
            <button className="primary" onClick={startLabelling}>Start labelling</button>
          </div>
        </div>

        <JobStrip jobs={jobs} />

        <div className="tabs" role="tablist">
          {([
            ["images", "Images"],
            ["model", "Model"],
            ["effort", "Effort saved"],
            ["export", "Export"],
            ["settings", "Settings"],
          ] as [Tab, string][]).map(([k, label]) => (
            <button key={k} role="tab" aria-selected={tab === k} onClick={() => setTab(k)}>{label}</button>
          ))}
        </div>

        {tab === "images" && <ImagesTab project={project} onChange={refresh} toast={(m, b) => setToast({ msg: m, bad: b })} />}
        {tab === "model" && <ModelTab project={project} onChange={refresh} toast={(m, b) => setToast({ msg: m, bad: b })} />}
        {tab === "effort" && <EffortTab project={project} />}
        {tab === "export" && <ExportTab project={project} />}
        {tab === "settings" && <SettingsTab project={project} onSaved={(p) => { setProject(p); setToast({ msg: "Settings saved" }); }} onDeleted={() => nav("/")} />}
      </main>
      <Toast msg={toast?.msg ?? null} bad={toast?.bad} onDone={() => setToast(null)} />
    </>
  );
}

function JobStrip({ jobs }: { jobs: Job[] }) {
  const active = jobs.filter((j) => j.status === "queued" || j.status === "running");
  const lastFailed = jobs.find((j) => j.status === "failed");
  if (!active.length && !(lastFailed && jobs[0]?.id === lastFailed.id)) return null;
  return (
    <div className="panel jobs" style={{ marginBottom: "1.25rem", padding: "0.75rem 1rem" }}>
      {active.map((j) => (
        <div className="job" key={j.id}>
          <span className="badge ai">{j.kind === "train" ? "Training" : "Pre-labelling"}</span>
          <div className="stack" style={{ gap: "0.25rem" }}>
            <span className="small">{j.status === "queued" ? "Waiting for the worker" : j.message}</span>
            <div className="progress"><span style={{ width: `${j.progress * 100}%`, background: "var(--ai)" }} /></div>
          </div>
          <span className="small muted" style={{ textAlign: "right" }}>{Math.round(j.progress * 100)}%</span>
        </div>
      ))}
      {!active.length && lastFailed && (
        <div className="error">The last {lastFailed.kind} job failed: {lastFailed.message}</div>
      )}
    </div>
  );
}

function ImagesTab({ project, onChange, toast }: { project: Project; onChange: () => void; toast: (m: string, bad?: boolean) => void }) {
  const [rows, setRows] = useState<ImageRow[]>([]);
  const [total, setTotal] = useState(0);
  const [status, setStatus] = useState("");
  const [sort, setSort] = useState<"id" | "uncertainty">("id");
  const [over, setOver] = useState(false);
  const [busy, setBusy] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const load = useCallback(() => {
    api.images(project.id, { status, sort, limit: 500 }).then((r) => { setRows(r.items); setTotal(r.total); });
  }, [project.id, status, sort]);
  useEffect(load, [load, project.counts.done, project.counts.total]);

  const upload = async (files: File[]) => {
    if (!files.length) return;
    setBusy(true);
    try {
      // upload in chunks so large folders don't hit request-size limits
      let added = 0;
      let importedObjects = 0;
      let importedImages = 0;
      const newClasses: string[] = [];
      const skipped: string[] = [];
      for (let i = 0; i < files.length; i += 25) {
        const r = await api.upload(project.id, files.slice(i, i + 25));
        added += r.added;
        skipped.push(...r.skipped.map((s) => s.file));
        if (r.imported) {
          importedObjects += r.imported.objects;
          importedImages += r.imported.images;
          newClasses.push(...r.imported.new_classes);
        }
      }
      const parts = [`Added ${added} image${added === 1 ? "" : "s"}`];
      if (importedObjects) parts.push(`imported ${importedObjects} existing label${importedObjects === 1 ? "" : "s"} on ${importedImages} image${importedImages === 1 ? "" : "s"}`);
      if (newClasses.length) parts.push(`new classes: ${newClasses.join(", ")}`);
      if (skipped.length) parts.push(`${skipped.length} file(s) skipped`);
      toast(parts.join("; "));
      onChange();
      load();
    } catch (e) {
      toast((e as Error).message, true);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      {project.classes.length === 0 && (
        <div className="panel stack" style={{ marginBottom: "1rem" }}>
          <h3>This project has no classes yet</h3>
          {project.counts.total === 0 ? (
            <span className="small muted">Upload some images and LabelLoop can suggest classes from them, or type your own in Settings.</span>
          ) : (
            <ClassSuggestions projectId={project.id} addLabel="Add these classes"
              onAdd={async (names) => {
                await api.patchProject(project.id, { classes: names.map((n) => ({ name: n, prompt: "" })) });
                toast(`Added ${names.length} class${names.length === 1 ? "" : "es"}. Suggestions for your images are being prepared.`);
                onChange();
              }} />
          )}
        </div>
      )}
      <div
        className={`dropzone${over ? " over" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); upload(Array.from(e.dataTransfer.files)); }}
      >
        <div>
          <h3>Add images</h3>
          <span className="small muted">
            Drop images of any kind (JPG, PNG, TIFF, WebP, DICOM) or a .zip of a folder. A .zip exported in COCO or YOLO format brings its
            labels along, from LabelLoop or other tools. The AI pre-labels the rest in the background.
          </span>
        </div>
        <button onClick={() => input.current?.click()} disabled={busy}>{busy ? "Uploading…" : "Choose files"}</button>
        <input ref={input} type="file" multiple accept="image/*,.zip,.dcm,.tif,.tiff" hidden onChange={(e) => upload(Array.from(e.target.files || []))} />
      </div>
      <div className="row" style={{ justifyContent: "space-between", marginBottom: "0.9rem" }}>
        <span className="muted small">{total} images</span>
        <div className="row">
          <select value={status} onChange={(e) => setStatus(e.target.value)} aria-label="Filter by status">
            <option value="">All images</option>
            <option value="new">To do</option>
            <option value="done">Labelled</option>
            <option value="skipped">Skipped</option>
          </select>
          <select value={sort} onChange={(e) => setSort(e.target.value as "id" | "uncertainty")} aria-label="Sort">
            <option value="id">Upload order</option>
            <option value="uncertainty">Most uncertain first</option>
          </select>
        </div>
      </div>
      {rows.length === 0 ? (
        <div className="empty">No images here yet.</div>
      ) : (
        <div className="grid">
          {rows.map((r) => (
            <Link key={r.id} to={`/projects/${project.id}/annotate/${r.id}`} className={`thumb ${r.status}`} title={r.filename}>
              <img src={api.thumbUrl(r.id)} alt={r.filename} loading="lazy" />
              <span className="meta">
                <span>{r.status === "done" ? `${r.n_annotations} object${r.n_annotations === 1 ? "" : "s"}` : r.status === "skipped" ? "skipped" : "to do"}</span>
                {r.uncertainty !== null && r.status !== "done" && <span title="Model uncertainty (higher = more useful to label next)">u {r.uncertainty.toFixed(2)}</span>}
              </span>
            </Link>
          ))}
        </div>
      )}
    </>
  );
}

function ModelTab({ project, onChange, toast }: { project: Project; onChange: () => void; toast: (m: string, bad?: boolean) => void }) {
  const [data, setData] = useState<{ active: string; versions: ModelVersion[] } | null>(null);
  const [zsMode, setZsMode] = useState<Awaited<ReturnType<typeof api.zeroShotMode>> | null>(null);
  const load = useCallback(() => {
    api.models(project.id).then(setData);
    if (project.counts.done > 0) api.zeroShotMode(project.id).then(setZsMode).catch(() => setZsMode(null));
  }, [project.id, project.counts.done]);
  useEffect(load, [load, project.active_model]);

  const train = async () => {
    try {
      await api.train(project.id);
      toast("Training started. The worker reports progress above.");
      onChange();
    } catch (e) {
      toast((e as Error).message, true);
    }
  };
  const activate = async (mid: number | "zero_shot") => {
    await api.activate(project.id, mid);
    load();
    onChange();
  };
  const versions = data?.versions ?? [];
  const learner = versions.map((v) => ({ x: v.n_train_images, y: v.metrics.learner?.mask_map50 ?? null }));
  const zero = versions.map((v) => ({ x: v.n_train_images, y: v.metrics.zero_shot?.mask_map50 ?? null }));
  return (
    <div className="stack" style={{ gap: "1.5rem" }}>
      <div className="two-col">
        <div className="panel stack">
          <h2>How suggestions improve</h2>
          <p className="small muted">
            Suggestions improve in three steps. On the first image they come from your class prompts alone. From the first labelled image on,
            the objects you labelled also act as examples of each class, so suggestions adapt to your images and classes without any training.
            After {project.auto_train_every || "some"} labelled images, a model trained on your labels competes with that on images it has
            not seen, and the better one serves suggestions. Each step is checked on your own labelled images before it is used.
          </p>
          {zsMode?.ap_text != null && zsMode.ap_examples != null && (
            <p className="small">
              <b>Examples {zsMode.mode === "examples" ? "are in use" : "are not used yet"}.</b>{" "}
              On your {zsMode.n_checked} newest labelled images, suggestions scored AP {zsMode.ap_examples.toFixed(2)} with your examples and{" "}
              {zsMode.ap_text.toFixed(2)} from the class prompts alone (examples are kept unless the prompts alone are clearly better).
            </p>
          )}
          <div className="row">
            <button className="primary" onClick={train} disabled={project.counts.done < 3}>Train on my labels now</button>
            <span className="small muted">{project.counts.done} labelled images available</span>
          </div>
        </div>
        <div className="panel">
          <h2 style={{ marginBottom: "0.75rem" }}>Mask mAP@50 on held-out labelled images</h2>
          {versions.length ? (
            <LineChart
              series={[
                { name: "Trained on your labels", color: "#2e9e6a", points: learner },
                { name: "Zero-shot", color: "#c9a10e", dashed: true, points: zero },
              ]}
              xLabel="training images"
              yLabel="mask mAP@50"
              yMax={1}
            />
          ) : (
            <div className="empty small">The first training round adds a point here.</div>
          )}
        </div>
      </div>
      <div className="panel">
        <h2 style={{ marginBottom: "0.75rem" }}>Model versions</h2>
        <table className="data">
          <thead>
            <tr>
              <th>Model</th><th className="num">Train / val images</th><th className="num">Box mAP@50</th><th className="num">Mask mAP@50</th>
              <th className="num">Mask mAP@50:95</th><th className="num">Zero-shot mask mAP@50</th><th />
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><span className="badge ai">Zero-shot</span></td>
              <td className="num muted">no training</td><td className="num">–</td><td className="num">–</td><td className="num">–</td><td className="num">–</td>
              <td className="num">{data?.active === "zero_shot" ? <span className="badge human">Serving</span> : <button className="ghost small" onClick={() => activate("zero_shot")}>Use</button>}</td>
            </tr>
            {versions.map((v) => (
              <tr key={v.id}>
                <td>
                  <span className="badge ok">Learner v{v.id}</span> <span className="small muted">{v.base_model}</span>
                  {v.metrics.candidates && Object.keys(v.metrics.candidates).length > 1 && (
                    <div className="small muted" title="Every candidate trains on the same images; the best on validation is kept">
                      best of {Object.entries(v.metrics.candidates).map(([n, m]) => `${n} ${m == null ? "–" : (m as number).toFixed(2)}`).join(", ")}
                    </div>
                  )}
                </td>
                <td className="num">{v.n_train_images} / {v.n_val_images}</td>
                <td className="num">{fmtNum(v.metrics.learner?.box_map50, 3)}</td>
                <td className="num">{fmtNum(v.metrics.learner?.mask_map50, 3)}</td>
                <td className="num">{fmtNum(v.metrics.learner?.mask_map, 3)}</td>
                <td className="num">{fmtNum(v.metrics.zero_shot?.mask_map50, 3)}</td>
                <td className="num">{v.active ? <span className="badge human">Serving</span> : <button className="ghost small" onClick={() => activate(v.id)}>Use</button>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function EffortTab({ project }: { project: Project }) {
  const [s, setS] = useState<Stats | null>(null);
  useEffect(() => { api.stats(project.id).then(setS); }, [project.id, project.counts.done]);
  if (!s) return null;
  const { manual, assisted } = s.effort;
  const both = manual.n_images > 0 && assisted.n_images > 0;
  const timeline = s.timeline;
  return (
    <div className="stack" style={{ gap: "1.5rem" }}>
      <div className="two-col">
        <div className="panel">
          <h2>Time per object</h2>
          {both ? (
            <div className="headline-stat">
              <b>{fmtPct(s.effort.time_saving_per_object, 0)}</b>
              <span className="muted">less time per object with AI assistance</span>
            </div>
          ) : (
            <p className="small muted" style={{ margin: "0.5rem 0 1rem" }}>
              Label some images in each mode to compare. Turn on user-study mode in Settings to alternate them automatically.
            </p>
          )}
          <Bars
            format={(v) => `${v.toFixed(1)} s`}
            rows={[
              { label: "Manual", value: manual.seconds_per_object, color: "#17202a" },
              { label: "AI-assisted", value: assisted.seconds_per_object, color: "#c9a10e", dashed: true },
            ]}
          />
        </div>
        <div className="panel">
          <h2 style={{ marginBottom: "0.75rem" }}>Actions per object</h2>
          <Bars
            rows={[
              { label: "Manual", value: manual.actions_per_object, color: "#17202a" },
              { label: "AI-assisted", value: assisted.actions_per_object, color: "#c9a10e", dashed: true },
            ]}
          />
          <p className="small muted" style={{ marginTop: "1rem" }}>
            Suggestions accepted without any edit: <b>{fmtPct(assisted.proposal_acceptance)}</b>
          </p>
        </div>
      </div>
      <div className="panel">
        <h2 style={{ marginBottom: "0.75rem" }}>Seconds per object, image by image</h2>
        <LineChart
          series={[
            { name: "Manual", color: "#17202a", points: timeline.filter((t) => t.mode === "manual").map((t) => ({ x: t.i + 1, y: t.objects ? t.seconds / t.objects : null })) },
            { name: "AI-assisted", color: "#c9a10e", dashed: true, points: timeline.filter((t) => t.mode === "assisted").map((t) => ({ x: t.i + 1, y: t.objects ? t.seconds / t.objects : null })) },
          ]}
          xLabel="image (in order labelled)"
          yLabel="seconds per object"
          yFormat={(v) => v.toFixed(0)}
        />
      </div>
      <div className="panel">
        <h2 style={{ marginBottom: "0.75rem" }}>Breakdown</h2>
        <table className="data">
          <thead>
            <tr><th>Condition</th><th className="num">Images</th><th className="num">Objects</th><th className="num">s / image</th><th className="num">s / object</th><th className="num">Median s / object</th><th className="num">Actions / object</th><th className="num">Accepted unchanged</th></tr>
          </thead>
          <tbody>
            {([["Manual", manual], ["AI-assisted (all)", assisted], ...Object.entries(s.effort.assisted_by_model).map(([k, v]) => [`  ${modelLabel(k)}`, v])] as [string, typeof manual][]).map(([label, e]) => (
              <tr key={label}>
                <td>{label}</td>
                <td className="num">{e.n_images}</td>
                <td className="num">{e.n_objects ?? "–"}</td>
                <td className="num">{fmtNum(e.mean_seconds_per_image)}</td>
                <td className="num">{fmtNum(e.seconds_per_object)}</td>
                <td className="num">{fmtNum(e.median_seconds_per_object)}</td>
                <td className="num">{fmtNum(e.actions_per_object, 2)}</td>
                <td className="num">{fmtPct(e.proposal_acceptance)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="small muted" style={{ marginTop: "0.75rem" }}>
          Time counts the gaps between your actions, each capped at 30 s so breaks don't count. Only the last session on each image is used.{" "}
          <a href={api.worklogsUrl(project.id)}>Download the raw session log (CSV)</a>
        </p>
      </div>
    </div>
  );
}

function ExportTab({ project }: { project: Project }) {
  const [inc, setInc] = useState(false);
  const formats = [
    ["coco", "COCO JSON", "Boxes and polygon masks. Works with Detectron2, MMDetection and pycocotools."],
    ["yolo-seg", "YOLO segmentation", "Normalised polygons with a data.yaml and a train/val split, ready for Ultralytics."],
    ["yolo-det", "YOLO detection", "Normalised boxes with a data.yaml and a train/val split."],
    ["voc", "Pascal VOC", "One XML file of boxes per image."],
  ];
  return (
    <div className="stack">
      <p className="muted">Each download is a zip with the images and the labels, so the dataset works without LabelLoop.</p>
      <label className="row small">
        <input type="checkbox" checked={inc} onChange={(e) => setInc(e.target.checked)} />
        Include images that are not marked as labelled yet ({project.counts.new + project.counts.skipped})
      </label>
      <table className="data">
        <tbody>
          {formats.map(([k, name, desc]) => (
            <tr key={k}>
              <td style={{ width: 200 }}><b>{name}</b></td>
              <td className="muted small">{desc}</td>
              <td className="num"><a className="btn" href={api.exportUrl(project.id, k, inc)}>Download {name}</a></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function SettingsTab({ project, onSaved, onDeleted }: { project: Project; onSaved: (p: Project) => void; onDeleted: () => void }) {
  const [name, setName] = useState(project.name);
  const [classes, setClasses] = useState<ClassInput[]>(project.classes.map((c) => ({ id: c.id, name: c.name, prompt: c.prompt, color: c.color })));
  const [every, setEvery] = useState(project.auto_train_every);
  const [order, setOrder] = useState(project.order_strategy);
  const [study, setStudy] = useState(project.study_mode);
  const [err, setErr] = useState<string | null>(null);
  const save = async () => {
    setErr(null);
    try {
      onSaved(await api.patchProject(project.id, { name, classes: classes.filter((c) => c.name.trim()), auto_train_every: every, order_strategy: order, study_mode: study }));
    } catch (e) {
      setErr((e as Error).message);
    }
  };
  return (
    <div className="stack" style={{ gap: "1.5rem", maxWidth: 820 }}>
      <label className="field">Project name<input value={name} onChange={(e) => setName(e.target.value)} /></label>
      <div className="stack">
        <h3>Classes and prompts</h3>
        <p className="small muted">Changing a prompt re-runs the zero-shot model on images that are not labelled yet.</p>
        <ClassEditor classes={classes} onChange={setClasses} />
        {project.counts.total > 0 && (
          <ClassSuggestions projectId={project.id} addLabel="Add to the list"
            onAdd={(names) => setClasses([...classes.filter((c) => c.name.trim()), ...names.map((n) => ({ name: n, prompt: "" }))])} />
        )}
      </div>
      <div className="form-grid">
        <label className="field">
          Retrain automatically every
          <select value={every} onChange={(e) => setEvery(Number(e.target.value))}>
            <option value={0}>Never (train by hand)</option>
            {[10, 25, 50, 100].map((n) => <option key={n} value={n}>{n} newly labelled images</option>)}
          </select>
        </label>
        <label className="field">
          Image order
          <select value={order} onChange={(e) => setOrder(e.target.value as Project["order_strategy"])}>
            <option value="uncertainty">Most uncertain first (active learning)</option>
            <option value="sequential">Upload order</option>
            <option value="random">Random</option>
          </select>
        </label>
      </div>
      <label className="row small">
        <input type="checkbox" checked={study} onChange={(e) => setStudy(e.target.checked)} />
        User-study mode: alternate images between manual and AI-assisted labelling, balanced across annotators
      </label>
      {err && <div className="error">{err}</div>}
      <div className="row" style={{ justifyContent: "space-between" }}>
        <button className="primary" onClick={save}>Save settings</button>
        <button className="danger" onClick={async () => { if (confirm(`Delete "${project.name}" and all its images and labels? This cannot be undone.`)) { await api.deleteProject(project.id); onDeleted(); } }}>
          Delete project
        </button>
      </div>
    </div>
  );
}
