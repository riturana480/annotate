import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, modelLabel, Project } from "../api";
import { ClassEditor, TopBar } from "../components/Shell";

/** Parse a pasted label list: one class per line, "name" or "name: what the AI should look for". */
export function parseLabelList(text: string): { name: string; prompt: string }[] {
  const seen = new Set<string>();
  const out: { name: string; prompt: string }[] = [];
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || line.startsWith("#")) continue;
    const i = line.indexOf(":");
    const name = (i >= 0 ? line.slice(0, i) : line).trim();
    const prompt = (i >= 0 ? line.slice(i + 1) : "").trim();
    if (!name || seen.has(name.toLowerCase())) continue;
    seen.add(name.toLowerCase());
    out.push({ name, prompt });
  }
  return out;
}

/** Class names from a COCO annotation file's "categories" (in id order), so an existing dataset's labels can be reused. */
function cocoCategories(json: unknown): { name: string; prompt: string }[] {
  const cats = (json as { categories?: { id: number; name: string }[] })?.categories;
  if (!Array.isArray(cats)) throw new Error("No \"categories\" list found in this file.");
  return [...cats].sort((a, b) => a.id - b.id).map((c) => ({ name: String(c.name), prompt: "" }));
}

export default function Projects() {
  const nav = useNavigate();
  const [projects, setProjects] = useState<Project[] | null>(null);
  const [creating, setCreating] = useState(false);
  const [name, setName] = useState("");
  const [classes, setClasses] = useState<{ name: string; prompt: string; color?: string }[]>([{ name: "", prompt: "" }]);
  const [study, setStudy] = useState(false);
  const [pasting, setPasting] = useState(false);
  const [pasteText, setPasteText] = useState("");
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api.projects().then(setProjects).catch((e) => setErr(e.message));
  }, []);

  const create = async () => {
    setErr(null);
    const cls = classes.filter((c) => c.name.trim());
    if (!name.trim()) {
      setErr("Give the project a name.");
      return;
    }
    try {
      const p = await api.createProject({ name: name.trim(), classes: cls, study_mode: study });
      nav(`/projects/${p.id}`);
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  return (
    <>
      <TopBar />
      <main className="page">
        <div className="projects-head">
          <div>
            <h1>Projects</h1>
            <p className="muted" style={{ marginTop: "0.4rem" }}>
              Each project has its own classes, images and a model that learns from your labels.
            </p>
          </div>
          {!creating && (
            <button className="primary" onClick={() => setCreating(true)}>
              New project
            </button>
          )}
        </div>

        {creating && (
          <div className="panel stack" style={{ marginBottom: "2rem" }}>
            <h2>New project</h2>
            <div className="form-grid">
              <label className="field">
                Project name
                <input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Street scenes, Product photos, Cell images" autoFocus />
              </label>
            </div>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <h3>Classes</h3>
              <div className="row">
                <button className="ghost small" onClick={() => setPasting((v) => !v)}>
                  Paste a label list
                </button>
                <label className="btn ghost small">
                  Copy labels from a COCO file
                  <input
                    type="file"
                    accept=".json,application/json"
                    hidden
                    onChange={async (e) => {
                      const f = e.target.files?.[0];
                      e.target.value = "";
                      if (!f) return;
                      try {
                        const cls = cocoCategories(JSON.parse(await f.text()));
                        if (cls.length) setClasses(cls);
                        setErr(null);
                      } catch (x) {
                        setErr(`Could not read classes from ${f.name}: ${(x as Error).message}`);
                      }
                    }}
                  />
                </label>
              </div>
            </div>
            {pasting && (
              <div className="stack" style={{ gap: "0.5rem" }}>
                <textarea
                  rows={6}
                  value={pasteText}
                  onChange={(e) => setPasteText(e.target.value)}
                  placeholder={"One class per line, optionally with what the AI should look for:\ncar: a car on the road\npedestrian: a person walking | a cyclist\ntraffic light"}
                  aria-label="Label list, one class per line"
                />
                <div className="row">
                  <button
                    onClick={() => {
                      const cls = parseLabelList(pasteText);
                      if (cls.length) {
                        setClasses(cls);
                        setPasting(false);
                      }
                    }}
                  >
                    Use these classes
                  </button>
                </div>
              </div>
            )}
            <p className="small muted">
              Your classes can be anything: objects, animals, products, regions in a scan. The prompt is what the zero-shot model searches for
              before it has seen any of your labels; describe the object the way you would to a person, and list alternatives with | (for
              example "car | van"). Leave it empty to use the class name. The class name is what gets exported. Not sure yet? Leave the classes
              empty, upload images, and LabelLoop suggests classes from them.
            </p>
            <ClassEditor classes={classes} onChange={setClasses} />
            <label className="row small">
              <input type="checkbox" checked={study} onChange={(e) => setStudy(e.target.checked)} />
              User-study mode: alternate images between manual and AI-assisted labelling, balanced across annotators
            </label>
            {err && <div className="error">{err}</div>}
            <div className="row">
              <button className="primary" onClick={create}>
                Create project
              </button>
              <button className="ghost" onClick={() => setCreating(false)}>
                Cancel
              </button>
            </div>
          </div>
        )}

        {err && !creating && <div className="error">{err}</div>}
        {projects && projects.length === 0 && !creating && (
          <div className="empty">
            <p style={{ margin: "0 auto 1rem" }}>No projects yet. Create one, upload images, and the AI starts suggesting labels.</p>
            <button className="primary" onClick={() => setCreating(true)}>
              New project
            </button>
          </div>
        )}
        {projects && projects.length > 0 && (
          <div className="project-list">
            {projects.map((p) => {
              const pct = p.counts.total ? p.counts.done / p.counts.total : 0;
              return (
                <Link key={p.id} to={`/projects/${p.id}`} className="project-item">
                  <div>
                    <h3>{p.name}</h3>
                    <div className="row small muted" style={{ marginTop: "0.3rem" }}>
                      {p.classes.map((c) => (
                        <span key={c.id} className="row" style={{ gap: "0.3rem" }}>
                          <span className="swatch" style={{ background: c.color }} />
                          {c.name}
                        </span>
                      ))}
                    </div>
                  </div>
                  <div className="stack" style={{ gap: "0.3rem" }}>
                    <span className="small muted">
                      {p.counts.done} of {p.counts.total} images labelled
                    </span>
                    <div className="progress">
                      <span style={{ width: `${pct * 100}%` }} />
                    </div>
                  </div>
                  <span className={`badge ${p.active_model === "zero_shot" ? "ai" : "ok"}`}>{modelLabel(p.active_model)}</span>
                </Link>
              );
            })}
          </div>
        )}
      </main>
    </>
  );
}
