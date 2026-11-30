import { ReactNode, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, getParticipant, Health, setParticipant } from "../api";

export function TopBar({ children }: { children?: ReactNode }) {
  const [health, setHealth] = useState<Health | null>(null);
  const [who, setWho] = useState(getParticipant());
  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
  }, []);
  return (
    <header className="topbar">
      <Link to="/" className="brand" aria-label="LabelLoop home">
        <span className="brand-mark" aria-hidden />
        LabelLoop
      </Link>
      <nav className="crumbs">{children}</nav>
      <span className="spacer" />
      {health && (
        <span className="small muted" title={`Zero-shot: ${health.models.zero_shot} · Segmenter: ${health.models.segmenter} · Learner: ${health.models.learner}`}>
          {health.models.device === "cpu" ? "CPU" : "GPU"} · {health.models.zero_shot}
        </span>
      )}
      <label className="row small muted" title="Your annotator name. Effort is logged per annotator, which the user study needs.">
        Annotator
        <input
          value={who}
          onChange={(e) => setWho(e.target.value)}
          onBlur={() => setParticipant(who.trim() || "default")}
          style={{ width: 110, padding: "0.25rem 0.5rem" }}
        />
      </label>
    </header>
  );
}

export function Toast({ msg, bad, onDone }: { msg: string | null; bad?: boolean; onDone: () => void }) {
  useEffect(() => {
    if (!msg) return;
    const t = setTimeout(onDone, 3500);
    return () => clearTimeout(t);
  }, [msg, onDone]);
  if (!msg) return null;
  return (
    <div className={`toast${bad ? " bad" : ""}`} role="status">
      {msg}
    </div>
  );
}

export function ClassEditor({
  classes,
  onChange,
}: {
  classes: { id?: number; name: string; prompt: string; color?: string }[];
  onChange: (c: { id?: number; name: string; prompt: string; color?: string }[]) => void;
}) {
  const palette = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#469990"];
  const set = (i: number, patch: Partial<(typeof classes)[number]>) =>
    onChange(classes.map((c, j) => (j === i ? { ...c, ...patch } : c)));
  return (
    <div className="class-editor">
      <div className="class-row small muted">
        <span />
        <span>Class name (exported)</span>
        <span>What the AI should look for</span>
        <span />
      </div>
      {classes.map((c, i) => (
        <div className="class-row" key={i}>
          <input type="color" value={c.color || palette[i % palette.length]} onChange={(e) => set(i, { color: e.target.value })} aria-label={`Colour for class ${i + 1}`} />
          <input value={c.name} onChange={(e) => set(i, { name: e.target.value })} placeholder="e.g. car" aria-label={`Name of class ${i + 1}`} />
          <input value={c.prompt} onChange={(e) => set(i, { prompt: e.target.value })} placeholder="e.g. a car on the road (optional)" aria-label={`AI prompt for class ${i + 1}`} />
          <button className="ghost" onClick={() => onChange(classes.filter((_, j) => j !== i))} disabled={classes.length <= 1} aria-label={`Remove class ${i + 1}`}>
            ✕
          </button>
        </div>
      ))}
      <div>
        <button onClick={() => onChange([...classes, { name: "", prompt: "", color: palette[classes.length % palette.length] }])}>Add class</button>
      </div>
    </div>
  );
}
