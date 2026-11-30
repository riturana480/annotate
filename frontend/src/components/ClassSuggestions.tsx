import { useEffect, useRef, useState } from "react";
import { api } from "../api";

export type ClassSuggestion = {
  name: string;
  images: number;
  objects: number;
  mean_conf: number;
  score: number;
  example: { image_id: number | null; bbox: number[] } | null;
};

/** A small crop of the image region the suggestion came from, so the user sees what a name refers to. */
function Crop({ imageId, bbox }: { imageId: number; bbox: number[] }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const img = new Image();
    img.onload = () => {
      const c = ref.current;
      if (!c) return;
      const [x, y, w, h] = bbox;
      const side = Math.max(w, h) * 1.15;
      const cx = x + w / 2;
      const cy = y + h / 2;
      const ctx = c.getContext("2d");
      if (!ctx) return;
      ctx.fillStyle = "#e9edf2";
      ctx.fillRect(0, 0, c.width, c.height);
      ctx.drawImage(img, cx - side / 2, cy - side / 2, side, side, 0, 0, c.width, c.height);
    };
    img.src = api.fileUrl(imageId);
  }, [imageId, bbox]);
  return <canvas ref={ref} width={56} height={56} className="suggest-crop" aria-hidden />;
}

/**
 * "Suggest classes from my images": a prompt-free open-vocabulary model looks at a sample of the
 * project's images and proposes object names; the user ticks the ones they want.
 */
export function ClassSuggestions({ projectId, onAdd, addLabel = "Add selected classes" }: {
  projectId: number;
  onAdd: (names: string[]) => void | Promise<void>;
  addLabel?: string;
}) {
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [res, setRes] = useState<{ sampled: number; suggestions: ClassSuggestion[] } | null>(null);
  const [picked, setPicked] = useState<Set<string>>(new Set());

  const run = async () => {
    setBusy(true);
    setErr(null);
    try {
      const r = await api.suggestClasses(projectId);
      setRes(r);
      // pre-tick names that recur in at least a quarter of the sampled images
      setPicked(new Set(r.suggestions.filter((s) => s.images >= Math.max(2, r.sampled / 4)).map((s) => s.name)));
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const toggle = (n: string) => setPicked((p) => {
    const q = new Set(p);
    if (q.has(n)) q.delete(n);
    else q.add(n);
    return q;
  });

  return (
    <div className="stack" style={{ gap: "0.6rem" }}>
      <div className="row">
        <button onClick={run} disabled={busy}>{busy ? "Looking at your images…" : res ? "Suggest again" : "Suggest classes from my images"}</button>
        <span className="small muted">An AI with a vocabulary of about 4,600 object names looks at up to 24 of your images.</span>
      </div>
      {err && <div className="error">{err}</div>}
      {res && res.suggestions.length === 0 && <span className="small muted">No recurring objects found. Type your classes instead.</span>}
      {res && res.suggestions.length > 0 && (
        <>
          <div className="suggest-list">
            {res.suggestions.map((s) => (
              <label key={s.name} className={`suggest-item${picked.has(s.name) ? " on" : ""}`}>
                <input type="checkbox" checked={picked.has(s.name)} onChange={() => toggle(s.name)} />
                {s.example?.image_id ? <Crop imageId={s.example.image_id} bbox={s.example.bbox} /> : <span className="suggest-crop" />}
                <span>
                  <b>{s.name}</b>
                  <span className="small muted"> in {s.images} of {res.sampled} images · {s.objects} found</span>
                </span>
              </label>
            ))}
          </div>
          <div className="row">
            <button className="primary" disabled={!picked.size} onClick={() => onAdd(res.suggestions.filter((s) => picked.has(s.name)).map((s) => s.name))}>
              {addLabel} ({picked.size})
            </button>
            <span className="small muted">You can rename them or change what the AI looks for afterwards.</span>
          </div>
        </>
      )}
    </div>
  );
}
