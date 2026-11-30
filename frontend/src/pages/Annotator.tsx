import Konva from "konva";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Circle, Image as KImage, Layer, Line, Rect, Stage } from "react-konva";
import { useNavigate, useParams } from "react-router-dom";
import { api, getParticipant, ImageMeta, modelLabel, Polygons, Proposal, Source, UiEvent } from "../api";
import { Toast } from "../components/Shell";

type Tool = "select" | "sam" | "box" | "polygon";
type Obj = { key: string; class_id: number; polygons: Polygons; bbox: number[]; source: Source; score: number | null; unchanged: boolean };
type Prop = Proposal & { key: string; state: "pending" | "accepted" | "rejected" };
type Snapshot = { objs: Obj[]; props: Prop[] };
type View = { scale: number; x: number; y: number };
type SamState = { points: { x: number; y: number; l: 0 | 1 }[]; box: number[] | null; preview: Polygons | null; fromProposal: string | null };

const AI = "#f2c230";
const alphaHex = (a: number) => Math.round(Math.max(0, Math.min(1, a)) * 255).toString(16).padStart(2, "0");
const EMPTY_SAM: SamState = { points: [], box: null, preview: null, fromProposal: null };
let keySeq = 0;
const newKey = () => `k${++keySeq}`;

function bboxOf(polys: Polygons): number[] {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const r of polys) for (let i = 0; i < r.length; i += 2) {
    x0 = Math.min(x0, r[i]); x1 = Math.max(x1, r[i]); y0 = Math.min(y0, r[i + 1]); y1 = Math.max(y1, r[i + 1]);
  }
  return Number.isFinite(x0) ? [x0, y0, x1 - x0, y1 - y0] : [0, 0, 0, 0];
}
const rect = (x0: number, y0: number, x1: number, y1: number) => [[x0, y0, x1, y0, x1, y1, x0, y1]];

function useHtmlImage(src: string | null) {
  const [img, setImg] = useState<HTMLImageElement | null>(null);
  useEffect(() => {
    setImg(null);
    if (!src) return;
    const i = new window.Image();
    i.onload = () => setImg(i);
    i.src = src;
  }, [src]);
  return img;
}

const ICONS: Record<Tool, JSX.Element> = {
  select: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M5 3l14 8-6 2-2 6z" /></svg>,
  sam: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M12 3v4M12 17v4M3 12h4M17 12h4" /><circle cx="12" cy="12" r="3" fill="currentColor" /></svg>,
  box: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><rect x="4" y="6" width="16" height="12" rx="1" /></svg>,
  polygon: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M4 8l7-5 9 6-3 11H7z" /></svg>,
};

export default function Annotator() {
  const pid = Number(useParams().pid);
  const iid = Number(useParams().iid);
  const nav = useNavigate();
  const participant = useMemo(getParticipant, []);

  const [meta, setMeta] = useState<ImageMeta | null>(null);
  const [objs, setObjs] = useState<Obj[]>([]);
  const [props, setProps] = useState<Prop[]>([]);
  const [modelKey, setModelKey] = useState<string | null>(null);
  const [nExamples, setNExamples] = useState(0);
  const [tool, setTool] = useState<Tool>("sam");
  const [activeClass, setActiveClass] = useState<number | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [sam, setSam] = useState<SamState>(EMPTY_SAM);
  const [samBusy, setSamBusy] = useState(false);
  const [poly, setPoly] = useState<number[]>([]);
  const [drag, setDrag] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(null);
  const [cursor, setCursor] = useState<{ x: number; y: number } | null>(null);
  const [view, setView] = useState<View>({ scale: 1, x: 0, y: 0 });
  const [size, setSize] = useState({ w: 800, h: 600 });
  const [conf, setConf] = useState<number>(() => Number(localStorage.getItem("ll-conf") ?? 0.1));
  // display only (never changes the stored image): helps with dark, low-contrast or medical images
  const [brightness, setBrightness] = useState(0);
  const [contrast, setContrast] = useState(0);
  const [fillAlpha, setFillAlpha] = useState(0.22);
  const [showLabels, setShowLabels] = useState(true);
  const [classFilter, setClassFilter] = useState("");
  const imgRef = useRef<Konva.Image>(null);
  const [loadingProps, setLoadingProps] = useState(false);
  const [saving, setSaving] = useState(false);
  const [toast, setToast] = useState<{ msg: string; bad?: boolean } | null>(null);

  const wrapRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<Konva.Stage>(null);
  const events = useRef<UiEvent[]>([]);
  const t0 = useRef(performance.now());
  const history = useRef<Snapshot[]>([]);
  const future = useRef<Snapshot[]>([]);
  const panning = useRef<{ sx: number; sy: number; vx: number; vy: number } | null>(null);
  const spaceDown = useRef(false);
  const samReq = useRef(0);
  const downAt = useRef<{ x: number; y: number; sx: number; sy: number; button: number; shift: boolean } | null>(null);

  const img = useHtmlImage(meta ? api.fileUrl(meta.id) : null);
  useEffect(() => {
    // Konva filters work on a cached bitmap; re-cache when the image or the adjustment changes
    const node = imgRef.current;
    if (!node || !img) return;
    if (brightness || contrast) node.cache({ pixelRatio: 1 });
    else node.clearCache();
    node.getLayer()?.batchDraw();
  }, [img, brightness, contrast]);
  const assisted = meta?.mode === "assisted";
  const classes = meta?.classes ?? [];
  const colorOf = useCallback((cid: number) => classes.find((c) => c.id === cid)?.color ?? "#999", [classes]);
  const nameOf = useCallback((cid: number) => classes.find((c) => c.id === cid)?.name ?? "?", [classes]);

  const log = useCallback((type: string, payload: Record<string, unknown> = {}) => {
    events.current.push({ type, t_ms: Math.round(performance.now() - t0.current), payload });
  }, []);

  // ------------------------------------------------------------------ load image + proposals
  useEffect(() => {
    let cancelled = false;
    setMeta(null); setObjs([]); setProps([]); setSelected(null); setSam(EMPTY_SAM); setPoly([]); setModelKey(null);
    history.current = []; future.current = []; events.current = [];
    api.image(iid, participant).then(async (m) => {
      if (cancelled) return;
      setMeta(m);
      setActiveClass((c) => (c && m.classes.some((k) => k.id === c) ? c : m.classes[0]?.id ?? null));
      setTool(m.mode === "assisted" ? "sam" : "polygon");
      // box-only labels (imported detection datasets) are shown and edited as 4-corner polygons
      setObjs(m.annotations.map((a) => ({
        ...a,
        polygons: a.polygons?.length ? a.polygons : rect(a.bbox[0], a.bbox[1], a.bbox[0] + a.bbox[2], a.bbox[1] + a.bbox[3]),
        key: newKey(),
      })));
      if (m.mode === "assisted" && (m.status !== "done" || m.study_mode)) {
        setLoadingProps(true);
        try {
          const r = await api.proposals(iid, participant);
          if (cancelled) return;
          setModelKey(r.model_key);
          setNExamples(r.n_example_images ?? 0);
          setProps(r.proposals.map((p) => ({ ...p, key: newKey(), state: "pending" })));
        } catch (e) {
          setToast({ msg: `Suggestions unavailable: ${(e as Error).message}`, bad: true });
        } finally {
          setLoadingProps(false);
        }
      }
    }).catch((e) => setToast({ msg: (e as Error).message, bad: true }));
    return () => { cancelled = true; };
  }, [iid, participant]);

  // session clock starts when the picture is visible
  useEffect(() => {
    if (!img || !meta) return;
    t0.current = performance.now();
    events.current = [{ type: "session_start", t_ms: 0, payload: { mode: meta.mode } }];
  }, [img, meta]);

  // prefetch the next image so "submit & next" feels instant
  useEffect(() => {
    if (!meta) return;
    api.next(pid, meta.id).then((r) => { if (r.image_id) new window.Image().src = api.fileUrl(r.image_id); }).catch(() => undefined);
  }, [meta, pid]);

  // ------------------------------------------------------------------ viewport
  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const fit = useCallback(() => {
    if (!meta) return;
    const s = Math.min(size.w / meta.width, size.h / meta.height) * 0.96;
    setView({ scale: s, x: (size.w - meta.width * s) / 2, y: (size.h - meta.height * s) / 2 });
  }, [meta, size]);
  useEffect(fit, [fit]);

  const toImage = (p: { x: number; y: number }) => ({ x: (p.x - view.x) / view.scale, y: (p.y - view.y) / view.scale });
  const clampPt = (p: { x: number; y: number }) =>
    meta ? { x: Math.min(Math.max(p.x, 0), meta.width), y: Math.min(Math.max(p.y, 0), meta.height) } : p;

  // ------------------------------------------------------------------ history
  const snapshot = () => { history.current.push({ objs, props }); if (history.current.length > 200) history.current.shift(); future.current = []; };
  const undo = () => {
    const s = history.current.pop();
    if (!s) return;
    future.current.push({ objs, props });
    setObjs(s.objs); setProps(s.props); setSelected(null); log("undo");
  };
  const redo = () => {
    const s = future.current.pop();
    if (!s) return;
    history.current.push({ objs, props });
    setObjs(s.objs); setProps(s.props); log("redo");
  };

  const visibleProps = props.filter((p) => p.state === "pending" && p.score >= conf);

  // ------------------------------------------------------------------ proposal actions
  const accept = (keys: string[], bulk = false) => {
    const chosen = props.filter((p) => keys.includes(p.key) && p.state === "pending");
    if (!chosen.length) return;
    snapshot();
    const src: Source = modelKey?.startsWith("learner") ? "learner" : "zero_shot";
    setProps((ps) => ps.map((p) => (keys.includes(p.key) ? { ...p, state: "accepted" } : p)));
    setObjs((os) => [
      ...os,
      ...chosen.map((p) => ({
        key: newKey(), class_id: p.class_id,
        polygons: p.polygons.length ? p.polygons : rect(p.bbox[0], p.bbox[1], p.bbox[0] + p.bbox[2], p.bbox[1] + p.bbox[3]),
        bbox: p.bbox, source: src, score: p.score, unchanged: true,
      })),
    ]);
    setSelected(null);
    log(bulk ? "proposal_accept_all" : "proposal_accept", { n: chosen.length });
  };
  const reject = (key: string) => {
    snapshot();
    setProps((ps) => ps.map((p) => (p.key === key ? { ...p, state: "rejected" } : p)));
    setSelected(null);
    log("proposal_reject");
  };
  const refine = (key: string) => {
    const p = props.find((q) => q.key === key);
    if (!p) return;
    setTool("sam");
    const box = [p.bbox[0], p.bbox[1], p.bbox[0] + p.bbox[2], p.bbox[1] + p.bbox[3]];
    setSam({ points: [], box, preview: p.polygons.length ? p.polygons : null, fromProposal: key });
    setActiveClass(p.class_id);
    log("sam_box", { from_proposal: true });
    runSam([], box);
  };

  // ------------------------------------------------------------------ SAM
  const runSam = async (points: SamState["points"], box: number[] | null) => {
    if (!points.length && !box) { setSam((s) => ({ ...s, preview: null })); return; }
    const req = ++samReq.current;
    setSamBusy(true);
    try {
      const r = await api.segment(iid, participant, { points: points.map((p) => [p.x, p.y]), labels: points.map((p) => p.l), box });
      if (req !== samReq.current) return; // a newer click superseded this one
      setSam((s) => ({ ...s, preview: r.polygons.length ? r.polygons : null }));
      if (!r.polygons.length) setToast({ msg: "No object found there. Try a click nearer its centre, or draw a box." });
    } catch (e) {
      setToast({ msg: (e as Error).message, bad: true });
    } finally {
      if (req === samReq.current) setSamBusy(false);
    }
  };
  const confirmSam = () => {
    if (!sam.preview || activeClass === null) return;
    snapshot();
    if (sam.fromProposal) setProps((ps) => ps.map((p) => (p.key === sam.fromProposal ? { ...p, state: "rejected" } : p)));
    setObjs((os) => [...os, { key: newKey(), class_id: activeClass, polygons: sam.preview!, bbox: bboxOf(sam.preview!), source: "sam", score: null, unchanged: false }]);
    log("sam_confirm", { clicks: sam.points.length, box: !!sam.box, refined: !!sam.fromProposal });
    setSam(EMPTY_SAM);
  };

  // ------------------------------------------------------------------ manual drawing
  const closePolygon = () => {
    if (poly.length < 6 || activeClass === null) return;
    snapshot();
    setObjs((os) => [...os, { key: newKey(), class_id: activeClass, polygons: [poly], bbox: bboxOf([poly]), source: "manual", score: null, unchanged: false }]);
    log("poly_close", { vertices: poly.length / 2 });
    setPoly([]);
  };

  const deleteObj = (key: string) => {
    snapshot();
    setObjs((os) => os.filter((o) => o.key !== key));
    setSelected(null);
    log("delete");
  };
  const setClassOf = (key: string, cid: number) => {
    if (objs.some((o) => o.key === key)) {
      snapshot();
      setObjs((os) => os.map((o) => (o.key === key ? { ...o, class_id: cid, unchanged: false } : o)));
      log("class_change");
    } else if (props.some((p) => p.key === key)) {
      setProps((ps) => ps.map((p) => (p.key === key ? { ...p, class_id: cid } : p)));
      log("class_change", { proposal: true });
    }
  };

  // ------------------------------------------------------------------ submit
  const submit = async (status: "done" | "skipped") => {
    if (!meta || saving) return;
    setSaving(true);
    log(status === "done" ? "session_submit" : "session_skip");
    try {
      const shown = props.filter((p) => p.score >= conf).length;
      const res = await api.save(iid, {
        annotations: objs.map(({ class_id, polygons, bbox, source, score, unchanged }) => ({ class_id, polygons, bbox, source, score, unchanged })),
        status,
        session: { participant, mode: meta.mode, model_key: meta.mode === "assisted" ? modelKey : null, n_proposals: meta.mode === "assisted" ? shown : 0, events: events.current },
      });
      if (res.auto_train_job) setToast({ msg: "Enough new labels: the model is retraining in the background." });
      const { image_id } = await api.next(pid, iid);
      if (image_id) nav(`/projects/${pid}/annotate/${image_id}`);
      else nav(`/projects/${pid}`);
    } catch (e) {
      setToast({ msg: `Not saved: ${(e as Error).message}`, bad: true });
    } finally {
      setSaving(false);
    }
  };

  // ------------------------------------------------------------------ pointer handling
  const onMouseDown = (e: Konva.KonvaEventObject<MouseEvent>) => {
    const st = stageRef.current;
    const pos = st?.getPointerPosition();
    if (!pos || !meta) return;
    if (e.evt.button === 1 || spaceDown.current) {
      panning.current = { sx: pos.x, sy: pos.y, vx: view.x, vy: view.y };
      return;
    }
    const p = clampPt(toImage(pos));
    downAt.current = { ...p, sx: pos.x, sy: pos.y, button: e.evt.button, shift: e.evt.shiftKey };
    if (tool === "box" || tool === "sam") setDrag({ x0: p.x, y0: p.y, x1: p.x, y1: p.y });
  };
  const onMouseMove = () => {
    const pos = stageRef.current?.getPointerPosition();
    if (!pos) return;
    if (panning.current) {
      const pn = panning.current;
      setView((v) => ({ ...v, x: pn.vx + pos.x - pn.sx, y: pn.vy + pos.y - pn.sy }));
      return;
    }
    const p = clampPt(toImage(pos));
    setCursor(p);
    if (drag && downAt.current) setDrag({ ...drag, x1: p.x, y1: p.y });
  };
  const onMouseUp = (e: Konva.KonvaEventObject<MouseEvent>) => {
    if (panning.current) { panning.current = null; return; }
    const d = downAt.current;
    downAt.current = null;
    const pos = stageRef.current?.getPointerPosition();
    if (!d || !pos || !meta) { setDrag(null); return; }
    const p = clampPt(toImage(pos));
    const moved = Math.hypot(pos.x - d.sx, pos.y - d.sy) > 6;
    const box = [Math.min(d.x, p.x), Math.min(d.y, p.y), Math.max(d.x, p.x), Math.max(d.y, p.y)];
    setDrag(null);

    if (tool === "box" && moved && activeClass !== null) {
      snapshot();
      setObjs((os) => [...os, { key: newKey(), class_id: activeClass, polygons: rect(box[0], box[1], box[2], box[3]), bbox: [box[0], box[1], box[2] - box[0], box[3] - box[1]], source: "manual", score: null, unchanged: false }]);
      log("box_draw");
    } else if (tool === "sam") {
      if (moved) {
        const next = { ...sam, box, points: [] as SamState["points"] };
        setSam(next);
        log("sam_box");
        runSam(next.points, box);
      } else {
        const l: 0 | 1 = d.button === 2 || d.shift || e.evt.altKey ? 0 : 1;
        const points = [...sam.points, { x: d.x, y: d.y, l }];
        setSam({ ...sam, points });
        log("sam_click", { positive: l === 1 });
        runSam(points, sam.box);
      }
    } else if (tool === "polygon" && !moved) {
      if (poly.length >= 6 && Math.hypot(d.x - poly[0], d.y - poly[1]) * view.scale < 10) { closePolygon(); return; }
      setPoly((pts) => [...pts, d.x, d.y]);
      log("poly_vertex");
    } else if (tool === "select" && e.target === e.target.getStage()) {
      setSelected(null);
    }
  };
  const onWheel = (e: Konva.KonvaEventObject<WheelEvent>) => {
    e.evt.preventDefault();
    const pos = stageRef.current?.getPointerPosition();
    if (!pos) return;
    const factor = e.evt.deltaY < 0 ? 1.15 : 1 / 1.15;
    setView((v) => {
      const scale = Math.min(Math.max(v.scale * factor, 0.05), 40);
      const ix = (pos.x - v.x) / v.scale, iy = (pos.y - v.y) / v.scale;
      return { scale, x: pos.x - ix * scale, y: pos.y - iy * scale };
    });
  };

  // ------------------------------------------------------------------ keyboard
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t && (t.tagName === "INPUT" || t.tagName === "SELECT" || t.tagName === "TEXTAREA")) return;
      const k = e.key.toLowerCase();
      const mod = e.ctrlKey || e.metaKey;
      if (k === " ") { spaceDown.current = true; e.preventDefault(); return; }
      if (mod && k === "z") { e.preventDefault(); e.shiftKey ? redo() : undo(); return; }
      if (mod && k === "y") { e.preventDefault(); redo(); return; }
      if ((mod && k === "enter") || (k === "d" && !mod)) { e.preventDefault(); submit("done"); return; }
      if (k === "enter") {
        if (tool === "sam" && sam.preview) confirmSam();
        else if (tool === "polygon") closePolygon();
        return;
      }
      if (k === "escape") { setSam(EMPTY_SAM); setPoly([]); setSelected(null); return; }
      if (/^[1-9]$/.test(k)) {
        const c = classes[Number(k) - 1];
        if (!c) return;
        setActiveClass(c.id);
        if (selected) setClassOf(selected, c.id);
        return;
      }
      if (k === "v") setTool("select");
      if (k === "s" && assisted) setTool("sam");
      if (k === "b") setTool("box");
      if (k === "p") setTool("polygon");
      if (k === "f") fit();
      if (k === "h") setShowLabels((v) => !v);
      if (k === "backspace" && tool === "polygon" && poly.length) { setPoly((p) => p.slice(0, -2)); log("undo", { vertex: true }); return; }
      if (k === "backspace" && tool === "sam" && sam.points.length) {
        const pts = sam.points.slice(0, -1);
        setSam({ ...sam, points: pts }); runSam(pts, sam.box); log("undo", { click: true }); return;
      }
      if (!assisted) return;
      if (k === "a" && e.shiftKey) { accept(visibleProps.map((p) => p.key), true); return; }
      if (k === "a") {
        const target = props.find((p) => p.key === selected && p.state === "pending") ?? [...visibleProps].sort((a, b) => b.score - a.score)[0];
        if (target) accept([target.key]);
        return;
      }
      if (k === "tab") {
        e.preventDefault();
        if (!visibleProps.length) return;
        const i = visibleProps.findIndex((p) => p.key === selected);
        setSelected(visibleProps[(i + 1) % visibleProps.length].key);
        setTool("select");
        return;
      }
      if (k === "r" && selected && props.some((p) => p.key === selected)) { refine(selected); return; }
      if ((k === "x" || k === "delete" || k === "backspace") && selected) {
        if (props.some((p) => p.key === selected && p.state === "pending")) reject(selected);
        else if (objs.some((o) => o.key === selected)) deleteObj(selected);
      }
    };
    const delKey = (e: KeyboardEvent) => {
      // object deletion in manual mode too
      const t = e.target as HTMLElement;
      if (t && (t.tagName === "INPUT" || t.tagName === "SELECT")) return;
      if (!assisted && (e.key === "Delete" || (e.key === "Backspace" && tool !== "polygon")) && selected) deleteObj(selected);
    };
    const up = (e: KeyboardEvent) => { if (e.key === " ") spaceDown.current = false; };
    window.addEventListener("keydown", down);
    window.addEventListener("keydown", delKey);
    window.addEventListener("keyup", up);
    return () => { window.removeEventListener("keydown", down); window.removeEventListener("keydown", delKey); window.removeEventListener("keyup", up); };
  });

  // ------------------------------------------------------------------ vertex editing
  const moveVertex = (okey: string, ring: number, vi: number, x: number, y: number) => {
    const p = clampPt({ x, y });
    snapshot();
    setObjs((os) => os.map((o) => {
      if (o.key !== okey) return o;
      const polygons = o.polygons.map((r, ri) => (ri === ring ? r.map((v, j) => (j === vi * 2 ? p.x : j === vi * 2 + 1 ? p.y : v)) : r));
      return { ...o, polygons, bbox: bboxOf(polygons), unchanged: false };
    }));
    log("edit_vertex");
  };
  const removeVertex = (okey: string, ring: number, vi: number) => {
    const o = objs.find((q) => q.key === okey);
    if (!o || o.polygons[ring].length <= 6) return;
    snapshot();
    setObjs((os) => os.map((q) => {
      if (q.key !== okey) return q;
      const polygons = q.polygons.map((r, ri) => (ri === ring ? r.filter((_, j) => Math.floor(j / 2) !== vi) : r));
      return { ...q, polygons, bbox: bboxOf(polygons), unchanged: false };
    }));
    log("edit_vertex", { removed: true });
  };

  // ------------------------------------------------------------------ render
  const sw = 2 / view.scale;
  const selObj = objs.find((o) => o.key === selected);
  const hint = !meta ? "" : tool === "sam"
    ? sam.preview ? "Enter to keep · click to add · right-click or Shift-click to remove a region · Esc to clear" : "Click an object, or drag a box around it"
    : tool === "polygon" ? (poly.length ? "Click to add points · click the first point or press Enter to close · Backspace removes the last" : "Click to place the first point")
    : tool === "box" ? "Drag to draw a box"
    : "Click a shape to select it · drag the white handles to fix the outline · Alt-click a handle to remove it";

  return (
    <div className="annotator">
      <div className="a-top">
        <button className="ghost" onClick={() => nav(`/projects/${pid}`)} aria-label="Back to project">← Project</button>
        {meta && (
          <>
            <span className="title small"><b>{meta.filename}</b> <span className="muted">· {meta.index + 1} of {meta.total}</span></span>
            {meta.status === "done" && <span className="badge ok">Labelled</span>}
            {assisted && modelKey && (
              <span
                className="badge ai"
                title={
                  nExamples
                    ? `Suggestions use your class prompts plus the objects you labelled in ${nExamples} image(s) as examples, so they adapt to your classes before any training.`
                    : "The model that made the dashed suggestions. Once you label an image, your objects are used as examples."
                }
              >
                {modelLabel(modelKey)}
                {modelKey === "zero_shot" && nExamples > 0 ? ` + ${nExamples} example${nExamples === 1 ? "" : "s"}` : ""}
              </span>
            )}
          </>
        )}
        <span className="spacer" />
        <button className="ghost" disabled={!meta?.prev_id} onClick={() => meta?.prev_id && nav(`/projects/${pid}/annotate/${meta.prev_id}`)}>Previous</button>
        <button className="ghost" disabled={!meta?.next_id} onClick={() => meta?.next_id && nav(`/projects/${pid}/annotate/${meta.next_id}`)}>Next</button>
        <button className="ghost" onClick={fit} title="Fit image (F)">Fit</button>
        <button className="ghost" title="Remove this image from the project" disabled={!meta}
          onClick={async () => {
            if (!meta || !window.confirm(`Remove ${meta.filename} and its labels from the project? This cannot be undone.`)) return;
            const next = meta.next_id ?? meta.prev_id;
            await api.deleteImage(meta.id);
            nav(next ? `/projects/${pid}/annotate/${next}` : `/projects/${pid}`);
          }}>Remove image</button>
      </div>

      <div className="tools" role="toolbar" aria-label="Tools">
        {(["select", "sam", "box", "polygon"] as Tool[]).map((t) => (
          <button key={t} className="tool" aria-pressed={tool === t} disabled={t === "sam" && !assisted} onClick={() => setTool(t)}
            title={{ select: "Select and edit (V)", sam: "Click to segment (S)", box: "Box (B)", polygon: "Polygon (P)" }[t]}>
            {ICONS[t]}
            <span>{{ select: "Edit", sam: "Click", box: "Box", polygon: "Poly" }[t]}</span>
          </button>
        ))}
      </div>

      <div className="stage-wrap" ref={wrapRef} onContextMenu={(e) => e.preventDefault()}
        style={{ cursor: tool === "select" ? "default" : "crosshair" }}>
        <Stage ref={stageRef} width={size.w} height={size.h} onMouseDown={onMouseDown} onMouseMove={onMouseMove} onMouseUp={onMouseUp}
          onMouseLeave={() => setCursor(null)} onWheel={onWheel}>
          <Layer x={view.x} y={view.y} scaleX={view.scale} scaleY={view.scale}>
            {img && (
              <KImage ref={imgRef} image={img} listening={false}
                filters={brightness || contrast ? [Konva.Filters.Brighten, Konva.Filters.Contrast] : []}
                brightness={brightness} contrast={contrast} />
            )}
            {showLabels && objs.map((o) => o.polygons.map((r, ri) => (
              <Line key={`${o.key}-${ri}`} points={r} closed stroke={colorOf(o.class_id)} strokeWidth={(selected === o.key ? 3 : 2) / view.scale}
                fill={colorOf(o.class_id) + alphaHex(selected === o.key ? Math.min(1, fillAlpha + 0.18) : fillAlpha)} listening={tool === "select"}
                onMouseDown={(e) => { if (tool === "select") { e.cancelBubble = true; setSelected(o.key); setActiveClass(o.class_id); } }} />
            )))}
            {assisted && visibleProps.map((p) => {
              const rings = p.polygons.length ? p.polygons : rect(p.bbox[0], p.bbox[1], p.bbox[0] + p.bbox[2], p.bbox[1] + p.bbox[3]);
              return rings.map((r, ri) => (
                <Line key={`${p.key}-${ri}`} points={r} closed stroke={selected === p.key ? "#ffffff" : AI} strokeWidth={(selected === p.key ? 3 : 2) / view.scale}
                  dash={[8 / view.scale, 5 / view.scale]} fill={selected === p.key ? "rgba(242,194,48,0.35)" : "rgba(242,194,48,0.12)"}
                  listening={tool === "select"}
                  onMouseDown={(e) => { if (tool === "select") { e.cancelBubble = true; setSelected(p.key); } }}
                  onDblClick={() => accept([p.key])} />
              ));
            })}
            {sam.preview && sam.preview.map((r, i) => (
              <Line key={`sam-${i}`} points={r} closed stroke="#42d4f4" strokeWidth={2.5 / view.scale} fill="rgba(66,212,244,0.3)" listening={false} />
            ))}
            {sam.box && (
              <Rect x={sam.box[0]} y={sam.box[1]} width={sam.box[2] - sam.box[0]} height={sam.box[3] - sam.box[1]} stroke="#42d4f4" strokeWidth={1.5 / view.scale} dash={[4 / view.scale, 3 / view.scale]} listening={false} />
            )}
            {sam.points.map((p, i) => (
              <Circle key={i} x={p.x} y={p.y} radius={5 / view.scale} fill={p.l ? "#3cb44b" : "#d64545"} stroke="#fff" strokeWidth={1.5 / view.scale} listening={false} />
            ))}
            {drag && (
              <Rect x={Math.min(drag.x0, drag.x1)} y={Math.min(drag.y0, drag.y1)} width={Math.abs(drag.x1 - drag.x0)} height={Math.abs(drag.y1 - drag.y0)}
                stroke={tool === "sam" ? "#42d4f4" : colorOf(activeClass ?? -1)} strokeWidth={sw} dash={[6 / view.scale, 4 / view.scale]} listening={false} />
            )}
            {poly.length > 0 && (
              <>
                <Line points={cursor ? [...poly, cursor.x, cursor.y] : poly} stroke={colorOf(activeClass ?? -1)} strokeWidth={sw} listening={false} />
                {Array.from({ length: poly.length / 2 }).map((_, i) => (
                  <Circle key={i} x={poly[i * 2]} y={poly[i * 2 + 1]} radius={(i === 0 ? 6 : 4) / view.scale} fill={i === 0 ? "#fff" : colorOf(activeClass ?? -1)} stroke="#17202a" strokeWidth={1 / view.scale} listening={false} />
                ))}
              </>
            )}
            {tool === "select" && selObj && selObj.polygons.map((r, ri) =>
              Array.from({ length: r.length / 2 }).map((_, vi) => (
                <Circle key={`${selObj.key}-${ri}-${vi}`} x={r[vi * 2]} y={r[vi * 2 + 1]} radius={5 / view.scale} fill="#fff" stroke="#17202a" strokeWidth={1.5 / view.scale} draggable
                  onMouseDown={(e) => { e.cancelBubble = true; if (e.evt.altKey) removeVertex(selObj.key, ri, vi); }}
                  onDragEnd={(e) => moveVertex(selObj.key, ri, vi, e.target.x(), e.target.y())} />
              )))}
          </Layer>
        </Stage>
        {(samBusy || loadingProps) && <div className="stage-busy">{loadingProps ? "Getting suggestions…" : "Segmenting…"}</div>}
        {hint && <div className="stage-hint">{hint}</div>}
      </div>

      <aside className="side">
        {meta?.study_mode && (
          <div className={`mode-banner ${meta.mode}`}>
            {meta.mode === "manual" ? "User study: label this image by hand (no AI)" : "User study: AI assistance is on for this image"}
          </div>
        )}
        <section>
          <h3>Class <span className="small muted">press 1–9</span></h3>
          {classes.length === 0 && (
            <p className="small muted">
              No classes yet. <a href={`/projects/${pid}`}>Add them in the project</a>, or let LabelLoop suggest them from your images.
            </p>
          )}
          {classes.length > 9 && (
            <input className="class-filter" value={classFilter} onChange={(e) => setClassFilter(e.target.value)}
              placeholder={`Find among ${classes.length} classes`} aria-label="Find a class" />
          )}
          <div className="class-pick">
            {classes.map((c, i) => (!classFilter || c.name.toLowerCase().includes(classFilter.toLowerCase())) && (
              <button key={c.id} aria-pressed={activeClass === c.id} onClick={() => { setActiveClass(c.id); if (selected) setClassOf(selected, c.id); }}>
                <span className="swatch" style={{ background: c.color }} />
                {c.name}
                {i < 9 && <kbd>{i + 1}</kbd>}
              </button>
            ))}
          </div>
        </section>

        {assisted && (meta?.status !== "done" || meta?.study_mode) && (
          <section>
            <h3>
              Suggestions <span className="small muted">{visibleProps.length} to review</span>
            </h3>
            <div className="conf-row">
              <span>Show above</span>
              <input type="range" min={0.05} max={0.95} step={0.05} value={conf} aria-label="Minimum confidence for suggestions"
                onChange={(e) => { const v = Number(e.target.value); setConf(v); localStorage.setItem("ll-conf", String(v)); }} />
              <span style={{ width: 34, textAlign: "right" }}>{Math.round(conf * 100)}%</span>
            </div>
            <div className="row" style={{ margin: "0.6rem 0" }}>
              <button className="small" disabled={!visibleProps.length} onClick={() => accept(visibleProps.map((p) => p.key), true)}>Accept all <kbd>⇧A</kbd></button>
            </div>
            <div className="obj-list">
              {visibleProps.sort((a, b) => b.score - a.score).map((p) => (
                <div key={p.key} className={`obj proposal${selected === p.key ? " sel" : ""}`} onClick={() => { setSelected(p.key); setTool("select"); }}>
                  <span className="swatch" style={{ background: colorOf(p.class_id) }} />
                  <span>{nameOf(p.class_id)} <span className="muted small">{Math.round(p.score * 100)}%</span></span>
                  <span className="acts">
                    <button className="ghost" title="Accept (A)" onClick={(e) => { e.stopPropagation(); accept([p.key]); }}>✓</button>
                    <button className="ghost" title="Refine with clicks (R)" onClick={(e) => { e.stopPropagation(); refine(p.key); }}>✎</button>
                    <button className="ghost" title="Reject (X)" onClick={(e) => { e.stopPropagation(); reject(p.key); }}>✕</button>
                  </span>
                </div>
              ))}
              {!loadingProps && visibleProps.length === 0 && <span className="small muted">Nothing left to review. Add anything the model missed with a click.</span>}
            </div>
          </section>
        )}

        <section>
          <h3>Labels <span className="small muted">{objs.length}</span></h3>
          <div className="obj-list">
            {objs.map((o) => (
              <div key={o.key} className={`obj${selected === o.key ? " sel" : ""}`} onClick={() => { setSelected(o.key); setTool("select"); }}>
                <span className="swatch" style={{ background: colorOf(o.class_id) }} />
                <span>
                  {nameOf(o.class_id)}{" "}
                  <span className="muted small">{o.source === "manual" ? "drawn" : o.source === "sam" ? "clicked" : o.source === "imported" ? "imported" : o.unchanged ? "suggested" : "suggested, edited"}</span>
                </span>
                <span className="acts">
                  <button className="ghost" title="Delete (Del)" onClick={(e) => { e.stopPropagation(); deleteObj(o.key); }}>✕</button>
                </span>
              </div>
            ))}
            {objs.length === 0 && <span className="small muted">No labels yet.</span>}
          </div>
        </section>

        <section>
          <h3>View <span className="small muted">display only</span></h3>
          <div className="view-controls">
            <label>Brightness<input type="range" min={-0.5} max={0.5} step={0.05} value={brightness} onChange={(e) => setBrightness(Number(e.target.value))} /></label>
            <label>Contrast<input type="range" min={-50} max={80} step={5} value={contrast} onChange={(e) => setContrast(Number(e.target.value))} /></label>
            <label>Label fill<input type="range" min={0} max={0.7} step={0.05} value={fillAlpha} onChange={(e) => setFillAlpha(Number(e.target.value))} /></label>
            <div className="row">
              <label className="row small"><input type="checkbox" checked={showLabels} onChange={(e) => setShowLabels(e.target.checked)} /> Show labels <kbd>H</kbd></label>
              {(brightness !== 0 || contrast !== 0) && <button className="ghost small" onClick={() => { setBrightness(0); setContrast(0); }}>Reset</button>}
            </div>
          </div>
        </section>

        <section>
          <h3>Shortcuts</h3>
          <div className="shortcuts">
            {assisted && <><kbd>A</kbd><span>accept best suggestion</span><kbd>Tab</kbd><span>next suggestion</span><kbd>R</kbd><span>refine selected suggestion</span><kbd>X</kbd><span>reject selected</span></>}
            <kbd>S B P V</kbd><span>click · box · polygon · edit</span>
            <kbd>Enter</kbd><span>keep shape</span>
            <kbd>Ctrl Z</kbd><span>undo</span>
            <kbd>Space</kbd><span>hold and drag to pan, scroll to zoom</span>
            <kbd>H</kbd><span>show or hide labels</span>
            <kbd>D</kbd><span>done, next image</span>
          </div>
        </section>

        <div className="foot">
          <button onClick={() => submit("skipped")} disabled={saving || !meta}>Skip</button>
          <button className="primary" onClick={() => submit("done")} disabled={saving || !meta}
            title={visibleProps.length ? `${visibleProps.length} unreviewed suggestions will be dropped` : undefined}>
            {saving ? "Saving…" : "Done, next image"} <kbd style={{ background: "transparent", color: "#fff", borderColor: "#9fb2f5" }}>D</kbd>
          </button>
        </div>
      </aside>
      <Toast msg={toast?.msg ?? null} bad={toast?.bad} onDone={() => setToast(null)} />
    </div>
  );
}
