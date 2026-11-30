// Small dependency-free SVG charts for the dashboard.
import { useEffect, useRef, useState } from "react";

function useWidth(initial = 560) {
  const ref = useRef<HTMLElement>(null);
  const [w, setW] = useState(initial);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setW(Math.max(280, el.clientWidth)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w] as const;
}

type Series = { name: string; color: string; dashed?: boolean; points: { x: number; y: number | null }[] };

export function LineChart({
  series,
  xLabel,
  yLabel,
  yMax,
  yFormat = (v) => v.toFixed(2),
  height = 220,
}: {
  series: Series[];
  xLabel: string;
  yLabel: string;
  yMax?: number;
  yFormat?: (v: number) => string;
  height?: number;
}) {
  const [ref, W] = useWidth();
  const H = height;
  const m = { l: 44, r: 12, t: 12, b: 36 };
  const pts = series.flatMap((s) => s.points.filter((p) => p.y !== null)) as { x: number; y: number }[];
  if (pts.length === 0) return <div className="empty small" ref={ref as React.RefObject<HTMLDivElement>}>No data yet</div>;
  const xs = pts.map((p) => p.x);
  const x0 = Math.min(...xs, 0);
  const x1 = Math.max(...xs, 1);
  const ymax = yMax ?? Math.max(...pts.map((p) => p.y), 1e-6) * 1.1;
  const sx = (x: number) => m.l + ((x - x0) / (x1 - x0 || 1)) * (W - m.l - m.r);
  const sy = (y: number) => H - m.b - (y / ymax) * (H - m.t - m.b);
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => f * ymax);
  const xticks = Array.from(new Set(xs)).sort((a, b) => a - b);
  const xt = xticks.length > 8 ? xticks.filter((_, i) => i % Math.ceil(xticks.length / 8) === 0) : xticks;
  return (
    <figure style={{ margin: 0 }} ref={ref as React.RefObject<HTMLElement>}>
      <svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${yLabel} by ${xLabel}`}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={m.l} x2={W - m.r} y1={sy(t)} y2={sy(t)} stroke="#e3e8ee" />
            <text x={m.l - 6} y={sy(t) + 4} textAnchor="end">
              {yFormat(t)}
            </text>
          </g>
        ))}
        {xt.map((x) => (
          <text key={x} x={sx(x)} y={H - m.b + 16} textAnchor="middle">
            {x}
          </text>
        ))}
        <text x={(W + m.l) / 2} y={H - 4} textAnchor="middle">
          {xLabel}
        </text>
        {series.map((s) => {
          const ps = s.points.filter((p) => p.y !== null) as { x: number; y: number }[];
          const d = ps.map((p, i) => `${i ? "L" : "M"}${sx(p.x)},${sy(p.y)}`).join("");
          return (
            <g key={s.name}>
              <path d={d} fill="none" stroke={s.color} strokeWidth={2.25} strokeDasharray={s.dashed ? "6 4" : undefined} />
              {ps.map((p, i) => (
                <circle key={i} cx={sx(p.x)} cy={sy(p.y)} r={3.5} fill="#fff" stroke={s.color} strokeWidth={2}>
                  <title>{`${s.name}: ${yFormat(p.y)} at ${xLabel} ${p.x}`}</title>
                </circle>
              ))}
            </g>
          );
        })}
      </svg>
      <figcaption className="legend">
        {series.map((s) => (
          <span key={s.name}>
            <svg width="22" height="8" aria-hidden>
              <line x1="0" x2="22" y1="4" y2="4" stroke={s.color} strokeWidth="2.5" strokeDasharray={s.dashed ? "5 3" : undefined} />
            </svg>
            {s.name}
          </span>
        ))}
        <span>{yLabel}</span>
      </figcaption>
    </figure>
  );
}

export function Bars({
  rows,
  format = (v) => v.toFixed(1),
}: {
  rows: { label: string; value: number | null | undefined; color: string; dashed?: boolean }[];
  format?: (v: number) => string;
}) {
  const max = Math.max(...rows.map((r) => r.value ?? 0), 1e-6);
  return (
    <div className="stack" style={{ gap: "0.5rem" }}>
      {rows.map((r) => (
        <div key={r.label} style={{ display: "grid", gridTemplateColumns: "130px 1fr 64px", gap: "0.6rem", alignItems: "center" }}>
          <span className="small">{r.label}</span>
          <div style={{ height: 18, background: "#eef1f4", borderRadius: 3, overflow: "hidden" }}>
            <div
              style={{
                width: `${((r.value ?? 0) / max) * 100}%`,
                height: "100%",
                background: r.dashed ? "var(--ai-soft)" : r.color,
                border: r.dashed ? `1.5px dashed ${r.color}` : undefined,
                boxSizing: "border-box",
              }}
            />
          </div>
          <span className="small" style={{ textAlign: "right", fontWeight: 600 }}>
            {r.value === null || r.value === undefined ? "–" : format(r.value)}
          </span>
        </div>
      ))}
    </div>
  );
}
