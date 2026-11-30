// Typed client for the LabelLoop REST API.

export type LabelClass = { id: number; name: string; prompt: string; color: string; order: number };

export type Project = {
  id: number;
  name: string;
  description: string;
  created_at: string;
  classes: LabelClass[];
  auto_train_every: number;
  order_strategy: "uncertainty" | "sequential" | "random";
  study_mode: boolean;
  active_model: string;
  counts: { total: number; done: number; new: number; skipped: number; annotations: number };
};

export type Polygons = number[][];
export type Source = "manual" | "zero_shot" | "learner" | "sam" | "imported";

export type Annotation = {
  id?: number;
  class_id: number;
  bbox: number[];
  polygons: Polygons;
  source: Source;
  score: number | null;
  unchanged: boolean;
};

export type ImageMeta = {
  id: number;
  project_id: number;
  filename: string;
  width: number;
  height: number;
  status: string;
  uncertainty: number | null;
  annotations: Annotation[];
  classes: LabelClass[];
  mode: "manual" | "assisted";
  study_mode: boolean;
  prev_id: number | null;
  next_id: number | null;
  index: number;
  total: number;
};

export type ImageRow = {
  id: number;
  filename: string;
  width: number;
  height: number;
  status: string;
  uncertainty: number | null;
  n_annotations: number;
};

export type Proposal = { class_id: number; bbox: number[]; polygons: Polygons; score: number };

export type Job = {
  id: number;
  kind: string;
  status: "queued" | "running" | "done" | "failed";
  progress: number;
  message: string;
  created_at: string;
  finished_at: string | null;
};

export type Metrics = Record<string, number | null | undefined>;

export type ModelVersion = {
  id: number;
  base_model: string;
  n_train_images: number;
  n_val_images: number;
  metrics: { learner?: Metrics; zero_shot?: Metrics; promoted?: boolean; epochs?: number; imgsz?: number; candidates?: Record<string, number | null> };
  created_at: string;
  active: boolean;
};

export type EffortSummary = {
  n_images: number;
  n_objects?: number;
  mean_seconds_per_image?: number;
  median_seconds_per_image?: number;
  seconds_per_object?: number | null;
  median_seconds_per_object?: number | null;
  actions_per_object?: number | null;
  total_actions?: number;
  proposal_acceptance?: number | null;
};

export type Stats = {
  project: Project;
  effort: {
    manual: EffortSummary;
    assisted: EffortSummary;
    time_saving_per_object: number | null;
    assisted_by_model: Record<string, EffortSummary>;
  };
  per_class: Record<string, number>;
  sources: Record<string, number>;
  timeline: { i: number; image_id: number; mode: string; model_key: string | null; seconds: number; objects: number; actions: number }[];
  learning_curve: {
    id: number;
    n_train: number;
    learner_mask_map50: number | null;
    learner_box_map50: number | null;
    zero_shot_mask_map50: number | null;
    zero_shot_box_map50: number | null;
  }[];
};

export type Health = {
  ok: boolean;
  models: { backend: string; device: string; zero_shot: string; segmenter: string; learner: string };
  config: Record<string, string | number>;
};

export type UiEvent = { type: string; t_ms: number; payload?: Record<string, unknown> };

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!r.ok) {
    let detail = r.statusText;
    try {
      const j = await r.json();
      detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch {
      /* not json */
    }
    throw new Error(detail || `Request failed (${r.status})`);
  }
  if (r.status === 204) return undefined as T;
  return r.json() as Promise<T>;
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export type ClassInput = { id?: number; name: string; prompt: string; color?: string };

export const api = {
  health: () => req<Health>("/api/health"),
  projects: () => req<Project[]>("/api/projects"),
  project: (id: number) => req<Project>(`/api/projects/${id}`),
  createProject: (b: {
    name: string;
    description?: string;
    classes: ClassInput[];
    auto_train_every?: number;
    order_strategy?: string;
    study_mode?: boolean;
  }) => req<Project>("/api/projects", json("POST", b)),
  patchProject: (id: number, b: Partial<Omit<Project, "classes">> & { classes?: ClassInput[] }) =>
    req<Project>(`/api/projects/${id}`, json("PATCH", b)),
  deleteProject: (id: number) => req<void>(`/api/projects/${id}`, { method: "DELETE" }),
  deleteImage: (id: number) => req<void>(`/api/images/${id}`, { method: "DELETE" }),
  zeroShotMode: (id: number) =>
    req<{ mode: "examples" | "text"; n_done: number; ap_text?: number | null; ap_examples?: number | null; n_checked?: number }>(
      `/api/projects/${id}/zero-shot-mode`,
    ),
  suggestClasses: (id: number) =>
    req<{ sampled: number; suggestions: import("./components/ClassSuggestions").ClassSuggestion[] }>(
      `/api/projects/${id}/class-suggestions`, { method: "POST" },
    ),
  upload: (id: number, files: File[]) => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    return req<{
      added: number;
      ids: number[];
      skipped: { file: string; error: string }[];
      imported?: { format: string | null; images: number; objects: number; new_classes: string[] };
    }>(
      `/api/projects/${id}/images`,
      { method: "POST", body: fd },
    );
  },
  images: (id: number, params: { status?: string; sort?: string; limit?: number; offset?: number }) => {
    const q = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => v !== undefined && v !== "" && q.set(k, String(v)));
    return req<{ total: number; items: ImageRow[] }>(`/api/projects/${id}/images?${q}`);
  },
  next: (id: number, after?: number) =>
    req<{ image_id: number | null }>(
      `/api/projects/${id}/next?participant=${encodeURIComponent(getParticipant())}${after ? `&after=${after}` : ""}`,
    ),
  image: (id: number, participant: string) =>
    req<ImageMeta>(`/api/images/${id}?participant=${encodeURIComponent(participant)}`),
  proposals: (id: number, participant: string, refresh = false) =>
    req<{ model_key: string; n_example_images?: number; proposals: Proposal[] }>(
      `/api/images/${id}/proposals?participant=${encodeURIComponent(participant)}${refresh ? "&refresh=true" : ""}`,
    ),
  segment: (id: number, participant: string, b: { points: number[][]; labels: number[]; box?: number[] | null }) =>
    req<{ polygons: Polygons; bbox: number[] | null; score: number }>(
      `/api/images/${id}/segment?participant=${encodeURIComponent(participant)}`,
      json("POST", b),
    ),
  save: (
    id: number,
    b: {
      annotations: Omit<Annotation, "id">[];
      status: "done" | "skipped" | "new";
      session?: { participant: string; mode: string; model_key: string | null; n_proposals: number; events: UiEvent[] };
    },
  ) => req<{ ok: boolean; status: string; auto_train_job: number | null }>(`/api/images/${id}/annotations`, json("PUT", b)),
  train: (id: number) => req<{ job_id: number }>(`/api/projects/${id}/train`, { method: "POST" }),
  prelabel: (id: number) => req<{ job_id: number }>(`/api/projects/${id}/prelabel`, { method: "POST" }),
  jobs: (id: number) => req<Job[]>(`/api/projects/${id}/jobs`),
  models: (id: number) => req<{ active: string; versions: ModelVersion[] }>(`/api/projects/${id}/models`),
  activate: (id: number, mid: number | "zero_shot") =>
    req<{ active: string }>(`/api/projects/${id}/models/${mid}/activate`, { method: "POST" }),
  stats: (id: number) => req<Stats>(`/api/projects/${id}/stats`),
  exportUrl: (id: number, format: string, includeUnfinished: boolean) =>
    `/api/projects/${id}/export?format=${format}&include_unfinished=${includeUnfinished}`,
  worklogsUrl: (id: number) => `/api/projects/${id}/worklogs.csv`,
  fileUrl: (id: number) => `/api/images/${id}/file`,
  thumbUrl: (id: number) => `/api/images/${id}/thumb`,
};

export function getParticipant(): string {
  try {
    return localStorage.getItem("ll-participant") || "default";
  } catch {
    return "default";
  }
}

export function setParticipant(p: string) {
  try {
    localStorage.setItem("ll-participant", p || "default");
  } catch {
    /* storage unavailable */
  }
}

export const fmtPct = (v: number | null | undefined, d = 1) =>
  v === null || v === undefined || Number.isNaN(v) ? "–" : `${(v * 100).toFixed(d)}%`;
export const fmtNum = (v: number | null | undefined, d = 1) =>
  v === null || v === undefined || Number.isNaN(v) ? "–" : v.toFixed(d);
export const modelLabel = (key: string | null | undefined) =>
  !key ? "–" : key === "zero_shot" ? "Zero-shot" : key.startsWith("learner:") ? `Learner v${key.split(":")[1]}` : key;
