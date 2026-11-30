"""REST API consumed by the React annotator."""
from __future__ import annotations

import csv
import hashlib
import io
import random
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import Annotation, Event, Image, Job, LabelClass, ModelVersion, Prediction, Project, WorkLog, get_db
from ..geometry import clip_polygons, polygon_area, polygons_bbox
from ..ml.registry import get_models
from ..services import effort, importer, storage
from ..services.export import FORMATS, export_project
from ..services.proposals import EXEMPLAR_REFRESH_AT, active_model_key, collect_exemplars, zero_shot_exemplars, zero_shot_mode, get_proposals, invalidate_zero_shot
from ..services.training import enqueue, maybe_auto_train

router = APIRouter(prefix="/api")

PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#fabed4", "#469990", "#dcbeff", "#9a6324"]


# ----------------------------------------------------------------------------------------- schemas
class ClassIn(BaseModel):
    id: int | None = None
    name: str = Field(min_length=1, max_length=100)
    prompt: str = ""
    color: str | None = None


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = ""
    classes: list[ClassIn] = Field(default_factory=list)  # may be empty: add or discover classes later
    auto_train_every: int | None = None
    order_strategy: Literal["uncertainty", "sequential", "random"] = "uncertainty"
    study_mode: bool = False


class ProjectPatch(BaseModel):
    name: str | None = None
    description: str | None = None
    classes: list[ClassIn] | None = None
    auto_train_every: int | None = None
    order_strategy: Literal["uncertainty", "sequential", "random"] | None = None
    study_mode: bool | None = None


class AnnIn(BaseModel):
    class_id: int
    polygons: list[list[float]] = []
    bbox: list[float] | None = None
    source: Literal["manual", "zero_shot", "learner", "sam", "imported"] = "manual"
    score: float | None = None
    unchanged: bool = False


class EventIn(BaseModel):
    type: str = Field(max_length=40)
    t_ms: float
    payload: dict = {}


class SessionIn(BaseModel):
    participant: str = "default"
    mode: Literal["manual", "assisted"] = "assisted"
    model_key: str | None = None
    n_proposals: int = 0
    events: list[EventIn] = []


class SaveIn(BaseModel):
    annotations: list[AnnIn]
    status: Literal["done", "skipped", "new"] = "done"
    session: SessionIn | None = None


class SegmentIn(BaseModel):
    points: list[list[float]] = []
    labels: list[int] = []
    box: list[float] | None = None  # xyxy


# ----------------------------------------------------------------------------------------- helpers
def _project(db: Session, pid: int) -> Project:
    p = db.get(Project, pid)
    if not p:
        raise HTTPException(404, "project not found")
    return p


def _image(db: Session, iid: int) -> Image:
    im = db.get(Image, iid)
    if not im:
        raise HTTPException(404, "image not found")
    return im


def _class_out(c: LabelClass) -> dict:
    return {"id": c.id, "name": c.name, "prompt": c.prompt, "color": c.color, "order": c.order}


def _ann_out(a: Annotation) -> dict:
    return {
        "id": a.id,
        "class_id": a.class_id,
        "bbox": a.bbox,
        "polygons": a.polygons,
        "source": a.source,
        "score": a.score,
        "unchanged": a.unchanged,
    }


def _mv_out(mv: ModelVersion, active_id: int | None) -> dict:
    return {
        "id": mv.id,
        "base_model": mv.base_model,
        "n_train_images": mv.n_train_images,
        "n_val_images": mv.n_val_images,
        "metrics": mv.metrics,
        "created_at": mv.created_at.isoformat(),
        "active": mv.id == active_id,
    }


def _project_out(db: Session, p: Project) -> dict:
    counts = dict(
        db.execute(select(Image.status, func.count()).where(Image.project_id == p.id).group_by(Image.status)).all()
    )
    n_ann = db.scalar(
        select(func.count()).select_from(Annotation).join(Image).where(Image.project_id == p.id)
    )
    return {
        "id": p.id,
        "name": p.name,
        "description": p.description,
        "created_at": p.created_at.isoformat(),
        "classes": [_class_out(c) for c in p.classes],
        "auto_train_every": p.auto_train_every,
        "order_strategy": p.order_strategy,
        "study_mode": p.study_mode,
        "active_model": active_model_key(p),
        "counts": {
            "total": sum(counts.values()),
            "done": counts.get("done", 0),
            "new": counts.get("new", 0),
            "skipped": counts.get("skipped", 0),
            "annotations": n_ann or 0,
        },
    }


def study_mode_for(image_id: int, participant: str) -> str:
    """Counterbalanced within-subject design: every participant does both conditions, and each image is
    done manually by half the participants and with assistance by the other half."""
    # Names ending in a number (p1, p2, ...) alternate groups explicitly, so a small study is balanced;
    # any other name is assigned by a stable hash.
    digits = "".join(ch for ch in reversed(participant) if ch.isdigit())[::-1] if participant[-1:].isdigit() else ""
    p = int(digits) % 2 if digits else int(hashlib.sha1(participant.encode()).hexdigest()[:8], 16) % 2
    return "manual" if (image_id + p) % 2 == 0 else "assisted"


def _sync_classes(db: Session, project: Project, classes: list[ClassIn]) -> None:
    existing = {c.id: c for c in project.classes}
    keep: set[int] = set()
    for order, ci in enumerate(classes):
        if ci.id and ci.id in existing:
            c = existing[ci.id]
            c.name, c.prompt, c.order = ci.name, ci.prompt, order
            if ci.color:
                c.color = ci.color
            keep.add(c.id)
        else:
            c = LabelClass(name=ci.name, prompt=ci.prompt, color=ci.color or PALETTE[order % len(PALETTE)], order=order)
            project.classes.append(c)
    for cid, c in existing.items():
        if cid not in keep:
            used = db.scalar(select(func.count()).select_from(Annotation).where(Annotation.class_id == cid))
            if used:
                raise HTTPException(409, f"class '{c.name}' has {used} annotations and cannot be removed")
            project.classes.remove(c)


# ----------------------------------------------------------------------------------------- system
@router.get("/health")
def health():
    s = get_settings()
    return {
        "ok": True,
        "models": get_models().describe(),
        "config": {
            "zero_shot_model": s.zero_shot_model,
            "sam_model": s.sam_model,
            "learner_base": s.learner_base,
            "learner_imgsz": s.learner_imgsz,
            "prelabel_conf": s.prelabel_conf,
        },
    }


# ----------------------------------------------------------------------------------------- projects
@router.get("/projects")
def list_projects(db: Session = Depends(get_db)):
    return [_project_out(db, p) for p in db.scalars(select(Project).order_by(Project.id.desc()))]


@router.post("/projects", status_code=201)
def create_project(body: ProjectIn, db: Session = Depends(get_db)):
    s = get_settings()
    p = Project(
        name=body.name,
        description=body.description,
        auto_train_every=body.auto_train_every if body.auto_train_every is not None else s.auto_train_every,
        order_strategy=body.order_strategy,
        study_mode=body.study_mode,
    )
    db.add(p)
    _sync_classes(db, p, body.classes)
    db.commit()
    return _project_out(db, p)


@router.get("/projects/{pid}")
def get_project(pid: int, db: Session = Depends(get_db)):
    return _project_out(db, _project(db, pid))


@router.patch("/projects/{pid}")
def patch_project(pid: int, body: ProjectPatch, db: Session = Depends(get_db)):
    p = _project(db, pid)
    for f in ("name", "description", "auto_train_every", "order_strategy", "study_mode"):
        v = getattr(body, f)
        if v is not None:
            setattr(p, f, v)
    if body.classes is not None:
        before = [(c.name, c.prompt) for c in p.classes]
        _sync_classes(db, p, body.classes)
        if before != [(c.name, c.prompt) for c in p.classes]:
            invalidate_zero_shot(db, p)  # prompts changed -> zero-shot proposals are stale
            if get_settings().ml_backend != "lite" and p.classes:
                db.commit()
                enqueue(db, p.id, "prelabel")
    db.commit()
    return _project_out(db, p)


@router.delete("/projects/{pid}", status_code=204)
def delete_project(pid: int, db: Session = Depends(get_db)):
    p = _project(db, pid)
    db.delete(p)
    db.commit()


# ----------------------------------------------------------------------------------------- images
@router.post("/projects/{pid}/images", status_code=201)
async def upload_images(pid: int, files: list[UploadFile] = File(...), db: Session = Depends(get_db)):
    p = _project(db, pid)
    added, skipped = [], []
    imported = {"format": None, "images": 0, "objects": 0, "new_classes": []}
    for f in files:
        data = await f.read()
        any_img = False
        labels = importer.parse_zip_labels(data) if (f.filename or "").lower().endswith(".zip") else None
        class_of = _classes_for_import(db, p, labels.names, imported) if labels else {}
        for name, blob in storage.iter_upload(f.filename or "upload", data):
            any_img = True
            try:
                path, w, h = storage.store_image(p.id, name, blob)
            except Exception as e:  # corrupt file: report, continue with the rest
                skipped.append({"file": name, "error": str(e)})
                continue
            im = Image(project_id=p.id, filename=Path(name).name, path=path, width=w, height=h)
            db.add(im)
            db.flush()
            added.append(im.id)
            if labels:
                n = _import_objects(db, im, labels, class_of, skipped)
                if n:
                    imported["images"] += 1
                    imported["objects"] += n
                    imported["format"] = labels.format
        if not any_img:
            skipped.append({"file": f.filename, "error": "unsupported file type"})
    db.commit()
    job = enqueue(db, p.id, "prelabel") if added and get_settings().ml_backend != "lite" else None
    return {"added": len(added), "ids": added, "skipped": skipped, "imported": imported,
            "prelabel_job": job.id if job else None}


def _classes_for_import(db: Session, p: Project, names: list[str], report: dict) -> dict[str, int]:
    """Map imported class names onto the project's classes (case-insensitive); add the missing ones."""
    by_name = {c.name.strip().lower(): c.id for c in p.classes}
    order = len(p.classes)
    for n in names:
        key = n.strip().lower()
        if key and key not in by_name:
            c = LabelClass(project_id=p.id, name=n.strip(), prompt="", color=PALETTE[order % len(PALETTE)], order=order)
            db.add(c)
            db.flush()
            by_name[key] = c.id
            report["new_classes"].append(n.strip())
            order += 1
    db.refresh(p)
    return {n: by_name[n.strip().lower()] for n in names if n.strip()}


def _import_objects(db: Session, im: Image, labels, class_of: dict[str, int], skipped: list) -> int:
    objs = labels.objects.get(Path(im.filename).name) if labels.format == "coco" else labels.objects.get(Path(im.filename).stem)
    if not objs:
        return 0
    size = labels.sizes.get(Path(im.filename).name)
    if size and all(size) and size != (im.width, im.height):
        # labels drawn on differently oriented or resized pixels would land in the wrong place
        skipped.append({"file": im.filename, "error": f"labels are for a {size[0]}x{size[1]} image, file is {im.width}x{im.height}; labels not imported"})
        return 0
    n = 0
    for cname, polys, bbox, normalised in objs:
        if cname not in class_of:
            continue
        sx, sy = (im.width, im.height) if normalised else (1.0, 1.0)
        rings = [[v * (sx if k % 2 == 0 else sy) for k, v in enumerate(r)] for r in (polys or [])]
        rings = clip_polygons([r for r in rings if len(r) >= 6], im.width, im.height)
        if rings:
            box, area = polygons_bbox(rings), polygon_area(rings)
        elif bbox:
            x, y, w, h = bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy
            x0, y0 = max(0.0, x), max(0.0, y)
            x1, y1 = min(float(im.width), x + w), min(float(im.height), y + h)
            box = [x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)]
            area = box[2] * box[3]
        else:
            continue
        if box[2] < 1 or box[3] < 1:
            continue
        db.add(Annotation(image_id=im.id, class_id=class_of[cname], bbox=box, polygons=rings, area=area, source="imported"))
        n += 1
    if n:
        im.status = "done"
        im.annotated_at = datetime.now(timezone.utc)
    return n


@router.get("/projects/{pid}/images")
def list_images(
    pid: int,
    status: str | None = None,
    sort: Literal["id", "uncertainty"] = "id",
    limit: int = Query(200, le=2000),
    offset: int = 0,
    db: Session = Depends(get_db),
):
    _project(db, pid)
    q = select(Image).where(Image.project_id == pid)
    if status:
        q = q.where(Image.status == status)
    q = q.order_by(Image.uncertainty.desc().nulls_last(), Image.id) if sort == "uncertainty" else q.order_by(Image.id)
    total = db.scalar(select(func.count()).select_from(q.subquery()))
    rows = list(db.scalars(q.offset(offset).limit(limit)))
    ann_counts = dict(
        db.execute(
            select(Annotation.image_id, func.count()).where(Annotation.image_id.in_([r.id for r in rows])).group_by(Annotation.image_id)
        ).all()
    ) if rows else {}
    return {
        "total": total,
        "items": [
            {
                "id": r.id,
                "filename": r.filename,
                "width": r.width,
                "height": r.height,
                "status": r.status,
                "uncertainty": r.uncertainty,
                "n_annotations": ann_counts.get(r.id, 0),
            }
            for r in rows
        ],
    }


@router.get("/projects/{pid}/next")
def next_image(pid: int, after: int | None = None, participant: str = "default", db: Session = Depends(get_db)):
    """Pick the next image to annotate. With 'uncertainty' ordering this is the active-learning query.

    In user-study mode every participant labels every image, so progress is tracked per participant
    (images without a session by this participant), not by the shared image status."""
    p = _project(db, pid)
    if p.study_mode:
        done_by_me = select(WorkLog.image_id).where(WorkLog.project_id == pid, WorkLog.participant == participant)
        q = select(Image).where(Image.project_id == pid, Image.id.not_in(done_by_me))
        if after is not None:
            q = q.where(Image.id != after)
        im = db.scalar(q.order_by(Image.id).limit(1))
        return {"image_id": im.id if im else None}
    q = select(Image).where(Image.project_id == pid, Image.status == "new")
    if after is not None:
        q = q.where(Image.id != after)
    if p.order_strategy == "uncertainty":
        im = db.scalar(q.order_by(Image.uncertainty.desc().nulls_last(), Image.id).limit(1))
    elif p.order_strategy == "random":
        ids = list(db.scalars(q.with_only_columns(Image.id)))
        im = db.get(Image, random.choice(ids)) if ids else None
    else:
        im = db.scalar(q.where(Image.id > (after or 0)).order_by(Image.id).limit(1)) or db.scalar(q.order_by(Image.id).limit(1))
    return {"image_id": im.id if im else None}


@router.delete("/images/{iid}", status_code=204)
def delete_image(iid: int, db: Session = Depends(get_db)):
    """Remove an image that should not be in the dataset (wrong upload, duplicate, unusable)."""
    im = _image(db, iid)
    files = [Path(im.path), storage.thumb_path(im.path, im.project_id)]
    db.delete(im)
    db.commit()
    for f in files:
        try:
            f.unlink(missing_ok=True)
        except OSError:
            pass


@router.get("/images/{iid}")
def get_image(iid: int, participant: str = "default", db: Session = Depends(get_db)):
    im = _image(db, iid)
    p = im.project
    ids = list(db.scalars(select(Image.id).where(Image.project_id == p.id).order_by(Image.id)))
    pos = ids.index(im.id)
    return {
        "id": im.id,
        "project_id": p.id,
        "filename": im.filename,
        "width": im.width,
        "height": im.height,
        "status": im.status,
        "uncertainty": im.uncertainty,
        # study mode: every participant starts from an empty image, whatever earlier participants saved
        "annotations": [] if p.study_mode else [_ann_out(a) for a in im.annotations],
        "classes": [_class_out(c) for c in p.classes],
        "mode": study_mode_for(im.id, participant) if p.study_mode else "assisted",
        "study_mode": p.study_mode,
        "prev_id": ids[pos - 1] if pos > 0 else None,
        "next_id": ids[pos + 1] if pos + 1 < len(ids) else None,
        "index": pos,
        "total": len(ids),
    }


@router.get("/images/{iid}/file")
def image_file(iid: int, db: Session = Depends(get_db)):
    im = _image(db, iid)
    return FileResponse(im.path, headers={"Cache-Control": "public, max-age=86400"})


@router.get("/images/{iid}/thumb")
def image_thumb(iid: int, db: Session = Depends(get_db)):
    im = _image(db, iid)
    t = storage.thumb_path(im.path, im.project_id)
    return FileResponse(t if t.exists() else im.path, headers={"Cache-Control": "public, max-age=86400"})


@router.get("/projects/{pid}/zero-shot-mode")
def get_zero_shot_mode(pid: int, db: Session = Depends(get_db)):
    """Whether suggestions currently use the labelled objects as examples, and the check behind it."""
    p = _project(db, pid)
    if get_settings().ml_backend == "lite":
        return {"mode": "text", "n_done": 0}
    return zero_shot_mode(db, p)


@router.post("/projects/{pid}/class-suggestions")
def class_suggestions(pid: int, sample: int = Query(24, ge=1, le=200), db: Session = Depends(get_db)):
    """Suggest class names from a sample of the project's images (prompt-free open-vocabulary model)."""
    p = _project(db, pid)
    models = get_models()
    if getattr(models, "discovery", None) is None:
        raise HTTPException(400, "class suggestions need the Ultralytics backend (LL_DISCOVERY_MODEL)")
    ids = sorted(im.id for im in p.images)
    if not ids:
        raise HTTPException(400, "upload some images first")
    rng = random.Random(p.id)  # same sample on every call, so suggestions are stable
    chosen = sorted(rng.sample(ids, min(sample, len(ids))))
    paths = {im.id: im.path for im in p.images if im.id in set(chosen)}
    by_path = {v: k for k, v in paths.items()}
    have = {c.name.strip().lower() for c in p.classes}
    out = []
    for d in models.discovery.discover([paths[i] for i in chosen]):
        if d["name"].strip().lower() in have:
            continue
        ex = d.pop("example")
        d["example"] = {"image_id": by_path.get(ex["path"]), "bbox": ex["bbox"]} if ex else None
        out.append(d)
    return {"sampled": len(chosen), "suggestions": out}


@router.get("/images/{iid}/proposals")
def proposals(iid: int, refresh: bool = False, participant: str = "default", db: Session = Depends(get_db)):
    im = _image(db, iid)
    p = im.project
    if p.study_mode and study_mode_for(im.id, participant) == "manual":
        raise HTTPException(403, "this image is in the manual condition of the user study")
    key, rows = get_proposals(db, p, im, refresh=refresh)
    n_examples = len(zero_shot_exemplars(db, p)) if key == "zero_shot" and get_settings().ml_backend != "lite" else 0
    return {
        "model_key": key,
        "n_example_images": n_examples,
        "proposals": [
            {"class_id": r.class_id, "bbox": r.bbox, "polygons": r.polygons, "score": r.score} for r in rows
        ],
    }


@router.post("/images/{iid}/segment")
def segment(iid: int, body: SegmentIn, participant: str = "default", db: Session = Depends(get_db)):
    im = _image(db, iid)
    if im.project.study_mode and study_mode_for(im.id, participant) == "manual":
        raise HTTPException(403, "this image is in the manual condition of the user study")
    if not body.points and not body.box:
        raise HTTPException(422, "give at least one point or a box")
    if body.labels and len(body.labels) != len(body.points):
        raise HTTPException(422, "labels must match points")
    res = get_models().segmenter.segment(f"img{im.id}", im.path, body.points, body.labels, body.box)
    if res is None:
        return {"polygons": [], "bbox": None, "score": 0.0}
    return {"polygons": res.polygons, "bbox": res.bbox, "score": res.score}


@router.put("/images/{iid}/annotations")
def save_annotations(iid: int, body: SaveIn, db: Session = Depends(get_db)):
    s = get_settings()
    im = _image(db, iid)
    p = im.project
    valid = {c.id for c in p.classes}
    db.query(Annotation).filter(Annotation.image_id == im.id).delete()
    n_unchanged = 0
    for a in body.annotations:
        if a.class_id not in valid:
            raise HTTPException(422, f"unknown class_id {a.class_id}")
        polys = clip_polygons([r for r in a.polygons if len(r) >= 6], im.width, im.height)
        if polys:
            bbox = polygons_bbox(polys)
            area = polygon_area(polys)
        elif a.bbox and len(a.bbox) == 4:
            x, y, w, h = a.bbox
            x0, y0 = max(0.0, x), max(0.0, y)
            x1, y1 = min(float(im.width), x + w), min(float(im.height), y + h)
            bbox = [x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)]
            area = bbox[2] * bbox[3]
        else:
            raise HTTPException(422, "annotation needs polygons or bbox")
        if bbox[2] < 1 or bbox[3] < 1:
            continue
        n_unchanged += int(a.unchanged)
        db.add(
            Annotation(
                image_id=im.id, class_id=a.class_id, bbox=bbox, polygons=polys, area=area,
                source=a.source, score=a.score, unchanged=a.unchanged,
            )
        )
    newly_done = body.status == "done" and im.status != "done"
    im.status = body.status
    im.annotated_at = datetime.now(timezone.utc) if body.status == "done" else None
    if body.session is not None and body.session.events:
        summ = effort.summarize([e.model_dump() for e in body.session.events], s.idle_cap_seconds)
        now = datetime.now(timezone.utc)
        wl = WorkLog(
            started_at=now - timedelta(seconds=summ["wall_seconds"]),
            submitted_at=now,
            image_id=im.id,
            project_id=p.id,
            participant=body.session.participant[:100],
            mode=body.session.mode,
            model_key=body.session.model_key,
            active_seconds=summ["active_seconds"],
            wall_seconds=summ["wall_seconds"],
            n_actions=summ["n_actions"],
            counts=summ["counts"],
            n_objects=len(body.annotations),
            n_proposals=body.session.n_proposals,
            n_accepted_unchanged=n_unchanged,
        )
        db.add(wl)
        db.flush()
        db.add_all(Event(work_log_id=wl.id, type=e.type, t_ms=e.t_ms, payload=e.payload) for e in body.session.events)
    db.commit()
    job = maybe_auto_train(db, p) if body.status == "done" else None
    if newly_done and job is None and s.exemplar_blend > 0 and active_model_key(p) == "zero_shot" and s.ml_backend != "lite":
        n_done = db.scalar(select(func.count()).select_from(Image).where(Image.project_id == p.id, Image.status == "done"))
        if n_done in EXEMPLAR_REFRESH_AT:
            # New labelled examples: re-run few-shot suggestions on the images still to label.
            invalidate_zero_shot(db, p)
            db.commit()
            enqueue(db, p.id, "prelabel")
    return {"ok": True, "status": im.status, "auto_train_job": job.id if job else None}


# ----------------------------------------------------------------------------------------- models & jobs
@router.post("/projects/{pid}/train", status_code=202)
def train(pid: int, epochs: int | None = None, db: Session = Depends(get_db)):
    p = _project(db, pid)
    if get_settings().ml_backend != "ultralytics":
        raise HTTPException(400, "training requires LL_ML_BACKEND=ultralytics")
    job = enqueue(db, p.id, "train", {"epochs": epochs} if epochs else {"reason": "manual"})
    return {"job_id": job.id}


@router.post("/projects/{pid}/prelabel", status_code=202)
def prelabel(pid: int, db: Session = Depends(get_db)):
    p = _project(db, pid)
    return {"job_id": enqueue(db, p.id, "prelabel").id}


@router.get("/projects/{pid}/jobs")
def jobs(pid: int, db: Session = Depends(get_db)):
    rows = db.scalars(select(Job).where(Job.project_id == pid).order_by(Job.id.desc()).limit(20))
    return [
        {
            "id": j.id, "kind": j.kind, "status": j.status, "progress": j.progress, "message": j.message,
            "created_at": j.created_at.isoformat(), "finished_at": j.finished_at.isoformat() if j.finished_at else None,
        }
        for j in rows
    ]


@router.get("/projects/{pid}/models")
def model_versions(pid: int, db: Session = Depends(get_db)):
    p = _project(db, pid)
    rows = db.scalars(select(ModelVersion).where(ModelVersion.project_id == pid).order_by(ModelVersion.id))
    return {"active": active_model_key(p), "versions": [_mv_out(m, p.active_model_id) for m in rows]}


@router.post("/projects/{pid}/models/{mid}/activate")
def activate_model(pid: int, mid: str, db: Session = Depends(get_db)):
    p = _project(db, pid)
    if mid == "zero_shot":
        p.active_model_id = None
    else:
        mv = db.get(ModelVersion, int(mid))
        if not mv or mv.project_id != pid:
            raise HTTPException(404, "model version not found")
        p.active_model_id = mv.id
    db.commit()
    enqueue(db, pid, "prelabel")
    return {"active": active_model_key(p)}


# ----------------------------------------------------------------------------------------- stats & export
def _effort_summary(logs: list[WorkLog]) -> dict:
    if not logs:
        return {"n_images": 0}
    objs = sum(l.n_objects for l in logs)
    sec = [l.active_seconds for l in logs]
    per_obj = [l.active_seconds / l.n_objects for l in logs if l.n_objects]
    act_obj = [l.n_actions / l.n_objects for l in logs if l.n_objects]
    props = sum(l.n_proposals for l in logs)
    unchanged = sum(l.n_accepted_unchanged for l in logs)
    return {
        "n_images": len(logs),
        "n_objects": objs,
        "mean_seconds_per_image": statistics.fmean(sec),
        "median_seconds_per_image": statistics.median(sec),
        "seconds_per_object": sum(sec) / objs if objs else None,
        "median_seconds_per_object": statistics.median(per_obj) if per_obj else None,
        "actions_per_object": statistics.fmean(act_obj) if act_obj else None,
        "total_actions": sum(l.n_actions for l in logs),
        "proposal_acceptance": (unchanged / props) if props else None,
    }


@router.get("/projects/{pid}/stats")
def stats(pid: int, db: Session = Depends(get_db)):
    p = _project(db, pid)
    # Only the final session per image counts (re-opening an image to fix one label shouldn't double count)
    logs = list(db.scalars(select(WorkLog).where(WorkLog.project_id == pid).order_by(WorkLog.id)))
    last: dict[int, WorkLog] = {}
    for l in logs:
        last[l.image_id] = l
    final = list(last.values())
    manual = [l for l in final if l.mode == "manual"]
    assisted = [l for l in final if l.mode == "assisted"]
    by_model: dict[str, list[WorkLog]] = {}
    for l in assisted:
        by_model.setdefault(l.model_key or "unknown", []).append(l)
    per_class = dict(
        db.execute(
            select(Annotation.class_id, func.count()).join(Image).where(Image.project_id == pid).group_by(Annotation.class_id)
        ).all()
    )
    sources = dict(
        db.execute(
            select(Annotation.source, func.count()).join(Image).where(Image.project_id == pid).group_by(Annotation.source)
        ).all()
    )
    m, a = _effort_summary(manual), _effort_summary(assisted)
    saving = None
    if m.get("seconds_per_object") and a.get("seconds_per_object"):
        saving = 1 - a["seconds_per_object"] / m["seconds_per_object"]
    timeline = [
        {"i": i, "image_id": l.image_id, "mode": l.mode, "model_key": l.model_key, "seconds": l.active_seconds,
         "objects": l.n_objects, "actions": l.n_actions}
        for i, l in enumerate(sorted(final, key=lambda x: x.submitted_at))
    ]
    mvs = db.scalars(select(ModelVersion).where(ModelVersion.project_id == pid).order_by(ModelVersion.id))
    return {
        "project": _project_out(db, p),
        "effort": {"manual": m, "assisted": a, "time_saving_per_object": saving,
                   "assisted_by_model": {k: _effort_summary(v) for k, v in by_model.items()}},
        "per_class": {c.name: per_class.get(c.id, 0) for c in p.classes},
        "sources": sources,
        "timeline": timeline,
        "learning_curve": [
            {"id": mv.id, "n_train": mv.n_train_images,
             "learner_mask_map50": mv.metrics.get("learner", {}).get("mask_map50"),
             "learner_box_map50": mv.metrics.get("learner", {}).get("box_map50"),
             "zero_shot_mask_map50": mv.metrics.get("zero_shot", {}).get("mask_map50"),
             "zero_shot_box_map50": mv.metrics.get("zero_shot", {}).get("box_map50")}
            for mv in mvs
        ],
    }


@router.get("/projects/{pid}/worklogs.csv")
def worklogs_csv(pid: int, db: Session = Depends(get_db)):
    _project(db, pid)
    buf = io.StringIO()
    w = csv.writer(buf)
    cols = ["id", "image_id", "participant", "mode", "model_key", "started_at", "submitted_at", "active_seconds",
            "wall_seconds", "n_actions", "n_objects", "n_proposals", "n_accepted_unchanged", "counts"]
    w.writerow(cols)
    for l in db.scalars(select(WorkLog).where(WorkLog.project_id == pid).order_by(WorkLog.id)):
        w.writerow([l.id, l.image_id, l.participant, l.mode, l.model_key, l.started_at.isoformat(),
                    l.submitted_at.isoformat(), l.active_seconds, l.wall_seconds, l.n_actions, l.n_objects,
                    l.n_proposals, l.n_accepted_unchanged, l.counts])
    buf.seek(0)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="worklogs-project{pid}.csv"'})


@router.get("/projects/{pid}/export")
def export(pid: int, format: str = "coco", include_unfinished: bool = False, db: Session = Depends(get_db)):
    p = _project(db, pid)
    if format not in FORMATS:
        raise HTTPException(422, f"format must be one of {FORMATS}")
    path = export_project(db, p, format, include_unfinished=include_unfinished)
    return FileResponse(path, media_type="application/zip", filename=path.name)
