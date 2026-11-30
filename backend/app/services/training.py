"""Active-learning rounds: fine-tune the learner on confirmed labels, compare it with the zero-shot model
on the same held-out images, promote the winner, and re-rank the unlabeled pool by uncertainty."""
from __future__ import annotations

import hashlib
import logging
import shutil
from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import Image, Job, ModelVersion, Prediction, Project
from ..ml.registry import get_models
from .export import _export_names, write_yolo
from .metrics import GTImage, PredImage, coco_eval
from .proposals import active_model_key, cache_predictions, collect_exemplars, decide_zero_shot_mode, zero_shot_mode

log = logging.getLogger(__name__)


def is_val_image(image_id: int, fraction: float = 0.2) -> bool:
    """Stable train/val assignment: an image keeps its split in every round, so validation scores of
    successive model versions are comparable and no validation image ever leaks into training."""
    h = int(hashlib.sha1(f"ll-val-{image_id}".encode()).hexdigest()[:8], 16)
    return (h % 1000) < fraction * 1000


def enqueue(db: Session, project_id: int, kind: str, params: dict | None = None) -> Job:
    existing = db.scalar(
        select(Job).where(Job.project_id == project_id, Job.kind == kind, Job.status.in_(("queued", "running")))
    )
    if existing:
        return existing
    job = Job(project_id=project_id, kind=kind, params=params or {})
    db.add(job)
    db.commit()
    return job


def maybe_auto_train(db: Session, project: Project) -> Job | None:
    s = get_settings()
    if project.auto_train_every <= 0 or s.ml_backend != "ultralytics":
        return None
    n_done = db.scalar(select(func.count()).select_from(Image).where(Image.project_id == project.id, Image.status == "done")) or 0
    last = db.scalar(
        select(ModelVersion).where(ModelVersion.project_id == project.id).order_by(ModelVersion.id.desc())
    )
    last_n = (last.n_train_images + last.n_val_images) if last else 0
    if n_done >= s.min_train_images and n_done - last_n >= project.auto_train_every:
        return enqueue(db, project.id, "train", {"reason": f"auto: {n_done} labeled images"})
    return None


def _gt(images: list[Image], cat_index: dict[int, int]) -> list[GTImage]:
    return [
        GTImage(
            im.id,
            im.width,
            im.height,
            [{"category_id": cat_index[a.class_id], "bbox": a.bbox, "segmentation": a.polygons} for a in im.annotations],
        )
        for im in images
    ]


def _preds_from_dets(image: Image, dets, class_ids: list[int], cat_index) -> PredImage:
    return PredImage(
        image.id,
        [
            {"category_id": cat_index[class_ids[d.class_index]], "bbox": d.bbox, "segmentation": d.polygons, "score": d.score}
            for d in dets
            if 0 <= d.class_index < len(class_ids)
        ],
    )


def _set_progress(db: Session, job: Job, p: float, msg: str | None = None) -> None:
    job.progress = float(min(max(p, 0.0), 1.0))
    if msg:
        job.message = msg
    db.commit()


def run_train_job(db: Session, job: Job) -> dict:
    s = get_settings()
    models = get_models()
    project = db.get(Project, job.project_id)
    done = list(db.scalars(select(Image).where(Image.project_id == project.id, Image.status == "done").order_by(Image.id)))
    if len(done) < s.min_train_images:
        raise RuntimeError(f"Need at least {s.min_train_images} labeled images, have {len(done)}.")
    val = [im for im in done if is_val_image(im.id)]
    if len(val) < 2:  # tiny projects: force a minimum validation set
        val = done[-max(2, len(done) // 5):]
    val_ids = {im.id for im in val}
    train = [im for im in done if im.id not in val_ids]

    run_dir = s.runs_dir / f"project{project.id}" / f"round{job.id}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    names = _export_names(done)
    class_ids = [c.id for c in project.classes]
    cat_index = {cid: i + 1 for i, cid in enumerate(class_ids)}
    cats = list(cat_index.values())
    gts = _gt(val, cat_index)
    epochs = int(job.params.get("epochs", s.learner_epochs))
    weights_dir = s.weights_dir / "learners" / f"project{project.id}"
    weights_dir.mkdir(parents=True, exist_ok=True)

    # Every candidate learner is trained on the same images and scored on the same validation images;
    # the best one goes on to the champion/challenger check against the zero-shot model.
    candidates = []
    n = len(models.learners)
    for k, learner in enumerate(models.learners):
        lo, hi = 0.02 + 0.8 * k / n, 0.02 + 0.8 * (k + 1) / n
        cdir = run_dir / learner.name
        # A YOLOE learner starts from the zero-shot model: its class head is initialised from the text
        # embeddings of the class prompts, so round 0 equals zero-shot quality.
        class_names = [c.prompt or c.name for c in project.classes] if learner.warm_start else None
        data_yaml = write_yolo(cdir / "data", project, done, names, "segment", 0.0, copy_images=False,
                               val_ids=val_ids, class_names=class_names)
        _set_progress(db, job, lo, f"Training {learner.name} on {len(train)} images ({len(val)} val), candidate {k + 1} of {n}")
        result = learner.train(
            data_yaml, cdir, epochs=epochs, imgsz=s.learner_imgsz, batch=s.learner_batch,
            progress_cb=lambda p, lo=lo, hi=hi: _set_progress(db, job, lo + (hi - lo) * 0.92 * p),
        )
        weights = weights_dir / f"round{job.id}_{learner.name}.pt"
        shutil.copy2(result.weights_path, weights)
        _set_progress(db, job, lo + (hi - lo) * 0.95, f"Evaluating {learner.name} on validation images")
        preds = [_preds_from_dets(im, learner.predict(str(weights), im.path, 0.01, len(class_ids)), class_ids, cat_index)
                 for im in val]
        candidates.append((learner, weights, coco_eval(gts, preds, cats)))
    learner, weights, m_learner = max(candidates, key=lambda c: c[2].get("mask_map50") or 0.0)
    for other, w, _ in candidates:
        if w != weights:
            w.unlink(missing_ok=True)

    # Champion / challenger on identical validation images, with our COCO evaluator.
    _set_progress(db, job, 0.84, "Evaluating the best learner against zero-shot on validation images")
    prompts = [c.prompt or c.name for c in project.classes]
    # The zero-shot side uses labelled examples exactly as it does when it serves suggestions
    # (if they help on this project), so the learner must beat that.
    ex = collect_exemplars(db, project, image_ids=[im.id for im in train]) if zero_shot_mode(db, project)["mode"] == "examples" else []
    zs_preds = [_preds_from_dets(im, models.zero_shot.predict(im.path, prompts, 0.01, exemplars=ex or None), class_ids, cat_index)
                for im in val]
    m_zero = coco_eval(gts, zs_preds, cats)

    mv = ModelVersion(
        project_id=project.id,
        base_model=learner.name,
        weights_path=str(weights),
        n_train_images=len(train),
        n_val_images=len(val),
        metrics={"learner": m_learner, "zero_shot": m_zero, "epochs": epochs, "imgsz": s.learner_imgsz,
                 "candidates": {c[0].name: c[2].get("mask_map50") for c in candidates}},
    )
    db.add(mv)
    db.commit()
    promoted = (m_learner.get("mask_map50") or 0.0) >= (m_zero.get("mask_map50") or 0.0)
    if promoted:
        project.active_model_id = mv.id
    mv.metrics = {**mv.metrics, "promoted": promoted}
    db.commit()

    # Re-rank the unlabeled pool with the model that will serve proposals.
    key = active_model_key(project)
    pool = list(db.scalars(select(Image).where(Image.project_id == project.id, Image.status != "done")))
    for i, im in enumerate(pool):
        cache_predictions(db, project, im, key)
        if i % 10 == 0:
            _set_progress(db, job, 0.88 + 0.12 * (i + 1) / max(1, len(pool)), f"Re-ranking pool ({i + 1}/{len(pool)})")
    return {"model_version_id": mv.id, "promoted": promoted, "learner": m_learner, "zero_shot": m_zero}


def run_prelabel_job(db: Session, job: Job) -> dict:
    project = db.get(Project, job.project_id)
    key = active_model_key(project)
    if key == "zero_shot" and get_settings().exemplar_blend > 0 and project.classes and \
            db.scalar(select(Image.id).where(Image.project_id == project.id, Image.status == "done").limit(1)):
        _set_progress(db, job, 0.0, "Checking whether your labelled examples improve suggestions")
        decide_zero_shot_mode(db, project)
    pool = list(
        db.scalars(
            select(Image).where(
                Image.project_id == project.id,
                Image.status != "done",
                (Image.uncertainty_model.is_(None)) | (Image.uncertainty_model != key),
            )
        )
    )
    for i, im in enumerate(pool):
        cache_predictions(db, project, im, key)
        _set_progress(db, job, (i + 1) / max(1, len(pool)), f"Pre-labelling {i + 1}/{len(pool)} with {key}")
    return {"n": len(pool), "model": key}


def run_job(db: Session, job: Job) -> None:
    job.status = "running"
    job.started_at = datetime.now(timezone.utc)
    db.commit()
    try:
        if job.kind == "train":
            job.result = run_train_job(db, job)
        elif job.kind == "prelabel":
            job.result = run_prelabel_job(db, job)
        else:
            raise ValueError(f"unknown job kind {job.kind}")
        job.status, job.progress = "done", 1.0
        job.message = job.message or "done"
    except Exception as e:  # report to the UI instead of crashing the worker
        log.exception("job %s failed", job.id)
        db.rollback()
        job = db.get(Job, job.id)
        job.status, job.message = "failed", f"{type(e).__name__}: {e}"
    job.finished_at = datetime.now(timezone.utc)
    db.commit()


def delete_predictions_for(db: Session, image_id: int) -> None:
    db.query(Prediction).filter(Prediction.image_id == image_id).delete()
