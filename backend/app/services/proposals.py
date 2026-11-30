"""Model proposals for an image: which model serves them, caching, and active-learning uncertainty."""
from __future__ import annotations

import logging
import math

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import Image, ModelVersion, Prediction, Project
from ..ml.base import Detection
from ..ml.registry import get_models

log = logging.getLogger(__name__)


def active_model_key(project: Project) -> str:
    return f"learner:{project.active_model_id}" if project.active_model_id else "zero_shot"


# Few-shot suggestions are re-run on unlabelled images when the number of labelled images reaches one
# of these counts: the class prototypes change most over the first few examples, so refreshing at
# doubling counts keeps suggestions current without re-running the model after every save.
EXEMPLAR_REFRESH_AT = {1, 2, 4, 8, 16, 32}


def collect_exemplars(db: Session, project: Project, image_ids=None, per_class: int = 6) -> list:
    """The user's confirmed labels as visual prompts: [(image path, [(class index, xyxy), ...]), ...].

    Most recent labelled images first; an image is used while one of its classes still has fewer than
    `per_class` example images, up to the configured maximum, so rare classes get examples too.
    """
    from ..db import Annotation

    s = get_settings()
    if s.exemplar_blend <= 0:
        return []
    index = {c.id: i for i, c in enumerate(project.classes)}
    q = select(Image).where(Image.project_id == project.id, Image.status == "done")
    if image_ids is not None:
        q = q.where(Image.id.in_(list(image_ids)))
    images = db.scalars(q.order_by(Image.annotated_at.desc().nullslast(), Image.id.desc())).all()
    counts: dict[int, int] = {}
    out = []
    for im in images:
        anns = db.scalars(select(Annotation).where(Annotation.image_id == im.id)).all()
        objs = [(index[a.class_id], [a.bbox[0], a.bbox[1], a.bbox[0] + a.bbox[2], a.bbox[1] + a.bbox[3]])
                for a in anns if a.class_id in index and a.bbox[2] >= 2 and a.bbox[3] >= 2]
        if not objs or all(counts.get(ci, 0) >= per_class for ci, _ in objs):
            continue
        for ci in {ci for ci, _ in objs}:
            counts[ci] = counts.get(ci, 0) + 1
        out.append((im.path, objs))
        if len(out) >= s.max_exemplar_images:
            break
    return out


def box_ap50(results: list[tuple[list[Detection], list[tuple[int, list[float]]]]]) -> float:
    """Class-aware box AP at IoU 0.5, pooled over images: [(detections, [(class, xyxy), ...]), ...].

    A ranking metric (like the mAP of the evaluation), so it does not depend on a score threshold.
    """
    scored, n_gt = [], 0
    for dets, gt in results:
        n_gt += len(gt)
        used = set()
        for d in sorted(dets, key=lambda d: -d.score):
            x0, y0, w, h = d.bbox
            best, bj = 0.0, -1
            for j, (ci, (gx0, gy0, gx1, gy1)) in enumerate(gt):
                if j in used or ci != d.class_index:
                    continue
                iw = max(0.0, min(x0 + w, gx1) - max(x0, gx0))
                ih = max(0.0, min(y0 + h, gy1) - max(y0, gy0))
                union = w * h + (gx1 - gx0) * (gy1 - gy0) - iw * ih
                iou = iw * ih / union if union > 0 else 0.0
                if iou > best:
                    best, bj = iou, j
            hit = best >= 0.5
            if hit:
                used.add(bj)
            scored.append((d.score, hit))
    if not n_gt:
        return 0.0
    scored.sort(key=lambda t: -t[0])
    tp = fp = 0
    prec, rec = [], []
    for _, hit in scored:
        tp, fp = tp + hit, fp + (not hit)
        prec.append(tp / (tp + fp))
        rec.append(tp / n_gt)
    ap, prev_r = 0.0, 0.0
    for k in range(len(prec)):  # all-point interpolation
        p_max = max(prec[k:])
        ap += (rec[k] - prev_r) * p_max
        prev_r = rec[k]
    return round(ap, 4)


# Examples are kept unless the words alone are clearly better on the held-out labelled images: in
# our evaluation the gain from examples on an unfamiliar class (+0.28 mAP on polyps) is far larger
# than the loss where they do not help (at most -0.06 on litter), and a check on a handful of images
# is noisy, so the default leans towards examples.
EXAMPLES_MARGIN = 0.05
MIN_CHECK_IMAGES = 3


def compare_text_vs_examples(predict, held, exemplars) -> dict:
    """predict(path, exemplars) -> detections; held = [(path, gt boxes)]. Returns the decision."""
    ap_text = box_ap50([(predict(p, None), gt) for p, gt in held])
    ap_ex = box_ap50([(predict(p, exemplars or None), gt) for p, gt in held]) if exemplars else 0.0
    text_wins = not exemplars or (len(held) >= MIN_CHECK_IMAGES and ap_text > ap_ex + EXAMPLES_MARGIN)
    return {"ap_text": ap_text, "ap_examples": ap_ex, "n_checked": len(held), "mode": "text" if text_wins else "examples"}


def _mode_file(project: Project):
    d = get_settings().data_dir / "state"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"project{project.id}_zero_shot_mode.json"


def decide_zero_shot_mode(db: Session, project: Project) -> dict:
    """Check on the user's own labels whether examples help this project, and remember the answer.

    In our evaluation, labelled examples (visual prompts) more than double suggestion quality on an
    unfamiliar class (polyps, Kvasir-SEG), change nothing on a familiar one (pedestrians) and can hurt
    in cluttered multi-class scenes with few examples (litter, TACO). So instead of a fixed rule, the
    newest labelled images (up to 12) are held out, suggestions are made for them with words only and
    with examples from the other labelled images, and box AP@50 decides (see EXAMPLES_MARGIN).
    """
    import json

    s = get_settings()
    models = get_models()
    done = db.scalars(select(Image).where(Image.project_id == project.id, Image.status == "done")
                      .order_by(Image.annotated_at.desc().nullslast(), Image.id.desc())).all()
    labelled = [(im, objs) for im, objs in ((im, _gt_boxes(db, project, im)) for im in done) if objs]
    info = {"n_done": len(done), "mode": "examples", "ap_text": None, "ap_examples": None}
    if len(labelled) >= 2 and s.exemplar_blend > 0 and project.classes:
        held = labelled[: min(12, len(labelled) // 2)]
        ex = collect_exemplars(db, project, image_ids=[im.id for im, _ in labelled[len(held):]])
        prompts = [c.prompt or c.name for c in project.classes]
        info.update(compare_text_vs_examples(
            lambda path, exemplars: models.zero_shot.predict(path, prompts, 0.01, exemplars=exemplars),
            [(im.path, gt) for im, gt in held], ex))
    _mode_file(project).write_text(json.dumps(info))
    return info


def zero_shot_mode(db: Session, project: Project) -> dict:
    """The current decision (decided on first use, and again whenever suggestions are refreshed)."""
    import json

    f = _mode_file(project)
    if f.exists():
        try:
            return json.loads(f.read_text())
        except ValueError:
            pass
    if get_settings().ml_backend == "lite":
        return {"mode": "examples", "n_done": 0}
    return decide_zero_shot_mode(db, project)


def _gt_boxes(db: Session, project: Project, im: Image) -> list[tuple[int, list[float]]]:
    from ..db import Annotation

    index = {c.id: i for i, c in enumerate(project.classes)}
    return [(index[a.class_id], [a.bbox[0], a.bbox[1], a.bbox[0] + a.bbox[2], a.bbox[1] + a.bbox[3]])
            for a in db.scalars(select(Annotation).where(Annotation.image_id == im.id)) if a.class_id in index]


def zero_shot_exemplars(db: Session, project: Project) -> list:
    """Examples to give the zero-shot model: the labelled objects, if they help on this project."""
    if get_settings().exemplar_blend <= 0:
        return []
    if not db.scalar(select(Image.id).where(Image.project_id == project.id, Image.status == "done").limit(1)):
        return []
    return collect_exemplars(db, project) if zero_shot_mode(db, project)["mode"] == "examples" else []


def run_model(db: Session, project: Project, image: Image, model_key: str) -> list[Detection]:
    s = get_settings()
    models = get_models()
    classes = project.classes
    if not classes:
        return []  # a project may start without classes (they can be suggested from its images)
    if model_key == "zero_shot":
        prompts = [c.prompt or c.name for c in classes]
        ex = zero_shot_exemplars(db, project)
        return models.zero_shot.predict(image.path, prompts, s.prelabel_conf * 0.33, exemplars=ex or None)
    mv_id = int(model_key.split(":", 1)[1])
    mv = db.get(ModelVersion, mv_id)
    if mv is None:
        return []
    return models.learner_for(mv.base_model).predict(mv.weights_path, image.path, s.prelabel_conf * 0.33, len(classes))


def sam_refine(segmenter, image_key: str, image_path: str, polygons, bbox, height: int, width: int,
               min_agreement: float = 0.5):
    """Sharpen a model proposal with SAM, prompted by the proposal's own box.

    Open-vocabulary detectors find objects well but outline them coarsely (masks at network
    resolution). SAM outlines well but does not know what to look for. Chaining them gives both.
    The SAM mask replaces the proposal only if the two agree (mask IoU >= min_agreement), so SAM cannot
    swap the object for a different one in the same box. Returns (polygons, bbox) or None.
    """
    from ..geometry import mask_iou, polygons_to_mask, xywh_to_xyxy

    res = segmenter.segment(image_key, image_path, None, None, xywh_to_xyxy(bbox))
    if res is None or not res.polygons:
        return None
    if polygons:
        a = polygons_to_mask(polygons, height, width)
        b = polygons_to_mask(res.polygons, height, width)
        if mask_iou(a, b) < min_agreement:
            return None
    return res.polygons, res.bbox


def image_uncertainty(scores: list[float]) -> float:
    """Image-level uncertainty for active learning.

    Each detection's uncertainty is 1 - |2p - 1| (1 at p=0.5, 0 when the model is sure either way):
    the margin form of least-confidence sampling (Settles, 2009), averaged over detections. We add a
    small term for the *number* of borderline detections so cluttered, ambiguous scenes rank first.
    An image with no detection at all is maximally informative only if the model might be missing
    objects, so it gets a neutral 0.5.
    """
    s = [x for x in scores if x >= 0.05]
    if not s:
        return 0.5
    per = [1.0 - abs(2.0 * p - 1.0) for p in s]
    borderline = sum(1 for p in s if 0.15 <= p <= 0.6)
    return float(sum(per) / len(per) + 0.05 * math.log1p(borderline))


def cache_predictions(db: Session, project: Project, image: Image, model_key: str) -> list[Prediction]:
    dets = run_model(db, project, image, model_key)
    if get_settings().sam_refine_proposals:
        seg = get_models().segmenter
        for d in dets:
            if d.score < get_settings().prelabel_conf * 0.66:
                continue  # don't spend SAM calls on suggestions the UI will hide anyway
            out = sam_refine(seg, f"img{image.id}", image.path, d.polygons, d.bbox, image.height, image.width)
            if out:
                d.polygons, d.bbox = out
    db.execute(delete(Prediction).where(Prediction.image_id == image.id, Prediction.model_key == model_key))
    class_ids = [c.id for c in project.classes]
    rows = []
    for d in dets:
        if 0 <= d.class_index < len(class_ids):
            rows.append(
                Prediction(
                    image_id=image.id,
                    model_key=model_key,
                    class_id=class_ids[d.class_index],
                    bbox=d.bbox,
                    polygons=d.polygons,
                    score=d.score,
                )
            )
    db.add_all(rows)
    image.uncertainty = image_uncertainty([d.score for d in dets])
    image.uncertainty_model = model_key
    db.commit()
    return rows


def invalidate_zero_shot(db: Session, project: Project) -> None:
    """Drop cached zero-shot suggestions for images not yet labelled, so they are recomputed."""
    db.query(Prediction).filter(
        Prediction.model_key == "zero_shot",
        Prediction.image_id.in_(select(Image.id).where(Image.project_id == project.id, Image.status != "done")),
    ).delete(synchronize_session=False)
    for im in project.images:
        if im.uncertainty_model == "zero_shot" and im.status != "done":
            im.uncertainty_model = None


def get_proposals(db: Session, project: Project, image: Image, refresh: bool = False) -> tuple[str, list[Prediction]]:
    key = active_model_key(project)
    rows = []
    if not refresh:
        rows = list(
            db.scalars(select(Prediction).where(Prediction.image_id == image.id, Prediction.model_key == key))
        )
        # An empty cache is ambiguous (never run vs. nothing found); uncertainty_model tells them apart.
        if rows or image.uncertainty_model == key:
            return key, rows
    return key, cache_predictions(db, project, image, key)
