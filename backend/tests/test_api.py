"""End-to-end API tests: upload -> proposals -> click-to-segment -> save with effort log -> train -> export."""
import io
import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from conftest import synth_image

from app.geometry import box_iou_xywh
from app.ml.base import Detection, TrainResult
from app.ml.lite import GrabCutSegmenter
from app.ml.registry import Models, set_models_for_tests


class FakeZeroShot:
    """Deterministic stand-in for SAM 3 / YOLOE: one slightly-off red proposal, one low-confidence blue."""

    name = "fake-zero-shot"

    def predict(self, image_path, prompts, conf, exemplars=None):
        self.last_exemplars = exemplars
        ring = [62, 52, 138, 52, 138, 128, 62, 128]
        return [
            Detection(0, 0.92, [62, 52, 76, 76], [ring]),
            Detection(1, 0.40, [205, 125, 70, 70], [[205, 125, 275, 125, 275, 195, 205, 195]]),
        ]


class FakeLearner:
    warm_start = False
    name = "fake-yolo"

    def __init__(self):
        self.trained_on = None

    def predict(self, weights, image_path, conf, n_classes):
        return [Detection(0, 0.97, [60, 50, 80, 80], [[60, 50, 140, 50, 140, 130, 60, 130]])]

    def train(self, data_yaml, out_dir, epochs, imgsz, progress_cb=None, batch=0):
        self.trained_on = Path(data_yaml).read_text()
        assert (Path(data_yaml).parent / "labels" / "train").exists()
        w = Path(out_dir) / "best.pt"
        w.write_bytes(b"fake")
        if progress_cb:
            progress_cb(1.0)
        return TrainResult(w, {})


@pytest.fixture(autouse=True)
def fake_models():
    learner = FakeLearner()
    set_models_for_tests(Models(FakeZeroShot(), GrabCutSegmenter(), learner))
    yield learner
    set_models_for_tests(None)


def _upload(client, pid, n=3):
    files = [("files", (f"img{i}.png", synth_image(), "image/png")) for i in range(n)]
    r = client.post(f"/api/projects/{pid}/images", files=files)
    assert r.status_code == 201, r.text
    return r.json()["ids"]


def test_full_workflow(client, make_project, fake_models):
    p = make_project(name="workflow")
    pid = p["id"]
    red, blue = [c["id"] for c in p["classes"]]
    ids = _upload(client, pid, 4)
    assert len(ids) == 4

    # zip upload with a non-image inside
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("a/z1.png", synth_image())
        zf.writestr("readme.txt", "x")
        zf.writestr("__MACOSX/._z1.png", "junk")
    r = client.post(f"/api/projects/{pid}/images", files=[("files", ("batch.zip", zbuf.getvalue(), "application/zip"))])
    assert r.json()["added"] == 1
    ids += r.json()["ids"]

    # proposals are cached and give an uncertainty for active learning
    r = client.get(f"/api/images/{ids[0]}/proposals")
    body = r.json()
    assert body["model_key"] == "zero_shot" and len(body["proposals"]) == 2
    assert client.get(f"/api/images/{ids[0]}").json()["uncertainty"] is not None

    # click-to-segment on the red square (GrabCut in the lite backend)
    r = client.post(f"/api/images/{ids[0]}/segment", json={"points": [[100, 90]], "labels": [1], "box": [55, 45, 145, 135]})
    seg = r.json()
    assert seg["polygons"], seg
    assert box_iou_xywh(seg["bbox"], [60, 50, 80, 80]) > 0.8

    # save: accept red proposal unchanged, add blue via SAM, with an event log
    events = [
        {"type": "session_start", "t_ms": 0},
        {"type": "proposal_accept", "t_ms": 1500},
        {"type": "proposal_reject", "t_ms": 2500},
        {"type": "sam_click", "t_ms": 4000, "payload": {"positive": True}},
        {"type": "sam_confirm", "t_ms": 4500},
        {"type": "session_submit", "t_ms": 5000},
    ]
    anns = [
        {"class_id": red, "polygons": [[62, 52, 138, 52, 138, 128, 62, 128]], "source": "zero_shot", "score": 0.92, "unchanged": True},
        {"class_id": blue, "polygons": seg["polygons"], "source": "sam"},
    ]
    r = client.put(
        f"/api/images/{ids[0]}/annotations",
        json={"annotations": anns, "status": "done",
              "session": {"participant": "p1", "mode": "assisted", "model_key": "zero_shot", "n_proposals": 2, "events": events}},
    )
    assert r.status_code == 200, r.text

    # a manual session on another image (box only)
    r = client.put(
        f"/api/images/{ids[1]}/annotations",
        json={"annotations": [{"class_id": red, "bbox": [60, 50, 80, 80]}, {"class_id": blue, "bbox": [-10, 120, 90, 80]}],
              "status": "done",
              "session": {"participant": "p1", "mode": "manual", "events": [
                  {"type": "session_start", "t_ms": 0}, {"type": "box_draw", "t_ms": 6000},
                  {"type": "box_draw", "t_ms": 12000}, {"type": "session_submit", "t_ms": 13000}]}},
    )
    assert r.status_code == 200
    saved = client.get(f"/api/images/{ids[1]}").json()["annotations"]
    assert saved[1]["bbox"][0] == 0  # clipped to the image

    st = client.get(f"/api/projects/{pid}/stats").json()
    assert st["effort"]["manual"]["n_images"] == 1 and st["effort"]["assisted"]["n_images"] == 1
    assert st["effort"]["assisted"]["proposal_acceptance"] == 0.5
    assert st["effort"]["time_saving_per_object"] > 0
    assert "p1" in client.get(f"/api/projects/{pid}/worklogs.csv").text

    # next image skips done ones
    nxt = client.get(f"/api/projects/{pid}/next").json()["image_id"]
    assert nxt not in (ids[0], ids[1])

    # exports
    for fmt in ("coco", "yolo-seg", "yolo-det", "voc"):
        r = client.get(f"/api/projects/{pid}/export", params={"format": fmt})
        assert r.status_code == 200, (fmt, r.text)
        zf = zipfile.ZipFile(io.BytesIO(r.content))
        names = zf.namelist()
        assert any(n.endswith(".png") for n in names), (fmt, names)
        if fmt == "coco":
            coco = json.loads(zf.read("annotations.json"))
            assert len(coco["images"]) == 2 and len(coco["annotations"]) == 4
            from pycocotools.coco import COCO

            c = COCO()
            c.dataset = coco
            c.createIndex()
            assert len(c.getAnnIds()) == 4
        if fmt == "yolo-seg":
            lbl = [n for n in names if n.startswith("labels/") and n.endswith(".txt")]
            line = zf.read(lbl[0]).decode().splitlines()[0].split()
            assert all(0 <= float(v) <= 1 for v in line[1:])
        if fmt == "voc":
            assert any(n.startswith("Annotations/") and n.endswith(".xml") for n in names)


def test_training_round_promotes_better_model(client, make_project, fake_models, monkeypatch):
    import app.config as cfg
    from dataclasses import replace

    s = replace(cfg.get_settings(), ml_backend="ultralytics", min_train_images=3)
    monkeypatch.setattr("app.api.routes.get_settings", lambda: s)
    monkeypatch.setattr("app.services.training.get_settings", lambda: s)

    p = make_project(name="train", auto_train_every=0)
    pid = p["id"]
    red = p["classes"][0]["id"]
    ids = _upload(client, pid, 8)
    for i in ids[:6]:
        client.put(f"/api/images/{i}/annotations",
                   json={"annotations": [{"class_id": red, "polygons": [[60, 50, 140, 50, 140, 130, 60, 130]]}], "status": "done"})
    r = client.post(f"/api/projects/{pid}/train")
    assert r.status_code == 202
    from app.worker import run_once

    while run_once():  # prelabel job (queued by the upload) then the training job
        pass
    jobs = client.get(f"/api/projects/{pid}/jobs").json()
    train_job = [j for j in jobs if j["kind"] == "train"][0]
    assert train_job["status"] == "done", train_job
    mv = client.get(f"/api/projects/{pid}/models").json()
    assert mv["active"].startswith("learner:")
    m = mv["versions"][0]["metrics"]
    assert m["learner"]["mask_map50"] >= m["zero_shot"]["mask_map50"]
    assert "names:" in fake_models.trained_on
    # unlabeled pool re-ranked by the learner
    props = client.get(f"/api/images/{ids[7]}/proposals").json()
    assert props["model_key"] == mv["active"]


def test_study_mode_blocks_ai_in_manual_condition(client, make_project):
    p = make_project(name="study", study_mode=True)
    ids = _upload(client, p["id"], 4)
    modes = {i: client.get(f"/api/images/{i}", params={"participant": "alice"}).json()["mode"] for i in ids}
    assert set(modes.values()) == {"manual", "assisted"}
    for i, m in modes.items():
        r = client.get(f"/api/images/{i}/proposals", params={"participant": "alice"})
        assert r.status_code == (403 if m == "manual" else 200)
    # counterbalanced: another participant gets the opposite condition on some images
    # counterbalancing: some participant gets the opposite condition on the same image
    others = [{i: client.get(f"/api/images/{i}", params={"participant": n}).json()["mode"] for i in ids}
              for n in ("bob", "carol", "dave", "erin", "frank")]
    assert any(o[ids[0]] != modes[ids[0]] for o in others)


def test_exif_orientation_is_baked_in(client, make_project):
    p = make_project(name="exif")
    img = Image.new("RGB", (300, 100), (200, 0, 0))
    exif = img.getexif()
    exif[0x0112] = 6  # rotate 90 CW on display
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    r = client.post(f"/api/projects/{p['id']}/images", files=[("files", ("phone.jpg", buf.getvalue(), "image/jpeg"))])
    iid = r.json()["ids"][0]
    meta = client.get(f"/api/images/{iid}").json()
    assert (meta["width"], meta["height"]) == (100, 300)


def test_validation_errors(client, make_project):
    p = make_project(name="val")
    ids = _upload(client, p["id"], 1)
    r = client.put(f"/api/images/{ids[0]}/annotations", json={"annotations": [{"class_id": 999999, "bbox": [0, 0, 5, 5]}]})
    assert r.status_code == 422
    r = client.post(f"/api/images/{ids[0]}/segment", json={})
    assert r.status_code == 422
    r = client.get(f"/api/projects/{p['id']}/export", params={"format": "xml"})
    assert r.status_code == 422
    r = client.post(f"/api/projects/{p['id']}/images", files=[("files", ("notes.txt", b"hello", "text/plain"))])
    assert r.json()["added"] == 0 and r.json()["skipped"]


def test_study_progress_is_per_participant(client, make_project):
    p = make_project(name="study2", study_mode=True)
    red = p["classes"][0]["id"]
    ids = _upload(client, p["id"], 3)
    # p1 and p2 are in opposite groups
    m1 = client.get(f"/api/images/{ids[0]}", params={"participant": "p1"}).json()["mode"]
    m2 = client.get(f"/api/images/{ids[0]}", params={"participant": "p2"}).json()["mode"]
    assert m1 != m2
    for who in ("p1", "p2"):
        seen = []
        nxt = client.get(f"/api/projects/{p['id']}/next", params={"participant": who}).json()["image_id"]
        while nxt:
            seen.append(nxt)
            # blank start even if the other participant already saved labels
            assert client.get(f"/api/images/{nxt}", params={"participant": who}).json()["annotations"] == []
            client.put(f"/api/images/{nxt}/annotations", json={
                "annotations": [{"class_id": red, "bbox": [60, 50, 80, 80]}], "status": "done",
                "session": {"participant": who, "mode": "manual", "events": [
                    {"type": "session_start", "t_ms": 0}, {"type": "box_draw", "t_ms": 3000}]}})
            nxt = client.get(f"/api/projects/{p['id']}/next", params={"participant": who, "after": nxt}).json()["image_id"]
        assert sorted(seen) == sorted(ids)


def test_any_image_format_is_normalised(client, make_project):
    """General-purpose ingestion: 16-bit greyscale (e.g. medical/microscopy exports) and transparent PNGs."""
    import numpy as np

    from app.db import Image as DbImage, session_scope

    p = make_project(name="formats", classes=[{"name": "lesion", "prompt": "dark round lesion"}])
    a = np.zeros((64, 96), dtype=np.uint16)
    a[16:48, 24:72] = 40000  # a bright square far above 255: a plain convert() would clip everything to white
    a[0, 0] = 1000
    b16 = io.BytesIO()
    Image.fromarray(a).save(b16, format="PNG")
    rgba = Image.new("RGBA", (80, 60), (0, 0, 0, 0))
    rgba.paste((10, 120, 200, 255), (20, 10, 60, 50))
    bt = io.BytesIO()
    rgba.save(bt, format="PNG")
    r = client.post(f"/api/projects/{p['id']}/images", files=[
        ("files", ("scan.png", b16.getvalue(), "image/png")),
        ("files", ("product.png", bt.getvalue(), "image/png")),
    ])
    ids = r.json()["ids"]
    assert len(ids) == 2
    with session_scope() as db:
        paths = [db.get(DbImage, i).path for i in ids]
    scan = np.asarray(Image.open(paths[0]))
    assert scan.dtype == np.uint8 and scan[30, 40] > 200 and scan[5, 5] < 50  # contrast kept, not clipped
    product = Image.open(paths[1]).convert("RGB")
    assert product.getpixel((2, 2)) == (255, 255, 255)  # transparent background becomes white, not black
    assert product.getpixel((40, 30)) == (10, 120, 200)


def test_labelled_objects_become_examples_for_zero_shot(client, make_project):
    """Few-shot suggestions: once an image is labelled, its objects are passed to the zero-shot model
    as visual prompts (class index + box) for the images that are still to be labelled."""
    from app.ml.registry import get_models

    p = make_project(name="fewshot", classes=[{"name": "widget", "prompt": ""}, {"name": "gizmo", "prompt": ""}])
    widget, gizmo = [c["id"] for c in p["classes"]]
    ids = _upload(client, p["id"], 3)
    client.get(f"/api/images/{ids[1]}/proposals")
    assert get_models().zero_shot.last_exemplars is None  # nothing labelled yet: text prompts only
    r = client.put(f"/api/images/{ids[0]}/annotations", json={"status": "done", "annotations": [
        {"class_id": gizmo, "polygons": [[10, 10, 50, 10, 50, 40, 10, 40]], "source": "sam"},
    ]})
    assert r.status_code == 200
    client.get(f"/api/images/{ids[1]}/proposals", params={"refresh": True})
    ex = get_models().zero_shot.last_exemplars
    assert ex and len(ex) == 1
    path, objs = ex[0]
    assert objs == [(1, [10.0, 10.0, 50.0, 40.0])]  # class index 1 = gizmo, box as xyxy


def test_export_then_import_round_trip(client, make_project):
    """A COCO export of one project imports into another with its labels; new classes are created."""
    src = make_project(name="src", classes=[{"name": "red"}, {"name": "blue"}])
    red, blue = [c["id"] for c in src["classes"]]
    ids = _upload(client, src["id"], 2)
    client.put(f"/api/images/{ids[0]}/annotations", json={"status": "done", "annotations": [
        {"class_id": red, "polygons": [[62, 52, 138, 52, 138, 128, 62, 128]], "source": "sam"},
        {"class_id": blue, "bbox": [205, 125, 70, 70], "source": "manual"},
    ]})
    z = client.get(f"/api/projects/{src['id']}/export", params={"format": "coco"}).content

    dst = make_project(name="dst", classes=[{"name": "RED"}])  # case-insensitive match, blue is new
    r = client.post(f"/api/projects/{dst['id']}/images", files=[("files", ("labelled.zip", z, "application/zip"))])
    body = r.json()
    assert body["added"] == 1 and body["imported"]["format"] == "coco"
    assert body["imported"]["objects"] == 2 and body["imported"]["new_classes"] == ["blue"]
    meta = client.get(f"/api/images/{body['ids'][0]}").json()
    assert meta["status"] == "done" and len(meta["annotations"]) == 2
    assert {a["source"] for a in meta["annotations"]} == {"imported"}


def test_import_yolo_segmentation_zip(client, make_project):
    p = make_project(name="yolo", classes=[{"name": "cell"}])
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("data.yaml", "names:\n  0: cell\n  1: nucleus\n")
        zf.writestr("images/train/a.png", synth_image())
        zf.writestr("labels/train/a.txt", "1 0.25 0.25 0.5 0.25 0.5 0.5 0.25 0.5\n0 0.75 0.75 0.2 0.2\n")
    r = client.post(f"/api/projects/{p['id']}/images", files=[("files", ("y.zip", zbuf.getvalue(), "application/zip"))])
    body = r.json()
    assert body["imported"]["objects"] == 2 and body["imported"]["new_classes"] == ["nucleus"]
    anns = client.get(f"/api/images/{body['ids'][0]}").json()["annotations"]
    w = client.get(f"/api/images/{body['ids'][0]}").json()["width"]
    poly = next(a for a in anns if a["polygons"])
    assert abs(poly["bbox"][0] - 0.25 * w) < 2  # normalised coordinates scaled to pixels


def test_dicom_upload(client, make_project):
    pydicom = pytest.importorskip("pydicom")
    import numpy as np
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset("ct.dcm", {}, file_meta=meta, preamble=b"\0" * 128)
    a = np.full((64, 80), 0, dtype=np.uint16)
    a[20:44, 30:60] = 1200
    ds.Rows, ds.Columns = a.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
    ds.WindowCenter, ds.WindowWidth = 0, 600
    ds.PixelData = a.tobytes()
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    p = make_project(name="dicom", classes=[{"name": "lesion"}])
    r = client.post(f"/api/projects/{p['id']}/images", files=[("files", ("ct.dcm", buf.getvalue(), "application/dicom"))])
    assert r.json()["added"] == 1, r.json()
    meta_ = client.get(f"/api/images/{r.json()['ids'][0]}").json()
    assert (meta_["width"], meta_["height"]) == (80, 64)


def test_delete_image(client, make_project):
    p = make_project(name="del")
    ids = _upload(client, p["id"], 2)
    assert client.delete(f"/api/images/{ids[0]}").status_code == 204
    assert client.get(f"/api/images/{ids[0]}").status_code == 404
    assert client.get(f"/api/projects/{p['id']}/images").json()["total"] == 1


class FakeDiscovery:
    name = "fake-pf"

    def discover(self, image_paths, conf=0.3, top=15):
        return [
            {"name": "red", "images": len(image_paths), "objects": 3, "mean_conf": 0.9, "score": 1.4,
             "example": {"path": image_paths[0], "bbox": [60, 50, 80, 80], "score": 0.9}},
            {"name": "square", "images": 1, "objects": 1, "mean_conf": 0.5, "score": 0.3, "example": None},
        ]


def test_project_without_classes_gets_class_suggestions(client, make_project, fake_models):
    """Start with images only: the app proposes class names (excluding ones the project already has)."""
    set_models_for_tests(Models(FakeZeroShot(), GrabCutSegmenter(), fake_models, FakeDiscovery()))
    p = make_project(name="discover", classes=[])
    assert p["classes"] == []
    ids = _upload(client, p["id"], 2)
    assert client.get(f"/api/images/{ids[0]}/proposals").json()["proposals"] == []  # nothing to look for yet
    r = client.post(f"/api/projects/{p['id']}/class-suggestions")
    body = r.json()
    assert body["sampled"] == 2 and [s["name"] for s in body["suggestions"]] == ["red", "square"]
    assert body["suggestions"][0]["example"]["image_id"] in ids
    client.patch(f"/api/projects/{p['id']}", json={"classes": [{"name": "red", "prompt": ""}]})
    names = [s["name"] for s in client.post(f"/api/projects/{p['id']}/class-suggestions").json()["suggestions"]]
    assert names == ["square"]  # already-added classes are not suggested again


class ExampleHungryZeroShot:
    """Finds the object only when given examples (like YOLOE on an unfamiliar class)."""

    name = "fake-hungry"

    def __init__(self, helps: bool):
        self.helps = helps

    def predict(self, image_path, prompts, conf, exemplars=None):
        hit = Detection(0, 0.9, [60, 50, 80, 80], [[60, 50, 140, 50, 140, 130, 60, 130]])
        miss = Detection(0, 0.9, [200, 120, 40, 40], [[200, 120, 240, 120, 240, 160, 200, 160]])
        if exemplars:
            return [hit] if self.helps else [miss]
        return [miss] if self.helps else [hit]


@pytest.mark.parametrize("helps,expected", [(True, "examples"), (False, "text")])
def test_examples_used_only_when_they_help(client, make_project, fake_models, helps, expected):
    """The app checks on held-out labelled images whether examples improve suggestions."""
    from app.db import Project, session_scope
    from app.services.proposals import decide_zero_shot_mode

    set_models_for_tests(Models(ExampleHungryZeroShot(helps), GrabCutSegmenter(), fake_models))
    p = make_project(name=f"decide-{helps}", classes=[{"name": "thing"}])
    cid = p["classes"][0]["id"]
    for iid in _upload(client, p["id"], 6):
        client.put(f"/api/images/{iid}/annotations", json={"status": "done", "annotations": [
            {"class_id": cid, "polygons": [[60, 50, 140, 50, 140, 130, 60, 130]], "source": "sam"}]})
    with session_scope() as db:
        info = decide_zero_shot_mode(db, db.get(Project, p["id"]))
    assert info["mode"] == expected and info["n_checked"] == 3
    assert (info["ap_examples"] > info["ap_text"]) == helps


class WeakLearner(FakeLearner):
    name = "fake-linear"

    def predict(self, weights, image_path, conf, n_classes):
        return []


def test_training_round_keeps_best_candidate_learner(client, make_project, monkeypatch):
    """LL_LEARNER_MODE=auto: every candidate trains on the same split; the best on validation is kept."""
    import app.config as cfg
    from dataclasses import replace

    s = replace(cfg.get_settings(), ml_backend="ultralytics", min_train_images=3)
    monkeypatch.setattr("app.api.routes.get_settings", lambda: s)
    monkeypatch.setattr("app.services.training.get_settings", lambda: s)
    good = FakeLearner()
    set_models_for_tests(Models(FakeZeroShot(), GrabCutSegmenter(), [WeakLearner(), good]))
    p = make_project(name="auto-learner", auto_train_every=0)
    red = p["classes"][0]["id"]
    ids = _upload(client, p["id"], 7)
    for i in ids[:6]:
        client.put(f"/api/images/{i}/annotations",
                   json={"annotations": [{"class_id": red, "polygons": [[60, 50, 140, 50, 140, 130, 60, 130]]}], "status": "done"})
    client.post(f"/api/projects/{p['id']}/train")
    from app.worker import run_once

    while run_once():
        pass
    v = client.get(f"/api/projects/{p['id']}/models").json()["versions"][0]
    assert v["base_model"] == "fake-yolo"
    assert set(v["metrics"]["candidates"]) == {"fake-linear", "fake-yolo"}
    assert v["metrics"]["candidates"]["fake-yolo"] > v["metrics"]["candidates"]["fake-linear"]
    # the losing candidate's weights are not kept
    from app.config import get_settings as gs

    kept = [f.name for f in (gs().weights_dir / "learners" / f"project{p['id']}").glob("*.pt")]
    assert kept and all("fake-yolo" in n for n in kept)
