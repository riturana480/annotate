import io
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_tmp = tempfile.mkdtemp(prefix="ll-test-")
os.environ.update(
    {
        "LL_DATA_DIR": _tmp,
        "LL_ML_BACKEND": "lite",
        "LL_DEVICE": "cpu",
        "LL_MIN_TRAIN_IMAGES": "3",
        "LL_DATABASE_URL": f"sqlite:///{_tmp}/test.db",
    }
)


def synth_image(w=320, h=240, boxes=((60, 50, 140, 130), (200, 120, 280, 200)), fmt="PNG", exif=None) -> bytes:
    """Grey background with saturated rectangles: easy targets for GrabCut and exact ground truth."""
    arr = np.full((h, w, 3), 128, np.uint8)
    arr += np.random.default_rng(0).integers(0, 12, arr.shape, dtype=np.uint8)
    colors = [(220, 30, 30), (30, 30, 220), (30, 200, 30)]
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        arr[y0:y1, x0:x1] = colors[i % 3]
    buf = io.BytesIO()
    im = Image.fromarray(arr)
    if exif is not None:
        im.save(buf, format="JPEG", exif=exif)
    else:
        im.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def make_project(client):
    def _make(**kw):
        body = {
            "name": kw.pop("name", "test"),
            "classes": kw.pop("classes", [{"name": "red", "prompt": "red square"}, {"name": "blue", "prompt": "blue square"}]),
            **kw,
        }
        r = client.post("/api/projects", json=body)
        assert r.status_code == 201, r.text
        return r.json()

    return _make
