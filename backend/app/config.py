"""Runtime configuration, read once from environment variables.

Every model choice is overridable so the evaluation scripts and the app can be pinned to the
exact checkpoints reported in the paper (see README -> "Reproducing the evaluation").
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _cuda_available() -> bool:
    try:
        import torch  # noqa: WPS433 (optional heavy import)

        return bool(torch.cuda.is_available())
    except Exception:  # torch missing or broken -> CPU
        return False


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    database_url: str
    # "ultralytics" = real models (SAM 3 / YOLOE-26 / SAM 2.1 / YOLO26)
    # "lite"        = no deep learning; OpenCV GrabCut for click/box segmentation (CI, tiny laptops)
    ml_backend: str
    device: str
    weights_dir: Path
    zero_shot_model: str
    sam_model: str
    learner_base: str
    learner_imgsz: int
    learner_epochs: int
    learner_batch: int  # 0 = auto (fills 60% of GPU memory)
    sam_refine_proposals: bool
    sam_zoom: bool
    learner_mode: str  # auto | full | linear
    linear_base: str  # YOLOE checkpoint for the linear-probe candidate
    learner_lr0: float  # 0 = Ultralytics auto
    tiles: int  # sliced inference grid for suggestions (1 = off, 2 = full image + 2x2 tiles)
    exemplar_blend: float  # few-shot suggestions: weight of labelled examples vs. text prompt (0 = text only)
    max_exemplar_images: int  # labelled images used as visual prompts
    discovery_model: str  # prompt-free model that suggests class names ("" = off)
    prelabel_conf: float
    auto_train_every: int
    min_train_images: int
    idle_cap_seconds: float
    cors_origins: list[str] = field(default_factory=list)

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def thumbs_dir(self) -> Path:
        return self.data_dir / "thumbs"

    @property
    def runs_dir(self) -> Path:
        return self.data_dir / "runs"

    @property
    def exports_dir(self) -> Path:
        return self.data_dir / "exports"

    @property
    def gpu(self) -> bool:
        return self.device not in ("cpu", "")


@lru_cache
def get_settings() -> Settings:
    data_dir = Path(_env("LL_DATA_DIR", "./data")).resolve()
    weights_dir = Path(_env("LL_WEIGHTS_DIR", str(data_dir / "weights"))).resolve()
    device = _env("LL_DEVICE", "auto")
    if device == "auto":
        device = "0" if _cuda_available() else "cpu"
    gpu = device != "cpu"

    # Model defaults scale with hardware. On a GPU we use the strongest available checkpoints; on CPU
    # we keep interactive latency under ~1 s per click.
    zero_shot = _env("LL_ZERO_SHOT_MODEL", "auto")
    if zero_shot == "auto":
        # SAM 3 weights are gated (Meta licence) and cannot be auto-downloaded: use them when the user
        # placed sam3.pt in the weights folder, else fall back to ungated YOLOE-26.
        if (weights_dir / "sam3.pt").exists():
            zero_shot = str(weights_dir / "sam3.pt")
        else:
            zero_shot = "yoloe-26l-seg.pt" if gpu else "yoloe-26s-seg.pt"
    sam = _env("LL_SAM_MODEL", "auto")
    if sam == "auto":
        sam = "sam2.1_b.pt" if gpu else "sam2.1_t.pt"
    learner = _env("LL_LEARNER_BASE", "auto")
    if learner == "auto":
        learner = "yolo26s-seg.pt" if gpu else "yolo26n-seg.pt"

    return Settings(
        data_dir=data_dir,
        database_url=_env("LL_DATABASE_URL", f"sqlite:///{data_dir / 'labelloop.db'}"),
        ml_backend=_env("LL_ML_BACKEND", "ultralytics"),
        device=device,
        weights_dir=weights_dir,
        zero_shot_model=zero_shot,
        sam_model=sam,
        learner_base=learner,
        learner_imgsz=int(_env("LL_LEARNER_IMGSZ", "960" if gpu else "640")),
        learner_epochs=int(_env("LL_LEARNER_EPOCHS", "60" if gpu else "15")),
        learner_batch=int(_env("LL_LEARNER_BATCH", "0")),
        sam_refine_proposals=_env("LL_SAM_REFINE", "1") == "1",
        sam_zoom=_env("LL_SAM_ZOOM", "1") == "1",
        # auto = train a YOLOE linear probe and a full YOLO26 fine-tune each round, keep the better one
        learner_mode=_env("LL_LEARNER_MODE", "auto"),
        linear_base=_env("LL_LINEAR_BASE", "yoloe-26s-seg.pt"),
        learner_lr0=float(_env("LL_LEARNER_LR0", "0")),
        tiles=int(_env("LL_TILES", "2")),
        exemplar_blend=float(_env("LL_EXEMPLAR_BLEND", "0.5")),
        max_exemplar_images=int(_env("LL_MAX_EXEMPLAR_IMAGES", "16")),
        discovery_model=_env("LL_DISCOVERY_MODEL", "yoloe-26s-seg-pf.pt"),
        prelabel_conf=float(_env("LL_PRELABEL_CONF", "0.1")),
        auto_train_every=int(_env("LL_AUTO_TRAIN_EVERY", "25")),
        min_train_images=int(_env("LL_MIN_TRAIN_IMAGES", "10")),
        idle_cap_seconds=float(_env("LL_IDLE_CAP_SECONDS", "30")),
        cors_origins=[o for o in _env("LL_CORS_ORIGINS", "*").split(",") if o],
    )


def ensure_dirs(s: Settings) -> None:
    for d in (s.data_dir, s.images_dir, s.thumbs_dir, s.runs_dir, s.exports_dir, s.weights_dir):
        d.mkdir(parents=True, exist_ok=True)
