"""Lazy singleton access to the configured models."""
from __future__ import annotations

import logging
from functools import lru_cache

from ..config import get_settings

log = logging.getLogger(__name__)


class Models:
    def __init__(self, zero_shot, segmenter, learner, discovery=None):
        self.zero_shot = zero_shot
        self.segmenter = segmenter
        # one learner, or several candidates that are all trained each round (the best one is kept)
        self.learners = list(learner) if isinstance(learner, (list, tuple)) else [learner]
        self.learner = self.learners[0]
        self.discovery = discovery  # suggests class names from images; None when unavailable

    def learner_for(self, name: str):
        """The learner that trained a model version (by its name), for loading its weights."""
        return next((lr for lr in self.learners if lr.name == name), self.learner)

    def describe(self) -> dict:
        s = get_settings()
        return {
            "backend": s.ml_backend,
            "device": s.device,
            "zero_shot": self.zero_shot.name,
            "segmenter": self.segmenter.name,
            "learner": " + ".join(lr.name for lr in self.learners),
        }


def _resolve(path: str) -> str:
    """Prefer a copy in the weights volume (persisted across container restarts)."""
    s = get_settings()
    cand = s.weights_dir / path
    return str(cand) if cand.exists() else path


_override: Models | None = None


def get_models() -> Models:
    return _override if _override is not None else _build()


@lru_cache
def _build() -> Models:
    s = get_settings()
    if s.ml_backend == "lite":
        from .lite import GrabCutSegmenter, NoLearner, NoZeroShot

        return Models(NoZeroShot(), GrabCutSegmenter(), NoLearner())
    if s.ml_backend == "ultralytics":
        from .ultra import UltralyticsClassDiscovery, UltralyticsLearner, UltralyticsSAM, UltralyticsZeroShot

        return Models(
            UltralyticsZeroShot(_resolve(s.zero_shot_model), s.device, tiles=s.tiles, exemplar_blend=s.exemplar_blend,
                                max_exemplar_images=s.max_exemplar_images),
            UltralyticsSAM(_resolve(s.sam_model), s.device, zoom=s.sam_zoom),
            _learners(s),
            UltralyticsClassDiscovery(_resolve(s.discovery_model), s.device) if s.discovery_model else None,
        )
    raise ValueError(f"Unknown LL_ML_BACKEND={s.ml_backend!r}")


def _learners(s):
    from .ultra import UltralyticsLearner

    full_base = s.learner_base
    if s.learner_mode == "auto" and full_base.startswith("yoloe"):
        full_base = "yolo26s-seg.pt" if s.device != "cpu" else "yolo26n-seg.pt"  # the linear candidate covers YOLOE
    full = UltralyticsLearner(_resolve(full_base), s.device, mode="full", lr0=s.learner_lr0 or None, tiles=s.tiles)
    if s.learner_mode == "auto":
        # Neither learner wins everywhere: in our evaluation a YOLOE linear probe learns faster on
        # litter (TACO) but plateaus on endoscopy (Kvasir-SEG), where full fine-tuning is far better.
        # A general tool should not make the user guess, so it trains both and keeps the better one
        # on the project's own validation images.
        linear = UltralyticsLearner(_resolve(s.linear_base), s.device, mode="linear", lr0=2e-4, tiles=s.tiles)
        return [linear, full]
    if s.learner_mode == "linear":
        return UltralyticsLearner(_resolve(s.linear_base), s.device, mode="linear", lr0=s.learner_lr0 or 2e-4, tiles=s.tiles)
    return full


def set_models_for_tests(models: Models | None) -> None:
    global _override
    _override = models
