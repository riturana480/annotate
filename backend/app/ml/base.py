"""Model interfaces. The app only talks to these, so models can be swapped without touching the API."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, Sequence

from ..geometry import Polygons


@dataclass
class Detection:
    class_index: int  # index into the project's ordered class list
    score: float
    bbox: list[float]  # [x, y, w, h]
    polygons: Polygons = field(default_factory=list)


@dataclass
class SegmentResult:
    polygons: Polygons
    bbox: list[float]
    score: float


@dataclass
class TrainResult:
    weights_path: Path
    metrics: dict


# Labelled examples the zero-shot model can learn from without training:
# [(image path, [(class index, [x0, y0, x1, y1]), ...]), ...]
Exemplars = Sequence[tuple[str, Sequence[tuple[int, Sequence[float]]]]]


class ZeroShotDetector(Protocol):
    """Open-vocabulary detector+segmenter: finds every instance of each class, described by a text
    prompt and, once the user has labelled some, by example objects (visual prompts)."""

    name: str

    def predict(
        self, image_path: str, prompts: Sequence[str], conf: float, exemplars: Exemplars | None = None
    ) -> list[Detection]: ...


class PromptSegmenter(Protocol):
    """Interactive segmenter: one object from clicks and/or a box."""

    name: str

    def segment(
        self,
        image_key: str,
        image_path: str,
        points: Sequence[Sequence[float]] | None,
        labels: Sequence[int] | None,
        box_xyxy: Sequence[float] | None,
    ) -> SegmentResult | None: ...


class Learner(Protocol):
    """Closed-set model fine-tuned on the user's own confirmed labels."""

    name: str
    warm_start: bool  # True when the learner starts from the zero-shot model (class names = prompts)

    def predict(
        self, weights: str, image_path: str, conf: float, n_classes: int
    ) -> list[Detection]: ...

    def train(
        self, data_yaml: Path, out_dir: Path, epochs: int, imgsz: int, progress_cb=None, batch: int = 0
    ) -> TrainResult: ...
