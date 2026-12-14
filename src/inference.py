"""Prediction engine.

The model was trained with ``nn.CrossEntropyLoss`` (notebook cell 18), so it
returns raw multiclass logits of shape ``[N, num_classes]``. Scores are
obtained with a single softmax. The predicted index is mapped back to the
class name stored in the checkpoint (``train_dataset.classes``, i.e. the
alphabetically sorted folder names: ['Non Venomous', 'Venomous']).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
from PIL import Image

from .model_loader import LoadedModel
from .preprocessing import preprocess


class InferenceError(RuntimeError):
    pass


@dataclass
class ClassScore:
    index: int
    class_name: str
    score: float  # softmax output in [0, 1]; not a calibrated probability


@dataclass
class PredictionResult:
    top_class: str
    top_index: int
    top_score: float
    ranked: List[ClassScore]  # all classes, highest score first
    logits: List[float]

    def top_k(self, k: int = 3) -> List[ClassScore]:
        return self.ranked[: min(k, len(self.ranked))]


def scores_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Convert a ``[1, C]`` logit tensor into scores."""
    if logits.ndim != 2 or logits.shape[0] != 1:
        raise InferenceError(f"Unexpected model output shape {tuple(logits.shape)}.")
    if not torch.isfinite(logits).all():
        raise InferenceError("Model produced non-finite outputs.")
    if logits.shape[1] == 1:
        # Single-logit binary head (not used by the notebook's models, kept for safety).
        p = torch.sigmoid(logits)[0, 0]
        return torch.stack([1 - p, p])
    return torch.softmax(logits, dim=1)[0]


def predict_tensor(lm: LoadedModel, tensor: torch.Tensor) -> PredictionResult:
    tensor = tensor.to(lm.device)
    with torch.inference_mode():
        logits = lm.model(tensor)
    scores = scores_from_logits(logits).cpu()

    if scores.shape[0] != len(lm.class_names):
        raise InferenceError(
            f"Model returned {scores.shape[0]} scores but {len(lm.class_names)} classes are defined."
        )

    order = torch.argsort(scores, descending=True).tolist()
    ranked = [ClassScore(i, lm.class_names[i], float(scores[i])) for i in order]
    best = ranked[0]
    return PredictionResult(
        top_class=best.class_name,
        top_index=best.index,
        top_score=best.score,
        ranked=ranked,
        logits=[float(v) for v in logits[0].cpu()],
    )


def predict_image(lm: LoadedModel, img: Image.Image) -> PredictionResult:
    return predict_tensor(lm, preprocess(img, lm.img_size))
