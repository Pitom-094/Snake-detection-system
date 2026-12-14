"""Safe loading of the trained PyTorch checkpoint.

The notebook (cell 42) saved the checkpoint as::

    {
        "model_state_dict": model.state_dict(),
        "class_names": ['Non Venomous', 'Venomous'],
        "num_classes": 2,
        "img_size": 224,
    }

Loading uses ``weights_only=True`` so that no arbitrary pickled Python objects
are executed. Raw state dicts and ``state_dict`` keyed checkpoints are also
supported; in that case class names must be available from the checkpoint or
the caller must supply them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn

from .architectures import ARCHITECTURE_LABELS, build_model, detect_architecture

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Searched in order. ``models/`` is the documented location; the project root
# is kept as a fallback because the checkpoint was originally placed there.
DEFAULT_CHECKPOINT_CANDIDATES = (
    PROJECT_ROOT / "models" / "snake_model.pth",
    PROJECT_ROOT / "snake_model.pth",
)

DEFAULT_IMG_SIZE = 224  # notebook cell 9: transforms.Resize((224, 224))


class ModelLoadError(RuntimeError):
    """Raised for any user-reportable checkpoint / model problem."""


@dataclass
class LoadedModel:
    model: nn.Module
    class_names: List[str]
    img_size: int
    architecture: str
    device: torch.device
    checkpoint_path: Path
    num_parameters: int
    output_dim: int
    extra: dict = field(default_factory=dict)

    @property
    def architecture_label(self) -> str:
        return ARCHITECTURE_LABELS.get(self.architecture, self.architecture)


def find_checkpoint(explicit: Optional[Path] = None) -> Path:
    if explicit is not None:
        p = Path(explicit)
        if p.is_file():
            return p
        raise ModelLoadError(f"Model checkpoint not found: {p.name}")
    for candidate in DEFAULT_CHECKPOINT_CANDIDATES:
        if candidate.is_file():
            return candidate
    raise ModelLoadError(
        "Model checkpoint 'snake_model.pth' was not found. Place it in the "
        "'models/' folder of the project."
    )


def _extract_state_dict(ckpt) -> tuple[dict, dict]:
    """Return (state_dict, metadata) from supported checkpoint layouts."""
    if not isinstance(ckpt, dict):
        raise ModelLoadError("Unsupported checkpoint format (expected a dictionary).")

    for key in ("model_state_dict", "state_dict"):
        if key in ckpt and isinstance(ckpt[key], dict):
            meta = {k: v for k, v in ckpt.items() if k != key}
            return ckpt[key], meta

    # Raw state dict: every value is a tensor.
    if ckpt and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        return ckpt, {}

    raise ModelLoadError("Checkpoint does not contain a recognisable model state dict.")


def select_device(prefer_gpu: bool = False) -> torch.device:
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(
    checkpoint_path: Optional[Path] = None,
    class_names: Optional[List[str]] = None,
    prefer_gpu: bool = False,
) -> LoadedModel:
    path = find_checkpoint(checkpoint_path)
    device = select_device(prefer_gpu)

    try:
        ckpt = torch.load(path, map_location=torch.device("cpu"), weights_only=True)
    except Exception as exc:  # corrupted file / unsafe content / wrong format
        raise ModelLoadError(
            "The model checkpoint could not be read safely. It may be corrupted "
            "or contain unsupported objects."
        ) from exc

    state_dict, meta = _extract_state_dict(ckpt)

    names = meta.get("class_names") or class_names
    if not names:
        raise ModelLoadError(
            "Class names are missing from the checkpoint and none were supplied."
        )
    names = [str(n) for n in names]

    num_classes = int(meta.get("num_classes", len(names)))
    if num_classes != len(names):
        raise ModelLoadError(
            f"Checkpoint metadata mismatch: num_classes={num_classes} but "
            f"{len(names)} class names."
        )

    img_size = int(meta.get("img_size", DEFAULT_IMG_SIZE))

    try:
        arch = detect_architecture(state_dict)
    except ValueError as exc:
        raise ModelLoadError(str(exc)) from exc

    model = build_model(arch, num_classes)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise ModelLoadError(
            "Checkpoint weights do not match the reconstructed architecture."
        ) from exc

    model.to(device)
    model.eval()

    # Dummy forward pass: verifies the input size and output dimension.
    with torch.inference_mode():
        dummy = torch.zeros(1, 3, img_size, img_size, device=device)
        out = model(dummy)
    if out.ndim != 2 or out.shape[0] != 1 or out.shape[1] != num_classes:
        raise ModelLoadError(
            f"Unexpected model output shape {tuple(out.shape)}; expected (1, {num_classes})."
        )

    n_params = sum(p.numel() for p in model.parameters())

    return LoadedModel(
        model=model,
        class_names=names,
        img_size=img_size,
        architecture=arch,
        device=device,
        checkpoint_path=path,
        num_parameters=n_params,
        output_dim=int(out.shape[1]),
        extra={k: v for k, v in meta.items() if k not in {"class_names", "num_classes", "img_size"}},
    )
