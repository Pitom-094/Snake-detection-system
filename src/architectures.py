"""Model architectures recovered verbatim from ``extend_snake.ipynb``.

Only architectures that actually appear in the training notebook are defined
here. The checkpoint shipped with the project (``snake_model.pth``) was saved
from notebook cell 42 using the variable ``model``, whose last assignment is
the custom ``Mycnn`` defined in cells 19/20 (classifier input 128*28*28).

The ResNet18 builders are included only so that a future re-export of the
notebook's ResNet18 models can be loaded without code changes; the
architecture is chosen automatically from the checkpoint's state-dict keys,
never assumed.
"""

from __future__ import annotations

import torch.nn as nn
from torchvision import models


class Mycnn(nn.Module):
    """Custom CNN exactly as defined in notebook cells 19/20."""

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 224 -> 112

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 112 -> 56

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 56 -> 28
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 28 * 28, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, self.num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def build_resnet18_standard(num_classes: int) -> nn.Module:
    """ResNet18 with a plain Linear head (notebook cell 25)."""
    m = models.resnet18(weights=None)  # weights come from the checkpoint
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def build_resnet18_robust(num_classes: int) -> nn.Module:
    """ResNet18 with Dropout + Linear head (notebook cell 28)."""
    m = models.resnet18(weights=None)
    m.fc = nn.Sequential(nn.Dropout(p=0.5), nn.Linear(m.fc.in_features, num_classes))
    return m


# Human-readable descriptions keyed by detected architecture id.
ARCHITECTURE_LABELS = {
    "mycnn": "Custom CNN (Mycnn: 3x Conv-ReLU-BN-MaxPool + 3-layer MLP head)",
    "resnet18_robust": "ResNet18 (Dropout + Linear head)",
    "resnet18_standard": "ResNet18 (Linear head)",
}


def detect_architecture(state_dict: dict) -> str:
    """Identify the architecture from state-dict key names.

    Raises ``ValueError`` if the keys do not match any known notebook model.
    """
    keys = set(state_dict.keys())
    if "features.0.weight" in keys and "classifier.7.weight" in keys:
        return "mycnn"
    if "layer4.0.conv1.weight" in keys and "fc.1.weight" in keys:
        return "resnet18_robust"
    if "layer4.0.conv1.weight" in keys and "fc.weight" in keys:
        return "resnet18_standard"
    raise ValueError(
        "Checkpoint state-dict keys do not match any architecture defined in "
        "the training notebook."
    )


def build_model(arch: str, num_classes: int) -> nn.Module:
    if arch == "mycnn":
        return Mycnn(in_channels=3, num_classes=num_classes)
    if arch == "resnet18_robust":
        return build_resnet18_robust(num_classes)
    if arch == "resnet18_standard":
        return build_resnet18_standard(num_classes)
    raise ValueError(f"Unknown architecture id: {arch}")
