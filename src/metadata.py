"""Reference metadata lookup (kept separate from the model prediction).

Rules enforced here:
* Keys must be the exact class names from the checkpoint.
* ``venom_status`` must be one of ``Venomous``, ``Non-Venomous``, ``Unknown``;
  anything else is downgraded to ``Unknown``.
* A record without a ``source`` is treated as unverified and its venom status
  is reported as ``Unknown``.
* Nothing is ever inferred from a class name.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_METADATA_PATH = PROJECT_ROOT / "data" / "venom_info.json"

VALID_STATUSES = ("Venomous", "Non-Venomous", "Unknown")


class MetadataError(RuntimeError):
    pass


@dataclass
class ClassInfo:
    class_name: str
    venom_status: str = "Unknown"
    common_name: Optional[str] = None
    scientific_name: Optional[str] = None
    source: Optional[str] = None
    source_note: Optional[str] = None
    found: bool = False

    @property
    def is_species_record(self) -> bool:
        return bool(self.scientific_name)


@dataclass
class Metadata:
    label_type: str
    dataset_name: Optional[str]
    dataset_url: Optional[str]
    records: Dict[str, dict]

    def lookup(self, class_name: str) -> ClassInfo:
        rec = self.records.get(class_name)
        if not isinstance(rec, dict):
            return ClassInfo(class_name=class_name)

        status = rec.get("venom_status") or "Unknown"
        if status not in VALID_STATUSES:
            status = "Unknown"
        source = rec.get("source") or None
        if not source:
            status = "Unknown"  # unsourced records are not shown as verified

        return ClassInfo(
            class_name=class_name,
            venom_status=status,
            common_name=rec.get("common_name") or None,
            scientific_name=rec.get("scientific_name") or None,
            source=source,
            source_note=rec.get("source_note") or None,
            found=True,
        )

    def missing_for(self, class_names: List[str]) -> List[str]:
        return [c for c in class_names if c not in self.records]


def load_metadata(path: Optional[Path] = None) -> Metadata:
    p = Path(path) if path else DEFAULT_METADATA_PATH
    if not p.is_file():
        raise MetadataError("Reference metadata file 'data/venom_info.json' was not found.")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MetadataError("Reference metadata file could not be parsed.") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("classes"), dict):
        raise MetadataError("Reference metadata file has an invalid structure.")

    ds = raw.get("dataset") or {}
    return Metadata(
        label_type=str(raw.get("label_type", "species")),
        dataset_name=ds.get("name"),
        dataset_url=ds.get("url"),
        records=raw["classes"],
    )
