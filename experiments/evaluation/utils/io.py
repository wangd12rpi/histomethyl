from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Mapping

import numpy as np
import torch


def read_manifest(folder: Path) -> Dict[str, Path]:
    """
    Read a manifest.jsonl mapping sample_id -> path (torch saved tensor).

    Each line is expected to be JSON with keys:
      - sample_id: str
      - path: str (absolute or relative)

    If 'path' is relative, it is resolved relative to `folder`.
    """
    folder = Path(folder)
    manifest = folder / "manifest.jsonl"
    if not manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest}")

    mapping: Dict[str, Path] = {}
    with manifest.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sid = str(row["sample_id"])
            p = Path(row["path"])
            if not p.is_absolute():
                p = folder / p
            mapping[sid] = p

    if not mapping:
        raise ValueError(f"Manifest at {manifest} is empty.")
    return mapping


def load_vectors(
    sample_ids: List[str],
    manifest: Mapping[str, Path],
    *,
    desc: str,
) -> Dict[str, np.ndarray]:
    """
    Load vectors for the given sample_ids using a manifest mapping.
    """
    result: Dict[str, np.ndarray] = {}
    for sid in sample_ids:
        p = manifest.get(sid)
        if p is None:
            raise KeyError(f"Missing vector for sample_id={sid!r} in manifest.")
        if not p.exists():
            raise FileNotFoundError(f"Vector file missing for sample_id={sid!r}: {p}")

        vec = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(vec, torch.Tensor):
            arr = vec.detach().cpu().numpy()
        else:
            arr = np.asarray(vec)
        result[sid] = arr

    return result