from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

ManifestMap = Dict[str, Path]  # cache key -> vector path


@dataclass(slots=True)
class CacheIndex:
    model_embedders: Dict[str, List[str]]
    manifests: Dict[Tuple[str, str], ManifestMap]  # (model, embedder) -> discovered vector paths


def _discover_vectors(embedder_dir: Path) -> ManifestMap:
    out: ManifestMap = {}
    for vec_path in sorted(embedder_dir.glob("*.pt")):
        if not vec_path.is_file():
            continue
        out[vec_path.stem] = vec_path
    return out


def discover_cache(cache_dir: Path) -> CacheIndex:
    """
    Discover cached embeddings under:

      cache/
        <model_name>/
          <embedder>/
            *.pt

    We ignore manifest.jsonl entirely and use the cached .pt filenames directly.
    The cache key is the .pt filename stem.
    """
    cache_dir = Path(cache_dir)
    if not cache_dir.is_dir():
        raise FileNotFoundError(f"Cache directory not found: {cache_dir}")

    model_embedders: Dict[str, List[str]] = {}
    manifests: Dict[Tuple[str, str], ManifestMap] = {}

    for model_dir in sorted(cache_dir.iterdir()):
        if not model_dir.is_dir():
            continue

        model_name = model_dir.name
        embedders: List[str] = []

        for embedder_dir in sorted(model_dir.iterdir()):
            if not embedder_dir.is_dir():
                continue

            embedder_name = embedder_dir.name
            m = _discover_vectors(embedder_dir)
            if not m:
                continue

            manifests[(model_name, embedder_name)] = m
            embedders.append(embedder_name)

        if embedders:
            model_embedders[model_name] = embedders

    if not model_embedders:
        raise RuntimeError(
            f"No model+embedder combinations found under {cache_dir}. "
            f"Expected layout: cache/<model_name>/<embedder>/*.pt"
        )

    return CacheIndex(model_embedders=model_embedders, manifests=manifests)