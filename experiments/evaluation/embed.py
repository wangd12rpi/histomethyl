from __future__ import annotations

import argparse
import gc
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Mapping, Sequence, Set

import numpy as np
import torch
from omegaconf import OmegaConf

from hescape._utils import find_root
from hescape.evaluation import (
    ClipDnaEmbeddingExtractor,
    ClipImageEmbeddingExtractor,
    ClipModelConfig,
    CpGPTBaseEmbeddingExtractor,
    ImageEncoderBaseEmbeddingExtractor,
    SampleIndex,
    load_samples,
)

logger = logging.getLogger(__name__)


def _project_root() -> Path:
    return Path(find_root()).resolve()


def _load_cfg(config_path: Path | None = None) -> dict:
    """
    Read an embedding YAML with ${project_root} resolver
    and return it as a plain Python dict.
    """
    OmegaConf.register_new_resolver("project_root", lambda: str(_project_root()), replace=True)
    cfg_path = config_path or (_project_root() / "experiments" / "eval_configs" / "embed.yaml")
    cfg = OmegaConf.load(cfg_path)
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _save_per_sample(folder: Path, mapping: Mapping[str, np.ndarray]) -> None:
    """
    Persist one tensor per sample and refresh the JSONL manifest.

    Layout:
        folder/
          <sample_id>.pt
          manifest.jsonl

    Existing sample tensors are left in place so embedding can resume after
    interrupted runs and new cohorts can be appended without recomputing old ones.
    """
    _ensure_dir(folder)

    for sid, vec in mapping.items():
        out = folder / f"{sid}.pt"
        tmp = folder / f"{sid}.pt.tmp"
        torch.save(torch.as_tensor(vec, dtype=torch.float32), tmp)
        tmp.replace(out)

    _write_manifest(folder)


def _write_manifest(folder: Path) -> None:
    manifest: List[dict] = [
        {"sample_id": pt_file.stem, "path": str(pt_file)}
        for pt_file in sorted(folder.glob("*.pt"))
        if pt_file.is_file()
    ]
    tmp = folder / "manifest.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as f:
        for row in manifest:
            f.write(json.dumps(row) + "\n")
    tmp.replace(folder / "manifest.jsonl")


def _missing_samples(folder: Path, dataset: SampleIndex) -> List[Any]:
    _ensure_dir(folder)
    existing = {pt_file.stem for pt_file in folder.glob("*.pt") if pt_file.is_file()}
    return [sample for sample in dataset if sample.sample_id not in existing]


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _embed_and_save_chunks(
    extractor: Any,
    samples: Sequence[Any],
    target_root: Path,
    *,
    chunk_size: int,
    label: str,
) -> None:
    for start in range(0, len(samples), chunk_size):
        chunk = samples[start: start + chunk_size]
        logger.info(
            "Embedding %s chunk %d-%d/%d",
            label,
            start + 1,
            start + len(chunk),
            len(samples),
        )
        mapping = extractor.embed(chunk)
        _save_per_sample(target_root, mapping)


def _infer_hparams_path(run_dir: Path) -> Path:
    """
    Fixed convention:
      <run_dir>/csv_logger/version_0/hparams.yaml

    If missing, raise.
    """
    p = run_dir / "csv_logger" / "version_0" / "hparams.yaml"
    if not p.is_file():
        raise FileNotFoundError(f"hparams.yaml not found: {p}")
    return p


def _wants_clip_image_embedder(embedders: Set[str]) -> bool:
    return any(name in embedders for name in {"clip_gigapath", "clip_titan", "clip_prism", "clip_feather"})


def _infer_clip_image_embedder_name(hparams_path: Path) -> str:
    hp = OmegaConf.to_container(OmegaConf.load(hparams_path), resolve=True)
    img_enc_name = str(hp["model"]["litmodule"]["img_enc_name"])
    if img_enc_name == "prism":
        return "clip_prism"
    if img_enc_name == "feather":
        return "clip_feather"
    if img_enc_name == "titan":
        return "clip_titan"
    return "clip_gigapath"


def _trident_combo_to_image_model_name(patch_encoder: str, slide_encoder: str | None) -> str:
    patch = str(patch_encoder)
    slide = None if slide_encoder is None else str(slide_encoder)

    if patch == "virchow" and slide == "prism":
        return "prism"
    if patch == "conch_v15" and slide == "titan":
        return "titan"
    if patch == "conch_v15" and slide == "feather":
        return "feather"
    if patch == "gigapath" and slide == "gigapath":
        return "gigapath"

    raise ValueError(
        "Unsupported TRIDENT baseline combination "
        f"(patch_encoder={patch!r}, slide_encoder={slide!r}) for shared ImageEncoder baseline."
    )


@dataclass(slots=True)
class ModelJob:
    """Description of a single embedding job."""
    model_name: str
    kind: str  # "clip", "image_base", "cpgpt_base"
    embedders: Set[str]
    clip_config: ClipModelConfig | None = None
    image_model_name: str | None = None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build per-sample embedding caches for evaluation.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Embedding config YAML. Defaults to experiments/eval_configs/embed.yaml.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional sample limit for smoke tests after dataset filtering.",
    )
    return parser.parse_args()


def _load_dataset(
    ds_cfg: Mapping[str, Any],
    *,
    require_dnameth: bool,
) -> SampleIndex:
    """
    Load the unified dataset once and apply optional TCGA project filtering.

    Config expects:
      dataset.index_path
      dataset.root_dir
      dataset.tcga.field (optional)
      dataset.tcga.projects (optional list; null means "all")
    """
    index_path = ds_cfg["index_path"]
    root_dir = ds_cfg["root_dir"]

    dataset: SampleIndex = load_samples(
        index_path=index_path,
        root_dir=root_dir,
        cpgpt_vocab_path=ds_cfg.get("cpgpt_vocab_path"),
        processed_beta_dir=ds_cfg.get("processed_beta_dir"),
        dropna=bool(ds_cfg.get("dropna", True)),
        require_dnameth=require_dnameth,
    )
    before = len(dataset)

    tcga_cfg: Mapping[str, Any] = ds_cfg.get("tcga", {}) or {}
    project_field: str | None = tcga_cfg.get("field")
    allowed_projects: Sequence[str] | None = tcga_cfg.get("projects")

    if project_field and allowed_projects:
        allowed_set = {str(x) for x in allowed_projects}
        dataset = dataset.filter(lambda s: s.get(project_field) in allowed_set)
        after = len(dataset)
        logger.info(
            "Dataset: filtered by %s in %s -> %d -> %d samples",
            project_field,
            sorted(allowed_set),
            before,
            after,
        )
    else:
        logger.info("Dataset: loaded %d samples (no project filter)", before)

    return dataset


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = _parse_args()
    cfg = _load_cfg(args.config)

    cache_dir = Path(cfg["cache"]["dir"]).resolve()
    _ensure_dir(cache_dir)

    # Runtime settings
    runtime: Mapping[str, Any] = cfg.get("runtime", {}) or {}
    device: str | None = runtime.get("device")
    batch_size: int = int(runtime.get("batch_size", 8))
    normalize_output: bool = bool(runtime.get("normalize_output", True))

    jobs: List[ModelJob] = []
    require_dnameth: bool = False

    # ------------------------------------------------------------------
    # Baseline models (GigaPath & CpGPT & TRIDENT)
    # ------------------------------------------------------------------
    baselines_cfg: Mapping[str, Any] = cfg.get("baselines", {}) or {}

    giga_cfg: Mapping[str, Any] = baselines_cfg.get("gigapath_base", {}) or {}
    if giga_cfg.get("enabled", False):
        jobs.append(
            ModelJob(
                model_name="gigapath_base",
                kind="image_base",
                embedders={"base"},
                image_model_name="gigapath",
            )
        )
        logger.info("Scheduled baseline model 'gigapath_base' (embedder='base').")

    trident_cfg: Mapping[str, Any] = baselines_cfg.get("trident", {}) or {}
    if trident_cfg.get("enabled", False):
        models = trident_cfg.get("models") or []
        for m in models:
            patch_encoder = str(m["patch_encoder"])
            slide_encoder_raw = m.get("slide_encoder", None)
            slide_encoder = None if slide_encoder_raw is None else str(slide_encoder_raw)
            name = str(
                m.get("name")
                or (patch_encoder if slide_encoder in {None, "none", "null"} else f"{patch_encoder}_{slide_encoder}")
            )
            image_model_name = _trident_combo_to_image_model_name(patch_encoder, slide_encoder)
            jobs.append(
                ModelJob(
                    model_name=name,
                    kind="image_base",
                    embedders={"base"},
                    image_model_name=image_model_name,
                )
            )
            logger.info(
                "Scheduled image baseline '%s' via shared ImageEncoder (patch_encoder=%s, slide_encoder=%s -> model_name=%s).",
                name,
                patch_encoder,
                slide_encoder,
                image_model_name,
            )

    cpgpt_cfg: Mapping[str, Any] = baselines_cfg.get("cpgpt_base", {}) or {}
    if cpgpt_cfg.get("enabled", False):
        cpgpt_root = cpgpt_cfg.get("cpgpt_root")
        cpgpt_model_name = cpgpt_cfg.get("model_name")

        clip_cfg_for_cpgpt = ClipModelConfig(
            checkpoint_path=Path("."),  # not used when cpgpt_root is set
            hparams_path=Path("."),
            device=device,
            batch_size=batch_size,
            normalize_output=normalize_output,
            cpgpt_root=Path(cpgpt_root) if cpgpt_root is not None else None,
            cpgpt_model_name=str(cpgpt_model_name) if cpgpt_model_name is not None else None,
        )
        jobs.append(
            ModelJob(
                model_name="cpgpt_base",
                kind="cpgpt_base",
                embedders={"base"},
                clip_config=clip_cfg_for_cpgpt,
            )
        )
        require_dnameth = True
        logger.info("Scheduled baseline model 'cpgpt_base' (embedder='base').")

    # ------------------------------------------------------------------
    # CLIP models (explicit list; no auto-discovery)
    # ------------------------------------------------------------------
    clip_section: Mapping[str, Any] = cfg.get("clip", {}) or {}
    clip_enabled: bool = bool(clip_section.get("enabled", True)) if clip_section else False
    clip_embedders: Set[str] = {str(e) for e in (clip_section.get("embedders") or [])}
    clip_models_cfg = clip_section.get("models") or []

    if clip_enabled and clip_embedders and clip_models_cfg:
        if "clip_cpgpt" in clip_embedders:
            require_dnameth = True

        for m in clip_models_cfg:
            ckpt_path = Path(m["checkpoint_path"]).resolve()
            configured_hparams = m.get("hparams_path")
            hparams_path = Path(configured_hparams).resolve() if configured_hparams else None

            if ckpt_path.is_file():
                ckpt_files = [ckpt_path]
                base_name = str(m.get("name") or ckpt_path.stem)
                if hparams_path is None:
                    hparams_path = ckpt_path.with_name("hparams.yaml")
            else:
                ckpt_dir = ckpt_path
                if not ckpt_dir.is_dir():
                    raise FileNotFoundError(f"Checkpoint path not found: {ckpt_dir}")
                run_dir = ckpt_dir.parent
                if hparams_path is None:
                    hparams_path = _infer_hparams_path(run_dir).resolve()

                selected_ckpt_names = m.get("checkpoint_files")
                if selected_ckpt_names:
                    ckpt_files = [ckpt_dir / str(name) for name in selected_ckpt_names]
                    missing_ckpts = [p for p in ckpt_files if not p.is_file()]
                    if missing_ckpts:
                        raise FileNotFoundError(
                            "Configured checkpoint file(s) not found: "
                            + ", ".join(str(p) for p in missing_ckpts)
                        )
                else:
                    ckpt_files = sorted([p for p in ckpt_dir.glob("*.ckpt") if p.is_file()])
                if not ckpt_files:
                    raise FileNotFoundError(f"No .ckpt files found under {ckpt_dir}")
                base_name = str(m.get("name") or run_dir.name)

            if hparams_path is None or not hparams_path.is_file():
                raise FileNotFoundError(f"hparams.yaml not found: {hparams_path}")

            for ckpt_file in ckpt_files:
                epoch_name = ckpt_file.stem  # filename before ".ckpt"
                model_name = f"{base_name}_epoch_{epoch_name}"

                clip_cfg = ClipModelConfig(
                    checkpoint_path=ckpt_file,
                    hparams_path=hparams_path,
                    device=device,
                    batch_size=batch_size,
                    normalize_output=normalize_output,
                )
                jobs.append(
                    ModelJob(
                        model_name=model_name,
                        kind="clip",
                        embedders=set(clip_embedders),
                        clip_config=clip_cfg,
                    )
                )
                logger.info(
                    "Scheduled CLIP checkpoint '%s' (checkpoint=%s) with embedders=%s",
                    model_name,
                    ckpt_file,
                    sorted(clip_embedders),
                )

    elif clip_enabled and not clip_models_cfg:
        logger.info("CLIP embedding enabled, but clip.models is empty; no CLIP jobs scheduled.")

    if not jobs:
        logger.warning("No embedding jobs were scheduled. Check 'baselines' and 'clip' sections in embed.yaml.")
        return

    # ------------------------------------------------------------------
    # Load unified dataset ONCE (no train/test split at embed time)
    # ------------------------------------------------------------------
    ds_cfg: Mapping[str, Any] = cfg["dataset"]
    dataset = _load_dataset(ds_cfg, require_dnameth=require_dnameth)
    if args.limit > 0:
        dataset = SampleIndex(list(dataset)[: args.limit])
        logger.info("Dataset: limited to first %d sample(s) for this run", len(dataset))

    if len(dataset) == 0:
        logger.warning("No samples to embed after filtering. Exiting.")
        return
    save_chunk_size_cfg = runtime.get("save_chunk_size")
    save_chunk_size = (
        max(1, int(save_chunk_size_cfg))
        if save_chunk_size_cfg is not None
        else len(dataset)
    )

    # ------------------------------------------------------------------
    # Run all jobs over the unified dataset
    # New output structure:
    #   <cache.dir>/<model_name>/<embedder_name>/
    # ------------------------------------------------------------------
    logger.info("Starting embedding for %d job(s) over %d sample(s)", len(jobs), len(dataset))

    for job in jobs:
        logger.info("Embedding job: model_name=%s kind=%s", job.model_name, job.kind)

        if job.kind == "image_base":
            if job.image_model_name is None:
                raise RuntimeError("Internal error: image_base job missing image_model_name.")
            image_config = ClipModelConfig(
                checkpoint_path=Path("."),
                hparams_path=Path("."),
                device=device,
                batch_size=batch_size,
                normalize_output=normalize_output,
            )
            target_root = cache_dir / job.model_name / "base"
            samples_to_embed = _missing_samples(target_root, dataset)
            if not samples_to_embed:
                logger.info("Skipping %s/base; all %d samples are already cached.", job.model_name, len(dataset))
                _write_manifest(target_root)
                continue

            extractor = ImageEncoderBaseEmbeddingExtractor(model_name=job.image_model_name, config=image_config)
            logger.info(
                "Embedding %d missing sample(s) into %s (%d/%d already cached for this dataset)",
                len(samples_to_embed),
                target_root,
                len(dataset) - len(samples_to_embed),
                len(dataset),
            )
            _embed_and_save_chunks(
                extractor,
                samples_to_embed,
                target_root,
                chunk_size=save_chunk_size,
                label=f"{job.model_name}/base",
            )
            del extractor
            _clear_cuda()

        elif job.kind == "cpgpt_base":
            if job.clip_config is None:
                raise RuntimeError("Internal error: cpgpt_base job missing clip_config.")
            target_root = cache_dir / job.model_name / "base"
            samples_to_embed = _missing_samples(target_root, dataset)
            if not samples_to_embed:
                logger.info("Skipping %s/base; all %d samples are already cached.", job.model_name, len(dataset))
                _write_manifest(target_root)
                continue

            extractor = CpGPTBaseEmbeddingExtractor(job.clip_config)
            logger.info(
                "Embedding %d missing sample(s) into %s (%d/%d already cached for this dataset)",
                len(samples_to_embed),
                target_root,
                len(dataset) - len(samples_to_embed),
                len(dataset),
            )
            _embed_and_save_chunks(
                extractor,
                samples_to_embed,
                target_root,
                chunk_size=save_chunk_size,
                label=f"{job.model_name}/base",
            )
            del extractor
            _clear_cuda()

        elif job.kind == "clip":
            if job.clip_config is None:
                raise RuntimeError("Internal error: CLIP job missing clip_config.")

            clip_embedder_names: List[str] = []
            if _wants_clip_image_embedder(job.embedders):
                image_embedder_name = _infer_clip_image_embedder_name(job.clip_config.hparams_path)
                clip_embedder_names.append(image_embedder_name)
            if "clip_cpgpt" in job.embedders:
                clip_embedder_names.append("clip_cpgpt")

            if not clip_embedder_names:
                logger.warning("No CLIP embedders requested for model '%s'; skipping.", job.model_name)
                continue

            for embedder_name in clip_embedder_names:
                target_root = cache_dir / job.model_name / embedder_name
                samples_to_embed = _missing_samples(target_root, dataset)
                if not samples_to_embed:
                    logger.info(
                        "Skipping %s/%s; all %d samples are already cached.",
                        job.model_name,
                        embedder_name,
                        len(dataset),
                    )
                    _write_manifest(target_root)
                    continue

                if embedder_name == "clip_cpgpt":
                    extractor = ClipDnaEmbeddingExtractor(job.clip_config)
                else:
                    extractor = ClipImageEmbeddingExtractor(job.clip_config)

                logger.info(
                    "Embedding %d missing sample(s) for model '%s' embedder='%s' into %s (%d/%d already cached for this dataset)",
                    len(samples_to_embed),
                    job.model_name,
                    embedder_name,
                    target_root,
                    len(dataset) - len(samples_to_embed),
                    len(dataset),
                )
                _embed_and_save_chunks(
                    extractor,
                    samples_to_embed,
                    target_root,
                    chunk_size=save_chunk_size,
                    label=f"{job.model_name}/{embedder_name}",
                )
                del extractor
                _clear_cuda()

        else:
            raise ValueError(f"Unknown job.kind={job.kind!r}")

    logger.info("Embedding cache written under: %s", cache_dir)


if __name__ == "__main__":
    main()
