from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from tqdm import tqdm

from hescape.constants import DatasetEnum
from hescape.evaluation.data import EvaluationSample
from hescape.models import CLIPModel
from hescape.models.image_models import ImageEncoder
from hescape._utils import find_root
from hescape.models.dnameth_models._cpgpt import CpGPTRunner

logger = logging.getLogger(__name__)


def _default_device(explicit: str | None = None) -> torch.device:
    if explicit is not None:
        return torch.device(explicit)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _extract_model_state(ckpt: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
    """Collect the actual model weights from a Lightning checkpoint."""
    if "state_dict" not in ckpt:
        return ckpt  # raw state_dict
    state_dict: Mapping[str, torch.Tensor] = ckpt["state_dict"]
    filtered: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if key.startswith("model."):
            filtered[key[len("model."):]] = value
        else:
            filtered[key] = value
    return filtered


def _load_arch_from_hparams(path: Path):
    """
    Load all model hyperparameters from a Lightning CSVLogger hparams.yaml.

    This is strict: we index mandatory keys directly so a KeyError is raised if anything is missing.
    """
    if not path.exists():
        raise FileNotFoundError(f"hparams.yaml not found: {path}")

    hp = OmegaConf.load(str(path))
    hp = OmegaConf.to_container(hp, resolve=True)  # -> plain dict

    # Required sections
    lit = hp["model"]["litmodule"]  # raises KeyError if missing
    pretrain = hp["paths"]["pretrain_weights"]  # raises KeyError if missing

    # Map training-time names -> CLIPModel constructor kwargs
    arch = {
        # encoder names and dims
        "input_sites": int(lit["input_genes"]),
        "embed_dim": int(lit["embed_dim"]),
        "img_enc_name": str(lit["img_enc_name"]),
        "dnameth_enc_name": str(lit["gene_enc_name"]),
        "loss": str(lit["loss"]),
        # projections
        "img_proj": str(lit["img_proj"]),
        "dnameth_proj": str(lit["gene_proj"]),
        # finetuning switches
        "tile_finetune": str(lit["tile_finetune"]),
        "slide_finetune": str(lit["slide_finetune"]),
        "dnameth_finetune": str(lit["gene_finetune"]),
        # optional-but-present in your YAML (allowed to be None)
        "n_tissue": lit.get("n_tissue", None),
        "n_region": lit.get("n_region", None),
        "image_size": int(lit["image_size"]),
        "temperature": float(lit["temperature"]),
        # encoder resource roots used at train time
        "img_enc_path": str(pretrain["img_enc_path"]),
        # This path can be overridden when constructing CpGPT baselines
        "dnameth_enc_path": os.environ.get(
            "HISTOMETHYL_CPGPT_ROOT",
            str(_project_root() / "data" / "cpgpt_files"),
        ),
    }
    return arch, hp


@dataclass(slots=True)
class ClipModelConfig:
    """
    Minimal config to materialise a CLIPModel strictly from YAML + weights.

    It is also reused by some evaluation helpers (e.g. baseline embedders) that
    only need generic settings such as device / batch size.
    """

    checkpoint_path: Path
    hparams_path: Path
    device: str | None = None
    batch_size: int = 4
    normalize_output: bool = True
    # Optional fusion controls for ClipFusionEmbeddingExtractor
    fusion: Mapping[str, Any] | None = None
    # Optional CpGPT configuration for CpGPTBaseEmbeddingExtractor; if provided,
    # the arch information in hparams_path is not consulted.
    cpgpt_root: Path | None = None
    cpgpt_model_name: str | None = None


class _ClipModelBundle:
    """Lazy loader wrapping the CLIP model instantiation and checkpoint restore."""

    def __init__(self, config: ClipModelConfig):
        self.cfg = config
        self.device = _default_device(config.device)
        self._model: CLIPModel | None = None

    def model(self) -> CLIPModel:
        if self._model is None:
            self._build_and_cache()
        return self._model  # type: ignore[return-value]

    def _build_and_cache(self) -> None:
        ckpt_path = self.cfg.checkpoint_path
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        # 1) Strictly parse architecture from user-specified hparams.yaml
        arch, hp = _load_arch_from_hparams(self.cfg.hparams_path)

        # 2) Instantiate model with exactly those parameters (no assumptions)
        clip_model = CLIPModel(
            input_sites=arch["input_sites"],
            embed_dim=arch["embed_dim"],
            img_enc_name=arch["img_enc_name"],
            dnameth_enc_name=arch["dnameth_enc_name"],
            loss=arch["loss"],
            tile_finetune=arch["tile_finetune"],
            slide_finetune=arch["slide_finetune"],
            dnameth_finetune=arch["dnameth_finetune"],
            n_tissue=arch["n_tissue"],
            n_region=arch["n_region"],
            image_size=arch["image_size"],
            temperature=arch["temperature"],
            img_proj=arch["img_proj"],
            dnameth_proj=arch["dnameth_proj"],
            img_enc_path=arch["img_enc_path"],
            dnameth_enc_path=arch["dnameth_enc_path"],
            cpgpt_model_name=hp["model"]["litmodule"]["cpgpt_model_name"],
            cpgpt_root_dir=arch["dnameth_enc_path"],
        )

        # 3) Load weights
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = _extract_model_state(state)
        incompatible = clip_model.load_state_dict(state_dict, strict=False)
        if incompatible.missing_keys:
            logger.warning("Missing keys when loading %s: %s", ckpt_path, sorted(incompatible.missing_keys))
        if incompatible.unexpected_keys:
            logger.warning(
                "Unexpected keys when loading %s: %s",
                ckpt_path,
                sorted(incompatible.unexpected_keys),
            )

        clip_model.eval()
        clip_model.to(self.device)
        self._model = clip_model


class ClipFusionEmbeddingExtractor:
    """Produces fused embeddings from both image and DNA methylation modalities."""

    def __init__(self, config: ClipModelConfig):
        self.bundle = _ClipModelBundle(config)
        fusion_cfg = config.fusion or {}
        self.modalities: Sequence[str] = fusion_cfg.get("modalities", ("image", "dnameth"))
        self.strategy: str = fusion_cfg.get("strategy", "mean")
        self.normalize_output: bool = config.normalize_output
        self.batch_size: int = max(1, config.batch_size)

    def embed(self, samples: Sequence[EvaluationSample]) -> Dict[str, np.ndarray]:
        model = self.bundle.model()
        device = self.bundle.device
        results: Dict[str, np.ndarray] = {}

        with torch.no_grad():
            for start in range(0, len(samples), self.batch_size):
                batch_samples = samples[start: start + self.batch_size]
                batch = {
                    DatasetEnum.IMG: [sample.image_path for sample in batch_samples],
                    DatasetEnum.DNAMETH: [sample.dnameth_path for sample in batch_samples],
                }
                image_embed, dnameth_embed, _ = model(batch, norm=True)
                fused = self._fuse(image_embed.to(device), dnameth_embed.to(device))
                if self.normalize_output:
                    fused = F.normalize(fused, p=2, dim=-1)
                for sample, vector in zip(batch_samples, fused, strict=True):
                    results[sample.sample_id] = vector.detach().cpu().numpy()

        return results

    def _fuse(self, image: torch.Tensor, dnameth: torch.Tensor) -> torch.Tensor:
        components: List[torch.Tensor] = []
        for modality in self.modalities:
            if modality == "image":
                components.append(image)
            elif modality in {"dnameth", "dna", "methylation"}:
                components.append(dnameth)
            else:
                raise ValueError(f"Unsupported modality {modality!r}")

        if not components:
            raise ValueError("No modalities selected for fusion.")

        if len(components) == 1:
            return components[0]

        if self.strategy == "mean":
            stacked = torch.stack(components, dim=0)
            return stacked.mean(dim=0)
        if self.strategy == "sum":
            stacked = torch.stack(components, dim=0)
            return stacked.sum(dim=0)

        raise ValueError(f"Unknown fusion strategy: {self.strategy!r} (supported: 'mean', 'sum')")


class ClipImageEmbeddingExtractor:
    """Extract only the image branch embeddings (e.g., baseline GigaPath features with CLIP head)."""

    def __init__(self, config: ClipModelConfig):
        self.bundle = _ClipModelBundle(config)
        self.normalize_output: bool = config.normalize_output
        self.batch_size: int = config.batch_size

    def embed(self, samples: Sequence[EvaluationSample]) -> Dict[str, np.ndarray]:
        model = self.bundle.model()
        results: Dict[str, np.ndarray] = {}

        with torch.no_grad():
            for start in tqdm(range(0, len(samples), self.batch_size)):
                batch_samples = samples[start: start + self.batch_size]
                batch_images = [sample.image_path for sample in batch_samples]
                image_embed = model.image_encoder(batch_images)
                if self.normalize_output:
                    image_embed = F.normalize(image_embed, p=2, dim=-1)
                for sample, vector in zip(batch_samples, image_embed, strict=True):
                    results[sample.sample_id] = vector.detach().cpu().numpy()

        return results


class ClipDnaEmbeddingExtractor:
    """Extract only the DNA-methylation branch embeddings (CpGPT baseline through CLIP head)."""

    def __init__(self, config: ClipModelConfig):
        self.bundle = _ClipModelBundle(config)
        self.normalize_output: bool = config.normalize_output
        self.batch_size: int = max(1, config.batch_size)

    def embed(self, samples: Sequence[EvaluationSample]) -> Dict[str, np.ndarray]:
        model = self.bundle.model()
        results: Dict[str, np.ndarray] = {}

        with torch.no_grad():
            for start in range(0, len(samples), self.batch_size):
                batch_samples = samples[start: start + self.batch_size]
                batch_dna = [sample.dnameth_path for sample in batch_samples]
                dna_embed = model.dnameth_encoder(batch_dna)
                if self.normalize_output:
                    dna_embed = F.normalize(dna_embed, p=2, dim=-1)
                for sample, vector in zip(batch_samples, dna_embed, strict=True):
                    results[sample.sample_id] = vector.detach().cpu().numpy()

        return results


class ImageEncoderBaseEmbeddingExtractor:
    """Extract raw slide embeddings through the shared ImageEncoder path."""

    def __init__(self, model_name: str, config: ClipModelConfig):
        self.device = _default_device(config.device)
        self.normalize_output: bool = config.normalize_output
        self.batch_size: int = max(1, config.batch_size)
        self.encoder = ImageEncoder(
            model_name=model_name,
            tile_finetune="frozen",
            slide_finetune="frozen",
            embed_dim=1,
            proj="linear",
        )
        self.encoder.eval()
        self.encoder.to(self.device)

    def embed(self, samples: Sequence[EvaluationSample]) -> Dict[str, np.ndarray]:
        results: Dict[str, np.ndarray] = {}
        with torch.no_grad():
            for start in tqdm(range(0, len(samples), self.batch_size)):
                batch_samples = samples[start: start + self.batch_size]
                batch_images = [sample.image_path for sample in batch_samples]
                image_embed = self.encoder(batch_images, skip_head=True)
                if self.normalize_output:
                    image_embed = F.normalize(image_embed, p=2, dim=-1)
                for sample, vector in zip(batch_samples, image_embed, strict=True):
                    results[sample.sample_id] = vector.detach().cpu().numpy()
        return results


class GigaPathBaseEmbeddingExtractor(ImageEncoderBaseEmbeddingExtractor):
    def __init__(self, config: ClipModelConfig):
        super().__init__("gigapath", config)


class CpGPTBaseEmbeddingExtractor:
    """
    Extract sample embeddings directly from CpGPT (no CLIP projection head).

    By default the CpGPT dependencies root is read from the Lightning hparams.yaml
    used to train CLIP. If ClipModelConfig.cpgpt_root is provided, that explicit
    path and optional model name are used instead.
    """

    def __init__(self, config: ClipModelConfig):
        self.device = _default_device(config.device)
        self.normalize_output: bool = config.normalize_output
        self.batch_size: int = max(1, config.batch_size)

        # Prefer explicit CpGPT configuration when available; otherwise infer
        # from the CLIP hparams file for backwards compatibility.
        if config.cpgpt_root is not None:
            cpgpt_root = Path(config.cpgpt_root)
            model_name = config.cpgpt_model_name or "large"
        else:
            arch, hp = _load_arch_from_hparams(config.hparams_path)
            # path to cpgpt_files root used during training
            cpgpt_root = Path(arch["dnameth_enc_path"])
            model_name = str(hp["model"]["litmodule"].get("cpgpt_model_name", "large"))

        # Runner has its own caching for per-file embeddings
        self.runner = CpGPTRunner(
            root=str(cpgpt_root),
            model_name=str(model_name),
            device=str(self.device),
            precision="16-mixed",
            cache_embeddings=True,
        )

    def embed(self, samples: Sequence[EvaluationSample]) -> Dict[str, np.ndarray]:
        results: Dict[str, np.ndarray] = {}
        with torch.no_grad():
            for start in range(0, len(samples), self.batch_size):
                batch_samples = samples[start: start + self.batch_size]
                paths = [s.dnameth_path for s in batch_samples]
                emb = self.runner.encode_beta_files(paths)  # [B, D]
                if self.normalize_output:
                    emb = F.normalize(emb, p=2, dim=-1)
                for sample, vector in zip(batch_samples, emb, strict=True):
                    results[sample.sample_id] = vector.detach().cpu().numpy()
        return results


def _project_root() -> Path:
    return Path(find_root()).resolve()


def _trident_combo_to_model_name(patch_encoder_name: str, slide_encoder_name: str | None) -> str:
    patch = str(patch_encoder_name)
    slide = None if slide_encoder_name is None else str(slide_encoder_name)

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
        f"(patch_encoder={patch!r}, slide_encoder={slide!r})."
    )


class TridentBaseEmbeddingExtractor:
    """
    Extract slide embeddings from pre-tiled patch folders using TRIDENT.

    This baseline is not aligned/trained with the CLIP models; it produces a
    fixed representation per slide either by:
      - mean pooling patch embeddings ("mean"/null slide encoder), or
      - using a TRIDENT slide encoder (e.g., TITAN) on patch embeddings + coords.
    """

    def __init__(
            self,
            patch_encoder_name: str,
            slide_encoder_name: str | None,
            config: ClipModelConfig,
    ):
        model_name = _trident_combo_to_model_name(
            patch_encoder_name=patch_encoder_name,
            slide_encoder_name=slide_encoder_name,
        )
        self.extractor = ImageEncoderBaseEmbeddingExtractor(model_name=model_name, config=config)

    def embed(self, samples: Sequence[EvaluationSample]) -> Dict[str, np.ndarray]:
        return self.extractor.embed(samples)
