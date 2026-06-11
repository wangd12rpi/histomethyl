# takes all different image encoders in a single class function
from __future__ import annotations

from collections import OrderedDict
from typing import Any, List, Literal, Set, Tuple

import os

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from timm.layers import Mlp

from hescape.models._cache import EmbeddingCache
from hescape.models._utils import print_trainable_parameters
from hescape.models.image_models._feather import (
    FEATHER_EMBED_DIM,
    _build_feather_model,
    _load_feather_patch_outputs,
    encode_feather_slide,
)
from hescape.models.image_models._gigapath import _build_gigapath_model, _load_gigapath_patch_outputs, encode_slide
from hescape.models.image_models._prism import (
    PRISM_EMBED_DIM,
    VIRCHOW_MODEL_NAME,
    _build_prism_model,
    _load_prism_patch_outputs,
    encode_prism_slide,
)
from hescape.models.image_models._titan import (
    CONCH_MODEL_NAME,
    _build_titan_model,
    _load_titan_patch_outputs,
    encode_titan_slide,
)
from hescape.models.image_models._utils import freeze_batch_norm_2d

FINETUNE_MODES = ("frozen", "full", "lora")


def _env_rank() -> int:
    for k in ("RANK", "SLURM_PROCID", "LOCAL_RANK"):
        if k in os.environ:
            try:
                return int(os.environ[k])
            except Exception:
                return 0
    return 0


def _rank_zero() -> bool:
    return _env_rank() == 0


class _JointBackbone(nn.Module):
    """Wrapper to expose tile and slide encoders under the historic attribute names."""

    def __init__(self, tile_encoder: nn.Module, slide_encoder: nn.Module):
        super().__init__()
        self.tile_encoder = tile_encoder
        self.slide_encoder = slide_encoder


class _TrunkWrapper(nn.Module):
    """Compatibility wrapper to preserve checkpoint key structure."""

    def __init__(self, tile_encoder: nn.Module, slide_encoder: nn.Module):
        super().__init__()
        self.base_model = nn.Module()
        self.base_model.model = _JointBackbone(tile_encoder, slide_encoder)


class TransformerHead(nn.Module):
    def __init__(self, in_features: int, embed_dim: int, *, nhead: int = 8, num_layers: int = 4):
        super().__init__()
        enc_layer = nn.TransformerEncoderLayer(
            d_model=in_features, nhead=nhead, dim_feedforward=max(embed_dim, in_features)
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.proj = nn.Linear(in_features, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, D] -> treat as sequence length 1
        if x.dim() != 2:
            raise ValueError(f"TransformerHead expects [B, D], got {tuple(x.shape)}")
        seq = x.unsqueeze(0)  # [1, B, D]
        out = self.encoder(seq).squeeze(0)  # [B, D]
        return self.proj(out)


def _linear_lora_candidates(module: nn.Module) -> Tuple[List[str], List[str]]:
    """
    Return:
      - full_names: full module names of nn.Linear layers
      - leaf_names: unique leaf names (last token) of nn.Linear layers
    """
    full_names: List[str] = []
    leaf_names: Set[str] = set()
    for name, m in module.named_modules():
        if isinstance(m, nn.Linear):
            full_names.append(name)
            leaf_names.add(name.split(".")[-1])
    return full_names, sorted(leaf_names)


def _print_lora_candidates(tag: str, module: nn.Module) -> List[str]:
    full_names, leaf_names = _linear_lora_candidates(module)
    if _rank_zero():
        print(f"[LoRA candidates] {tag}: {len(full_names)} Linear modules")
        print(f"[LoRA candidates] {tag}: unique leaf names ({len(leaf_names)}): {leaf_names}")
        if full_names:
            print(f"[LoRA candidates] {tag}: full module names:")
            for n in full_names:
                print(f"  - {n}")
    return leaf_names


def _apply_lora(module: nn.Module, *, tag: str, r: int = 8) -> nn.Module:
    """
    Apply LoRA (PEFT) to the given module.

    - r is hardcoded to 8 (as requested).
    - target_modules defaults to the discovered leaf names of all nn.Linear layers.
    """
    targets = _print_lora_candidates(tag, module)
    if not targets:
        raise RuntimeError(f"No nn.Linear modules found for LoRA in {tag}; cannot apply LoRA.")

    lora_cfg = LoraConfig(
        r=int(r),
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=targets,
        bias="none",
    )
    return get_peft_model(module, lora_cfg)


class ImageEncoder(nn.Module):
    """ImageEncoder that wraps slide encoders and adds a projection head."""

    def __init__(
        self,
        model_name: Literal["gigapath", "titan", "prism", "feather"] | str,
        *,
        tile_finetune: str,
        slide_finetune: str,
        embed_dim: int,
        proj: str,
        **kwargs: Any,
    ):
        super().__init__()
        _ = kwargs

        self.model_name = str(model_name)
        self.embed_dim = int(embed_dim)
        self.proj = str(proj)

        if tile_finetune not in FINETUNE_MODES:
            raise ValueError(f"tile_finetune must be one of {FINETUNE_MODES}, got {tile_finetune!r}")
        if slide_finetune not in FINETUNE_MODES:
            raise ValueError(f"slide_finetune must be one of {FINETUNE_MODES}, got {slide_finetune!r}")

        self.tile_finetune = tile_finetune
        self.slide_finetune = slide_finetune

        self._validate_finetune_policy()

        # Build pretrained trunks
        tile_encoder, slide_encoder, self.total_blocks = self._build_trunks(self.model_name)

        self._freeze_module(tile_encoder, freeze_bn_stats=True)
        self.use_tile_cache = True
        self.tile_cache = EmbeddingCache("tile_embeddings")

        # ------------------------------------------------------------------
        # Slide encoder finetuning
        # ------------------------------------------------------------------
        if self.slide_finetune == "frozen":
            self._freeze_module(slide_encoder, freeze_bn_stats=True)
        elif self.slide_finetune == "full":
            for p in slide_encoder.parameters():
                p.requires_grad = True
        elif self.slide_finetune == "lora":
            self._freeze_module(slide_encoder, freeze_bn_stats=False)
            slide_encoder = _apply_lora(slide_encoder, tag=f"{self.model_name}.slide_encoder", r=8)
        else:
            raise ValueError(f"Unexpected slide_finetune mode: {self.slide_finetune!r}")

        self.tile_encoder = tile_encoder
        self.slide_encoder = slide_encoder

        # Keep wrapper to preserve historical checkpoint structure
        self.trunk = _TrunkWrapper(self.tile_encoder, self.slide_encoder)
        self.trunks = (self.tile_encoder, self.slide_encoder)

        # Projection head for slide features
        self.head = self._build_head(
            self.proj,
            in_features=self._slide_embed_dim(self.model_name),
            embed_dim=self.embed_dim,
        )

        print_trainable_parameters(f"{self.model_name}_image_encoder", self)

    def _validate_finetune_policy(self) -> None:
        if self.model_name == "gigapath":
            if self.tile_finetune != "frozen":
                raise ValueError(
                    f"Unsupported tile_finetune={self.tile_finetune!r}. "
                    "GigaPath tile encoder finetuning is not supported in this repo path. "
                    "Set tile_finetune: frozen."
                )
            return

        if self.model_name == "titan":
            if self.tile_finetune != "frozen":
                raise ValueError("Titan requires tile_finetune='frozen' because CONCH features are cached.")
            if self.slide_finetune == "lora":
                raise ValueError(
                    "Titan does not support slide_finetune='lora'. "
                    "Use slide_finetune='frozen' or slide_finetune='full'."
                )
            return

        if self.model_name == "prism":
            if self.tile_finetune != "frozen":
                raise ValueError("Prism requires tile_finetune='frozen' because Virchow features are cached.")
            if self.slide_finetune == "lora":
                raise ValueError(
                    "Prism does not support slide_finetune='lora'. "
                    "Use slide_finetune='frozen' or slide_finetune='full'."
                )
            return

        if self.model_name == "feather":
            if self.tile_finetune != "frozen":
                raise ValueError("Feather requires tile_finetune='frozen' because CONCH features are cached.")
            if self.slide_finetune == "lora":
                raise ValueError(
                    "Feather does not support slide_finetune='lora'. "
                    "Use slide_finetune='frozen' or slide_finetune='full'."
                )
            return

        raise ValueError(f"Unknown model name: {self.model_name}")

    def _build_trunks(self, model_name: str, **_: Any) -> tuple[nn.Module, nn.Module, int]:
        if model_name == "gigapath":
            tile_encoder, slide_encoder = _build_gigapath_model()
            if _rank_zero():
                print(f"Successfully loaded GigaPath tile and slide encoders for {model_name}")
            total_blocks = 12
        elif model_name == "titan":
            tile_encoder, slide_encoder = _build_titan_model()
            if _rank_zero():
                print(f"Successfully loaded TITAN slide encoder with {CONCH_MODEL_NAME} patch encoder")
            total_blocks = 0
        elif model_name == "prism":
            tile_encoder, slide_encoder = _build_prism_model()
            if _rank_zero():
                print(f"Successfully loaded Prism slide encoder with {VIRCHOW_MODEL_NAME} patch encoder")
            total_blocks = 0
        elif model_name == "feather":
            tile_encoder, slide_encoder = _build_feather_model()
            if _rank_zero():
                print(f"Successfully loaded Feather slide encoder with {CONCH_MODEL_NAME} patch encoder")
            total_blocks = 0
        else:
            raise ValueError(f"Unknown model name: {model_name}")
        return tile_encoder, slide_encoder, total_blocks

    def _slide_embed_dim(self, model_name: str) -> int:
        if model_name in {"gigapath", "titan"}:
            return 768
        if model_name == "prism":
            return PRISM_EMBED_DIM
        if model_name == "feather":
            return FEATHER_EMBED_DIM
        raise ValueError(f"Unknown model name: {model_name}")

    def _build_head(self, proj: str, *, in_features: int, embed_dim: int) -> nn.Module:
        head_layers = OrderedDict()
        if proj == "linear":
            head_layers["linear"] = nn.Linear(in_features, embed_dim)
            return nn.Sequential(head_layers)
        if proj == "mlp":
            head_layers["mlp"] = Mlp(in_features, 2 * embed_dim, embed_dim, drop=0.2, norm_layer=nn.LayerNorm)
            return nn.Sequential(head_layers)
        if proj == "transformer":
            return TransformerHead(in_features=in_features, embed_dim=embed_dim, nhead=8, num_layers=4)
        raise ValueError(f"Unknown projection type: {proj!r} (expected linear|mlp|transformer)")

    def _freeze_module(self, module: nn.Module, *, freeze_bn_stats: bool = True) -> None:
        for param in module.parameters():
            param.requires_grad = False
        if freeze_bn_stats:
            freeze_batch_norm_2d(module)

    def _patch_cache_key(self, slide_dir: str) -> str:
        if self.model_name in {"titan", "feather"}:
            # Historical key kept for backward-compatible cache reuse across
            # all CONCH v1.5 slide encoders.
            return f"titan::{CONCH_MODEL_NAME}::{slide_dir}"
        if self.model_name == "prism":
            return f"prism::{VIRCHOW_MODEL_NAME}::{slide_dir}"
        return slide_dir

    def _load_patch_outputs(self, slide_dir: str) -> dict[str, torch.Tensor]:
        if self.model_name == "gigapath":
            return _load_gigapath_patch_outputs(slide_dir, self.tile_encoder)
        if self.model_name == "titan":
            return _load_titan_patch_outputs(slide_dir, self.tile_encoder)
        if self.model_name == "prism":
            return _load_prism_patch_outputs(slide_dir, self.tile_encoder)
        if self.model_name == "feather":
            return _load_feather_patch_outputs(slide_dir, self.tile_encoder)
        raise ValueError(f"Unknown model name: {self.model_name}")

    def _load_patch_outputs_cached(self, slide_dir: str) -> dict[str, torch.Tensor]:
        if self.tile_cache is None:
            return self._normalize_patch_outputs(self._load_patch_outputs(slide_dir))
        patch_out = self.tile_cache.get_or_compute(self._patch_cache_key(slide_dir), lambda: self._load_patch_outputs(slide_dir))
        return self._normalize_patch_outputs(patch_out)

    @staticmethod
    def _normalize_patch_outputs(patch_out: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        normalized = dict(patch_out)
        if "features" not in normalized and "tile_embeds" in normalized:
            normalized["features"] = normalized["tile_embeds"]
        if "features" not in normalized:
            raise KeyError("Patch outputs must include 'features' or legacy 'tile_embeds'.")
        if "coords" not in normalized:
            raise KeyError("Patch outputs must include 'coords'.")
        return normalized

    def _encode_slide(self, features: torch.Tensor, coords: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.model_name == "gigapath":
            return encode_slide(features, coords, self.slide_encoder)
        if self.model_name == "titan":
            return encode_titan_slide(features, coords, self.slide_encoder)
        if self.model_name == "prism":
            return encode_prism_slide(features, coords, self.slide_encoder)
        if self.model_name == "feather":
            return encode_feather_slide(features, coords, self.slide_encoder)
        raise ValueError(f"Unknown model name: {self.model_name}")

    def forward(self, x, skip_head=False):
        if not isinstance(x, (list, tuple)):
            raise TypeError(f"ImageEncoder expects a list/tuple of slide directories, got {type(x)!r}")

        feats: List[torch.Tensor] = []

        for slide_dir in x:
            patch_out = self._load_patch_outputs_cached(str(slide_dir))
            features = patch_out["features"]
            coords = patch_out["coords"]

            if self.slide_finetune == "frozen":
                prev_training = self.slide_encoder.training
                try:
                    self.slide_encoder.eval()
                    with torch.no_grad():
                        slide_out = self._encode_slide(features, coords)
                finally:
                    self.slide_encoder.train(prev_training)
            else:
                slide_out = self._encode_slide(features, coords)

            slide_embed = slide_out["last_layer_embed"]

            # Normalize shape to [1, D]
            if slide_embed.dim() == 3:
                slide_embed = slide_embed.mean(dim=1)
            if slide_embed.dim() == 2 and slide_embed.shape[0] == 1:
                slide_embed = slide_embed
            elif slide_embed.dim() == 1:
                slide_embed = slide_embed.unsqueeze(0)
            elif slide_embed.dim() == 2:
                pass
            else:
                raise ValueError(f"Unexpected slide embedding shape: {tuple(slide_embed.shape)}")

            feats.append(slide_embed.to(dtype=torch.float32))

        x_feats = torch.cat(feats, dim=0)  # [B, D]

        if skip_head:
            return x_feats

        return self.head(x_feats)


if __name__ == "__main__":
    encoder = ImageEncoder(
        model_name="gigapath",
        embed_dim=128,
        proj="mlp",
        tile_finetune="frozen",
        slide_finetune="lora",
    )
    print_trainable_parameters("gigapath", encoder)
