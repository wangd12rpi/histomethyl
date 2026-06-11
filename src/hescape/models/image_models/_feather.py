from __future__ import annotations

from typing import Dict, Tuple

import torch

from hescape.models.image_models._titan import CONCH_MODEL_NAME, _load_titan_patch_outputs

FEATHER_MODEL_NAME = "MahmoodLab/abmil.base.conch_v15.pc108-24k"
FEATHER_EMBED_DIM = 512


def _build_feather_model() -> Tuple[torch.nn.Module, torch.nn.Module]:
    from trident.patch_encoder_models import encoder_factory as patch_encoder_factory
    from trident.slide_encoder_models import encoder_factory as slide_encoder_factory

    patch_encoder = patch_encoder_factory(CONCH_MODEL_NAME)
    # Reuse Trident's official Feather integration so we inherit the expected
    # gated-model loading path and forward_features(...) contract.
    slide_encoder = slide_encoder_factory("feather", pretrained=True, freeze=False)
    return patch_encoder, slide_encoder


def _load_feather_patch_outputs(slide_dir: str, patch_encoder: torch.nn.Module) -> Dict[str, torch.Tensor]:
    # Feather consumes the same cached CONCH v1.5 patch embeddings as TITAN.
    return _load_titan_patch_outputs(slide_dir, patch_encoder)


def encode_feather_slide(
    features: torch.Tensor,
    coords: torch.Tensor,
    slide_encoder_model: torch.nn.Module,
) -> Dict[str, torch.Tensor]:
    del coords

    device = next(slide_encoder_model.parameters()).device
    if features.dim() == 2:
        features = features.unsqueeze(0)
    slide_feat = slide_encoder_model({"features": features.to(device, non_blocking=True)}, device=device)
    return {"last_layer_embed": slide_feat}


__all__ = [
    "FEATHER_EMBED_DIM",
    "FEATHER_MODEL_NAME",
    "_build_feather_model",
    "_load_feather_patch_outputs",
    "encode_feather_slide",
]
