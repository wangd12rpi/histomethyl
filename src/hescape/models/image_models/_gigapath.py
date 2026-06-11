# hescape/models/image_models/_gigapath.py
"""GigaPath tile/slide encoder integration built on the upstream pipeline utilities.

Portions of this implementation draw from
``related_proj/prov-gigapath/gigapath/pipeline.py`` in order to keep the behaviour
aligned with the reference training code while avoiding heavy preprocessing
dependencies inside the training loop.
"""
from __future__ import annotations

import logging
import os
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch.utils.data import DataLoader


GIGAPATH_TILE_BATCH_SIZE = int(os.environ.get("HESCAPE_GIGAPATH_TILE_BATCH_SIZE", "32"))
GIGAPATH_TILE_ENCODER_PATH = Path(
    os.environ.get(
        "HESCAPE_GIGAPATH_TILE_ENCODER_PATH",
        "",
    )
)
GIGAPATH_SLIDE_ENCODER_PATH = Path(
    os.environ.get("HESCAPE_GIGAPATH_SLIDE_ENCODER_PATH", str(Path.home() / ".cache" / "slide_encoder.pth"))
)


def _build_gigapath_model() -> Tuple[object, object]:
    """Construct the pretrained GigaPath tile and slide encoders."""
    from gigapath import pipeline

    tile_path = str(GIGAPATH_TILE_ENCODER_PATH) if GIGAPATH_TILE_ENCODER_PATH.is_file() else ""
    slide_path = str(GIGAPATH_SLIDE_ENCODER_PATH) if GIGAPATH_SLIDE_ENCODER_PATH.is_file() else ""
    if tile_path and slide_path:
        import timm
        from gigapath import slide_encoder

        tile_encoder = timm.create_model(
            "vit_giant_patch14_dinov2",
            pretrained=False,
            checkpoint_path=tile_path,
            img_size=224,
            in_chans=3,
            patch_size=16,
            embed_dim=1536,
            depth=40,
            num_heads=24,
            init_values=1e-5,
            mlp_ratio=5.33334,
            num_classes=0,
        )
        slide_encoder_model = slide_encoder.create_model(
            slide_path,
            "gigapath_slide_enc12l768d",
            1536,
            global_pool=True,
        )
        print("Tile encoder param #", sum(p.numel() for p in tile_encoder.parameters()))
        print("Slide encoder param #", sum(p.numel() for p in slide_encoder_model.parameters()))
        return tile_encoder, slide_encoder_model

    return pipeline.load_tile_slide_encoder(
        local_tile_encoder_path=tile_path,
        local_slide_encoder_path=slide_path,
        global_pool=True,
    )


@contextmanager
def _quiet_encoding():
    old_disable = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    with open(os.devnull, "w") as devnull, redirect_stdout(devnull), redirect_stderr(devnull):
        try:
            yield
        finally:
            logging.disable(old_disable)


@contextmanager
def _autocast_if_cuda(device: torch.device):
    if device.type == "cuda":
        with torch.cuda.amp.autocast(dtype=torch.float16):
            yield
    else:
        yield


def encode_slide(tile_embeds: torch.Tensor, coords: torch.Tensor, slide_encoder_model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """
    Encode a slide embedding from tile embeddings and coordinates.

    - Keeps tensors on the same device as slide_encoder_model.
    - Preserves gradients (no internal no_grad).
    - Uses autocast(fp16) only when on CUDA.

    Returns:
      dict with keys:
        - layer_{i}_embed (if the encoder returns a list/tuple)
        - last_layer_embed
    """
    if tile_embeds.dim() == 2:
        tile_embeds = tile_embeds.unsqueeze(0)
    if coords.dim() == 2:
        coords = coords.unsqueeze(0)

    try:
        dev = next(slide_encoder_model.parameters()).device
    except StopIteration:
        dev = tile_embeds.device

    tile_embeds = tile_embeds.to(dev, non_blocking=True)
    coords = coords.to(dev, non_blocking=True)

    with _autocast_if_cuda(dev):
        slide_embeds = slide_encoder_model(tile_embeds, coords, all_layer_embed=True)

    outputs: Dict[str, torch.Tensor] = {}
    if isinstance(slide_embeds, (list, tuple)):
        for i, emb in enumerate(slide_embeds):
            outputs[f"layer_{i}_embed"] = emb
        outputs["last_layer_embed"] = slide_embeds[-1]
    else:
        outputs["last_layer_embed"] = slide_embeds
    return outputs


def _load_gigapath_patch_outputs(slide_dir: str, tile_encoder: torch.nn.Module) -> Dict[str, torch.Tensor]:
    from gigapath import pipeline

    image_paths = [os.path.join(slide_dir, img) for img in os.listdir(slide_dir) if img.endswith(".png")]
    prev_training = tile_encoder.training
    device = next(tile_encoder.parameters()).device
    dataset = pipeline.TileEncodingDataset(image_paths, transform=pipeline.load_tile_encoder_transforms())
    dataloader = DataLoader(dataset, batch_size=GIGAPATH_TILE_BATCH_SIZE, shuffle=False)
    features = []
    coords = []
    try:
        tile_encoder.eval()
        with torch.no_grad():
            with _quiet_encoding():
                with torch.cuda.amp.autocast(dtype=torch.float16, enabled=device.type == "cuda"):
                    for batch in dataloader:
                        imgs = batch["img"].to(device, non_blocking=True)
                        batch_features = tile_encoder(imgs)
                        features.append(batch_features.detach().cpu())
                        coords.append(batch["coords"].detach().cpu())
    finally:
        tile_encoder.train(prev_training)

    return {"features": torch.cat(features, dim=0), "coords": torch.cat(coords, dim=0)}


__all__ = ["GIGAPATH_TILE_BATCH_SIZE", "_build_gigapath_model", "_load_gigapath_patch_outputs", "encode_slide"]
