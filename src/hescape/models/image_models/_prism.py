from __future__ import annotations

import os
from typing import Dict, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel

VIRCHOW_MODEL_NAME = "virchow"
PRISM_MODEL_NAME = "paige-ai/Prism"
PRISM_EMBED_DIM = 1280
PATCH_BATCH_SIZE = 256
PATCH_NUM_WORKERS = 16


class PatchDatasetCustom(Dataset):
    def __init__(self, patches_folder_path, transform=None):
        self.patches_folder_path = patches_folder_path
        self.transform = transform
        self.image_files = sorted([f for f in os.listdir(patches_folder_path) if f.endswith(".png")])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):
        filename = self.image_files[index]
        image_path = os.path.join(self.patches_folder_path, filename)
        tile = Image.open(image_path).convert("RGB")
        x, y = self._parse_coords(filename)
        if self.transform:
            tile = self.transform(tile)
        return tile, (x, y)

    def _parse_coords(self, filename):
        name_no_ext = os.path.splitext(filename)[0]
        parts = name_no_ext.split("_")
        x = int(parts[0].replace("x", ""))
        y = int(parts[1].replace("y", ""))
        return x, y

    def get_all_coords(self):
        all_coords = []
        for filename in self.image_files:
            x, y = self._parse_coords(filename)
            all_coords.append([x, y])
        return all_coords


def _build_prism_model() -> Tuple[torch.nn.Module, torch.nn.Module]:
    from trident.patch_encoder_models import encoder_factory as patch_encoder_factory

    patch_encoder = patch_encoder_factory(VIRCHOW_MODEL_NAME)
    slide_encoder = AutoModel.from_pretrained(PRISM_MODEL_NAME, trust_remote_code=True)
    return patch_encoder, slide_encoder


def _load_prism_patch_outputs(slide_dir: str, patch_encoder: torch.nn.Module) -> Dict[str, torch.Tensor]:
    dataset = PatchDatasetCustom(slide_dir, patch_encoder.eval_transforms)
    dataloader = DataLoader(
        dataset,
        batch_size=PATCH_BATCH_SIZE,
        num_workers=PATCH_NUM_WORKERS,
        pin_memory=False,
    )

    device = next(patch_encoder.parameters()).device
    prev_training = patch_encoder.training
    features = []
    try:
        patch_encoder.eval()
        with torch.no_grad():
            for imgs, _ in dataloader:
                imgs = imgs.to(device)
                batch_features = patch_encoder(imgs)
                features.append(batch_features.detach().cpu())
    finally:
        patch_encoder.train(prev_training)

    coords = torch.tensor(dataset.get_all_coords(), dtype=torch.long)
    return {"features": torch.cat(features, dim=0), "coords": coords}


def encode_prism_slide(
    features: torch.Tensor,
    coords: torch.Tensor,
    slide_encoder_model: torch.nn.Module,
) -> Dict[str, torch.Tensor]:
    del coords

    device = next(slide_encoder_model.parameters()).device
    if features.dim() == 2:
        features = features.unsqueeze(0)
    features = features.to(device, non_blocking=True)
    slide_feat = slide_encoder_model.slide_representations(features)["image_embedding"]
    return {"last_layer_embed": slide_feat}


__all__ = [
    "PATCH_BATCH_SIZE",
    "PATCH_NUM_WORKERS",
    "PRISM_EMBED_DIM",
    "PRISM_MODEL_NAME",
    "VIRCHOW_MODEL_NAME",
    "_build_prism_model",
    "_load_prism_patch_outputs",
    "encode_prism_slide",
]
