from __future__ import annotations

from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig
from open_clip.loss import ClipLoss, SigLipLoss

from hescape.constants import DatasetEnum
from hescape.models._utils import print_trainable_parameters
from hescape.models.dnameth_models.dnameth_encoder import DnaMethEncoder
from hescape.models.image_models.image_encoder import ImageEncoder


class CLIPModel(nn.Module):
    """CLIP model."""

    def __init__(
        self,
        input_sites: int,
        embed_dim: int,
        img_enc_name: Literal["ctranspath", "densenet", "uni", "optimus", "conch", "gigapath", "titan", "prism", "feather"],
        dnameth_enc_name: str,
        cpgpt_root_dir: str,
        cpgpt_model_name: str,
        loss: Literal["CLIP", "SIGLIP"],
        tile_finetune: str,
        slide_finetune: str,
        dnameth_finetune: str,
        n_tissue: int | None = None,
        n_region: int | None = None,
        image_size: int = 224,
        temperature: float = 0.07,
        world_size: int = 1,
        rank: int = 0,
        cfg: DictConfig | None = None,
        **kwargs: Any,
    ):
        super().__init__()

        image_encoder_kwargs: dict[str, Any] = {
            "model_name": img_enc_name,
            "embed_dim": embed_dim,
            "proj": kwargs.get("img_proj", "linear"),
            "tile_finetune": tile_finetune,
            "slide_finetune": slide_finetune,
        }
        if "img_enc_path" in kwargs:
            image_encoder_kwargs["checkpoint_path"] = kwargs["img_enc_path"]
        for optional_key in ("global_pool", "use_slide_encoder"):
            if optional_key in kwargs:
                image_encoder_kwargs[optional_key] = kwargs[optional_key]

        self.image_encoder = ImageEncoder(**image_encoder_kwargs)

        self.dnameth_enc_name = dnameth_enc_name
        self.dnameth_encoder = DnaMethEncoder(
            input_sites=input_sites,
            cpgpt_root_dir=cpgpt_root_dir,
            cpgpt_model_name=cpgpt_model_name,
            finetune=dnameth_finetune,
            embed_dim=embed_dim,
            proj=kwargs.get("dnameth_proj", kwargs.get("gene_proj", "identity")),
        )

        print_trainable_parameters(img_enc_name, self.image_encoder)
        print_trainable_parameters(dnameth_enc_name, self.dnameth_encoder)

        # ------------------------
        # CLIP Loss Setup
        # ------------------------
        self.temperature = temperature
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / temperature))

        if loss == "CLIP":
            self.logit_bias = None
            loss_fn = ClipLoss(world_size=world_size, rank=rank)
        elif loss == "SIGLIP":
            self.logit_bias = nn.Parameter(torch.ones([]) * -10)
            loss_fn = SigLipLoss(world_size=world_size, rank=rank)
        else:
            raise ValueError(f"Loss {loss} not supported.")
        self.loss = loss_fn

    def forward(self, batch: dict[str, Any], norm: bool = True):
        """Forward pass: returns (img_embed, dnameth_embed, logit_scale.exp())."""
        dnameth_input = batch[DatasetEnum.DNAMETH]
        txt_paths = batch.get("dnameth_path")
        if not isinstance(dnameth_input, dict):
            raise TypeError(
                "CLIPModel expects DNAmeth input as a CpGPT batch dict (from CpGPTDataset + cpgpt_data_collate). "
                "If you are providing beta TSV paths, you are using the legacy path and must switch the datamodule."
            )

        dnameth_embed = self.dnameth_encoder(dnameth_input, text_paths=txt_paths)
        img_embed = self.image_encoder(batch[DatasetEnum.IMG])

        if norm:
            return (
                F.normalize(img_embed, p=2, dim=-1),
                F.normalize(dnameth_embed, p=2, dim=-1),
                self.logit_scale.exp(),
            )

        return img_embed, dnameth_embed, self.logit_scale.exp()

    def compute_loss(self, img_embed, dnameth_embed):
        """Compute the contrastive loss."""
        if self.logit_bias is not None:
            contrastive_loss = self.loss(
                img_embed, dnameth_embed, logit_scale=self.logit_scale.exp(), logit_bias=self.logit_bias
            )
        else:
            contrastive_loss = self.loss(img_embed, dnameth_embed, logit_scale=self.logit_scale.exp())
        return contrastive_loss
