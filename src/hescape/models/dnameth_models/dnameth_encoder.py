# hescape/models/dnameth_models/dnameth_encoder.py
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict

import torch
import torch.nn as nn
from timm.layers.mlp import Mlp

from hescape.models._utils import print_trainable_parameters
from hescape.models.dnameth_models._cpgpt import _build_cpgpt_model

FINETUNE_MODES = ("frozen", "full", "lora")


class DnaMethEncoder(nn.Module):
    """
    CpGPT-backed DNA methylation encoder.

    IMPORTANT:
      - No default CpGPT model name exists here.
      - This module expects the CpGPT *batch dict* produced by CpGPTDataset + cpgpt_data_collate.
      - CpGPT root layout is fixed (dependencies/ + data/ under cpgpt_root_dir).
      - finetune must be one of: frozen | full | lora (strings only).
    """

    def __init__(
        self,
        input_sites: int | None,
        cpgpt_root_dir: str,
        cpgpt_model_name: str,
        *,
        embed_dim: int = 128,
        finetune: str,
        proj: str = "identity",
        **kwargs: Any,
    ):
        super().__init__()
        _ = kwargs

        if finetune not in FINETUNE_MODES:
            raise ValueError(f"finetune must be one of {FINETUNE_MODES}, got {finetune!r}")

        self.embed_dim = int(embed_dim)
        self.proj = str(proj)
        self.finetune_mode = finetune

        self.trunk = _build_cpgpt_model(
            checkpoint_root=cpgpt_root_dir,
            in_features=input_sites or 0,
            out_features=self.embed_dim,
            model_name=cpgpt_model_name,
            enable_lora=(self.finetune_mode == "lora"),
        )

        cpgpt_model = getattr(self.trunk, "model", None)
        if not isinstance(cpgpt_model, nn.Module):
            raise RuntimeError("CpGPT runner does not expose a valid nn.Module under 'model'.")
        self.cpgpt: nn.Module = cpgpt_model

        self.trunk_dim = int(getattr(self.trunk, "embedding_dim", 128))
        self.head = self._build_head(self.proj, self.trunk_dim, self.embed_dim)

        self._configure_trainability()

    @staticmethod
    def _build_head(proj: str, in_features: int, embed_dim: int) -> nn.Sequential:
        head_layers = OrderedDict()
        if proj == "identity":
            head_layers["proj"] = nn.Identity()
        elif proj == "linear":
            head_layers["proj"] = nn.Linear(in_features, embed_dim)
        elif proj == "mlp":
            head_layers["mlp"] = Mlp(in_features, 2 * embed_dim, embed_dim, drop=0.2, norm_layer=nn.LayerNorm)
        else:
            raise ValueError(f"Unknown projection type: {proj}")
        return nn.Sequential(head_layers)

    def _configure_trainability(self) -> None:
        # Freeze everything by default
        for p in self.parameters():
            p.requires_grad = False

        # Always train projection head
        for p in self.head.parameters():
            p.requires_grad = True

        if self.finetune_mode == "full":
            for p in self.cpgpt.parameters():
                p.requires_grad = True
        elif self.finetune_mode == "lora":
            for name, p in self.cpgpt.named_parameters():
                p.requires_grad = "lora_" in name.lower()

        print_trainable_parameters("dnameth_encoder", self)

    def forward(self, beta_batch: Dict[str, Any], text_paths) -> torch.Tensor:
        if not isinstance(beta_batch, dict):
            raise TypeError(
                "DnaMethEncoder expects a CpGPT batch dict (from CpGPTDataset + cpgpt_data_collate). "
                "Your datamodule must provide CpGPT batches, not beta TSV paths."
            )

        if self.finetune_mode in {"full", "lora"}:
            emb = self.trunk.encode_cpgpt_batch_autograd(beta_batch)
        else:
            emb = self.trunk.encode_cpgpt_batch(beta_batch, text_paths=text_paths)

        return self.head(emb)

    def print_trainable(self, tag: str = "dnameth"):
        print_trainable_parameters(tag, self)
