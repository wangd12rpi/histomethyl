# hescape/models/dnameth_models/_cpgpt.py
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from torch import nn
from hescape.models._cache import EmbeddingCache
from cpgpt.infer.cpgpt_inferencer import CpGPTInferencer

try:
    from peft import LoraConfig, get_peft_model

    _PEFT_AVAILABLE = True
except Exception:
    _PEFT_AVAILABLE = False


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


def _linear_lora_candidates(module: torch.nn.Module) -> Tuple[List[str], List[str]]:
    """
    Return:
      - full_names: full module names of nn.Linear layers
      - leaf_names: unique leaf names (last token) of nn.Linear layers
    """
    full_names: List[str] = []
    leaf_names = set()
    for name, m in module.named_modules():
        if isinstance(m, nn.Linear):
            full_names.append(name)
            leaf_names.add(name.split(".")[-1])
    return full_names, sorted(leaf_names)


def _print_lora_candidates(tag: str, module: torch.nn.Module) -> List[str]:
    full_names, leaf_names = _linear_lora_candidates(module)
    if _rank_zero():
        print(f"[LoRA candidates] {tag}: {len(full_names)} Linear modules")
        print(f"[LoRA candidates] {tag}: unique leaf names ({len(leaf_names)}): {leaf_names}")
        if full_names:
            print(f"[LoRA candidates] {tag}: full module names:")
            for n in full_names:
                print(f"  - {n}")
    # return leaf_names
    return ["self_attn", "linear1", "linear2"]


class CpGPTRunner:
    """
    Thin wrapper around CpGPT that encodes already-preprocessed CpGPT batches (dicts).

    IMPORTANT:
      - No default CpGPT model_name exists here.
      - model_name MUST be provided via YAML (datamodule -> model config).
      - Root layout is fixed:
          {root}/dependencies/model/{config,vocab,weights}/
          {root}/dependencies/human/
          {root}/data/
    """

    def __init__(
        self,
        root: str,
        model_name: str,
        *,
        enable_lora: bool,
    ) -> None:
        self.root = Path(root).resolve()
        self.model_name = str(model_name)

        self.dependencies_dir = self.root / "dependencies"
        self.human_dir = self.dependencies_dir / "human"
        self.data_dir = self.root / "data"

        model_root = self.dependencies_dir / "model"
        self.model_ckpt = model_root / "weights" / f"{self.model_name}.ckpt"
        self.model_cfg = model_root / "config" / f"{self.model_name}.yaml"
        self.model_vocab = model_root / "vocab" / f"{self.model_name}.json"

        inferencer = CpGPTInferencer(dependencies_dir=str(self.dependencies_dir), data_dir=str(self.data_dir))
        self.config = inferencer.load_cpgpt_config(str(self.model_cfg))
        self.model = inferencer.load_cpgpt_model(self.config, model_ckpt_path=str(self.model_ckpt), strict_load=True)
        self.embedding_cache = EmbeddingCache("cpgpt_embeddings") 
        self.embedding_dim = int(getattr(self.config.model.net, "d_embedding", 128))

        if enable_lora:
            if not _PEFT_AVAILABLE:
                raise RuntimeError("peft is required for CpGPT LoRA finetuning but is not installed.")

            # Hardcoded r=8 (requested). Targets default to discovered linear leaf names.
            targets = _print_lora_candidates("cpgpt", self.model)
            if not targets:
                raise RuntimeError("No nn.Linear modules found in CpGPT model; cannot apply LoRA.")

            self.model = get_peft_model(
                self.model,
                LoraConfig(
                    r=8,
                    lora_alpha=16,
                    lora_dropout=0.1,
                    target_modules=targets,
                    bias="none",
                ),
            )

    def encode_cpgpt_batch(self, batch: Dict[str, Any], text_paths: List[str]) -> torch.Tensor:
        
        cached_embeddings: Dict[str, torch.Tensor] = {}
        uncached_paths: List[str] = []

        for path in text_paths:
            cached = self.embedding_cache.get(path)
            if cached is not None:
                cached_embeddings[path] = cached
            else:
                uncached_paths.append(path)

        if uncached_paths:
            raise ValueError(f"Uncached paths: {uncached_paths}")

        result = [cached_embeddings[path].squeeze(0) for path in text_paths]
        result = torch.stack(result).to(torch.device(f"cuda:{_env_rank()}"))
        return result


    def encode_cpgpt_batch_autograd(self, batch: Dict[str, Any]) -> torch.Tensor:
        return self._encode_batch(batch, grad=True)

    def _encode_batch(self, batch: Dict[str, Any], *, grad: bool) -> torch.Tensor:
        device = next(self.model.parameters()).device

        # Move tensors to the CpGPT device
        for k, v in list(batch.items()):
            if torch.is_tensor(v):
                batch[k] = v.to(device)

        # CpGPT predict_step contract in this repo
        prev_predict_mode = getattr(self.model, "predict_mode_predict", None)
        prev_return_keys = getattr(self.model, "return_keys_predict", None)

        setattr(self.model, "predict_mode_predict", "forward")
        setattr(self.model, "return_keys_predict", ["sample_embedding"])

        prev_training = self.model.training
        try:
            # Only force eval for the no-grad path; for grad=True we respect outer training mode.
            if not grad:
                self.model.eval()

            if grad:
                pred = self.model.predict_step(batch, batch_idx=0)
            else:
                with torch.no_grad():
                    pred = self.model.predict_step(batch, batch_idx=0)

        finally:
            # restore predict hooks
            if prev_predict_mode is None:
                try:
                    delattr(self.model, "predict_mode_predict")
                except Exception:
                    pass
            else:
                setattr(self.model, "predict_mode_predict", prev_predict_mode)

            if prev_return_keys is None:
                try:
                    delattr(self.model, "return_keys_predict")
                except Exception:
                    pass
            else:
                setattr(self.model, "return_keys_predict", prev_return_keys)

            # restore mode
            self.model.train(prev_training)

        if "sample_embedding" in pred:
            emb = pred["sample_embedding"]
        elif "sample_embeddings" in pred:
            emb = pred["sample_embeddings"]
        else:
            raise KeyError(f"Unexpected CpGPT predict_step output keys: {list(pred.keys())}")

        if not isinstance(emb, torch.Tensor):
            emb = torch.as_tensor(emb, device=device)

        return emb.to(dtype=torch.float32)


def _build_cpgpt_model(
    checkpoint_root: str | Path,
    in_features: int,
    out_features: int,
    *,
    model_name: str,
    enable_lora: bool,
    **kwargs: Any,
) -> CpGPTRunner:
    # NOTE: model_name has NO default on purpose.
    _ = in_features
    _ = out_features
    _ = kwargs
    return CpGPTRunner(root=str(checkpoint_root), model_name=model_name, enable_lora=enable_lora)
