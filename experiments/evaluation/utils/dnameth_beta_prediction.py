# from __future__ import annotations
#
# import json
# import logging
# import random
# from pathlib import Path
# from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple
#
# import numpy as np
# import torch
# from tqdm.auto import tqdm
#
# from hescape.evaluation import SampleIndex
#
# from utils.cache import CacheIndex
# from utils.io import load_vectors
#
#
# _LOG = logging.getLogger(__name__)
#
#
# def _resolve_device(device: str) -> torch.device:
#     if device.startswith("cuda") and not torch.cuda.is_available():
#         return torch.device("cpu")
#     return torch.device(device)
#
#
# def _resolve_path(path: str | Path, root_dir: str | Path) -> Path:
#     p = Path(path)
#     return p if p.is_absolute() else (Path(root_dir) / p)
#
#
# def _load_vocab_sites(vocab_path: str | Path) -> List[str]:
#     """
#     Load CpGPT vocab sites from a json file.
#     Supports:
#       - list[str]
#       - dict with a list under keys: input, sites, var_names, features
#     """
#     with open(vocab_path, "r", encoding="utf-8") as handle:
#         data = json.load(handle)
#
#     if isinstance(data, list):
#         return [str(x) for x in data]
#
#     if isinstance(data, dict):
#         for key in ("input", "sites", "var_names", "features"):
#             if key in data and isinstance(data[key], list):
#                 return [str(x) for x in data[key]]
#
#     raise ValueError(f"Unrecognized CpGPT vocabulary format in {vocab_path}")
#
#
# def _beta_path_for_sample(sample: Any, root_dir: str | Path) -> Path | None:
#     """
#     Extract beta TSV path from JSONL-backed sample metadata.
#
#     Expected fields (as in preprocess code):
#       - methylation_beta.local_path OR methylation_beta.file_path
#     """
#     rel = sample.get("methylation_beta.local_path", default=None) or sample.get("methylation_beta.file_path", default=None)
#     if rel is None:
#         return None
#     return _resolve_path(str(rel), root_dir)
#
#
# def _read_sites_in_beta_file(beta_path: Path) -> set[str]:
#     """
#     Read all CpG site IDs from a beta TSV (first column).
#     Assumes tab-delimited lines: <site>\t<value>
#     """
#     sites: set[str] = set()
#     with beta_path.open("r", encoding="utf-8") as f:
#         for line in f:
#             line = line.strip()
#             if not line:
#                 continue
#             site = line.split("\t", 1)[0]
#             if site:
#                 sites.add(site)
#     return sites
#
#
# def _choose_target_sites(
#     train_beta_paths: Sequence[Path],
#     vocab_sites: Sequence[str],
#     *,
#     num_probe_files: int,
#     max_sites: int,
#     seed: int,
# ) -> List[str]:
#     """
#     Choose CpG sites to predict:
#       1) sample up to num_probe_files beta TSVs from train
#       2) compute intersection of (sites_in_file ∩ vocab) across sampled files
#       3) if intersection is empty, fall back to union of (sites_in_file ∩ vocab)
#       4) cap at max_sites (random but deterministic by seed)
#     """
#     if not train_beta_paths:
#         raise ValueError("No train methylation beta paths available to select target sites.")
#
#     rng = random.Random(int(seed))
#     paths = list(train_beta_paths)
#
#     if num_probe_files > 0 and len(paths) > int(num_probe_files):
#         paths = rng.sample(paths, k=int(num_probe_files))
#
#     vocab_set = set(map(str, vocab_sites))
#
#     # Prefer intersection for stability
#     candidate: set[str] | None = None
#     for p in tqdm(paths, desc="Select CpG sites (intersection)", leave=False):
#         sites = _read_sites_in_beta_file(p)
#         sites = sites & vocab_set
#         candidate = sites if candidate is None else (candidate & sites)
#         if candidate is not None and not candidate:
#             break
#
#     if not candidate:
#         union: set[str] = set()
#         for p in tqdm(paths, desc="Select CpG sites (union)", leave=False):
#             union |= (_read_sites_in_beta_file(p) & vocab_set)
#         candidate = union
#
#     if not candidate:
#         raise ValueError("No CpG sites found after overlapping CpGPT vocab with sampled beta files.")
#
#     chosen = sorted(candidate)
#     if max_sites > 0 and len(chosen) > int(max_sites):
#         chosen = rng.sample(chosen, k=int(max_sites))
#         chosen.sort()
#
#     return chosen
#
#
# def _load_beta_vector(beta_path: Path, site_to_idx: Mapping[str, int]) -> Tuple[np.ndarray, np.ndarray]:
#     """
#     Load beta values for selected sites from a TSV.
#
#     Returns:
#       y: float32 array [S] where missing/non-numeric entries are left as 0.0
#       m: float32 mask  [S] with 1.0 where y is observed, else 0.0
#
#     Uses an early-stop when all sites are found.
#     """
#     s = len(site_to_idx)
#     y = np.zeros((s,), dtype=np.float32)
#     m = np.zeros((s,), dtype=np.float32)
#
#     remaining = s
#     with beta_path.open("r", encoding="utf-8") as f:
#         for line in f:
#             if remaining == 0:
#                 break
#             line = line.strip()
#             if not line:
#                 continue
#             parts = line.split("\t")
#             if len(parts) < 2:
#                 continue
#
#             site = parts[0]
#             idx = site_to_idx.get(site)
#             if idx is None:
#                 continue
#
#             raw = parts[1].strip()
#             if not raw:
#                 continue
#             up = raw.upper()
#             if up in {"NA", "N/A", "NAN", "NULL"}:
#                 continue
#
#             try:
#                 val = float(raw)
#             except Exception:
#                 continue
#             if not np.isfinite(val):
#                 continue
#
#             y[idx] = float(val)
#             if m[idx] == 0.0:
#                 m[idx] = 1.0
#                 remaining -= 1
#
#     return y, m
#
#
# def _build_targets(
#     sample_ids: Sequence[str],
#     sid_to_beta_path: Mapping[str, Path],
#     target_sites: Sequence[str],
#     *,
#     min_sites_per_sample: int,
# ) -> Tuple[List[str], np.ndarray, np.ndarray]:
#     """
#     Build (ids, Y, mask) for the given sample ids.
#
#     Samples with fewer than min_sites_per_sample observed sites are skipped.
#     """
#     site_to_idx = {str(s): i for i, s in enumerate(target_sites)}
#
#     kept_ids: List[str] = []
#     ys: List[np.ndarray] = []
#     ms: List[np.ndarray] = []
#
#     for sid in tqdm(sample_ids, desc="Load beta targets", leave=False):
#         p = sid_to_beta_path.get(sid)
#         if p is None or not p.exists():
#             continue
#
#         y, m = _load_beta_vector(p, site_to_idx)
#         if int(m.sum()) < int(min_sites_per_sample):
#             continue
#
#         kept_ids.append(sid)
#         ys.append(y)
#         ms.append(m)
#
#     if not kept_ids:
#         raise ValueError("No samples contained enough observed beta values for the selected CpG sites.")
#
#     return kept_ids, np.stack(ys, axis=0), np.stack(ms, axis=0)
#
#
# def _standardize_x(x_train: np.ndarray, x_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
#     mu = x_train.mean(axis=0, keepdims=True)
#     sigma = x_train.std(axis=0, keepdims=True)
#     sigma[sigma < 1e-12] = 1.0
#     return (x_train - mu) / sigma, (x_test - mu) / sigma
#
#
# class _BetaMLP(torch.nn.Module):
#     def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
#         super().__init__()
#         h = int(hidden_dim)
#         if h > 0:
#             self.net = torch.nn.Sequential(
#                 torch.nn.Linear(int(in_dim), h),
#                 torch.nn.ReLU(inplace=True),
#                 torch.nn.Linear(h, int(out_dim)),
#             )
#         else:
#             self.net = torch.nn.Linear(int(in_dim), int(out_dim))
#
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         return self.net(x)
#
#
# def _train_beta_predictor(
#     x_train: np.ndarray,
#     y_train: np.ndarray,
#     m_train: np.ndarray,
#     *,
#     device: str,
#     hidden_dim: int,
#     epochs: int,
#     batch_size: int,
#     lr: float,
#     weight_decay: float,
#     seed: int,
#     progress_desc: str,
# ) -> torch.nn.Module:
#     dev = _resolve_device(device)
#
#     torch.manual_seed(int(seed))
#     np.random.seed(int(seed))
#
#     model = _BetaMLP(in_dim=int(x_train.shape[1]), hidden_dim=int(hidden_dim), out_dim=int(y_train.shape[1])).to(dev)
#     opt = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
#
#     x_t = torch.from_numpy(x_train).float()
#     y_t = torch.from_numpy(y_train).float()
#     m_t = torch.from_numpy(m_train).float()
#
#     ds = torch.utils.data.TensorDataset(x_t, y_t, m_t)
#     dl = torch.utils.data.DataLoader(ds, batch_size=int(batch_size), shuffle=True, drop_last=False)
#
#     model.train()
#     for _ in tqdm(range(int(epochs)), desc=progress_desc, leave=False):
#         for xb, yb, mb in dl:
#             xb = xb.to(dev)
#             yb = yb.to(dev)
#             mb = mb.to(dev)
#
#             pred = model(xb)
#             diff = (pred - yb) * mb
#             denom = torch.clamp(mb.sum(), min=1.0)
#             loss = (diff.pow(2).sum()) / denom
#
#             opt.zero_grad(set_to_none=True)
#             loss.backward()
#             opt.step()
#
#     return model
#
#
# def _predict_beta(model: torch.nn.Module, x: np.ndarray, *, device: str) -> np.ndarray:
#     dev = _resolve_device(device)
#     model.eval()
#     with torch.no_grad():
#         pred = model(torch.from_numpy(x).float().to(dev)).detach().cpu().numpy().astype(np.float32, copy=False)
#     return pred
#
#
# def _masked_metrics(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
#     mask = np.asarray(mask, dtype=np.float32)
#     denom = float(mask.sum())
#     if denom <= 0:
#         return {"mse": float("nan"), "rmse": float("nan"), "mae": float("nan")}
#
#     diff = (np.asarray(y_pred, dtype=np.float32) - np.asarray(y_true, dtype=np.float32)) * mask
#     mse = float(np.sum(diff * diff) / denom)
#     mae = float(np.sum(np.abs(diff)) / denom)
#     rmse = float(np.sqrt(mse))
#
#     # Flattened correlations on observed entries
#     obs = mask.astype(bool)
#     if int(obs.sum()) >= 2:
#         vt = y_true[obs].astype(np.float64, copy=False)
#         vp = y_pred[obs].astype(np.float64, copy=False)
#         pearson_flat = float(np.corrcoef(vt, vp)[0, 1])
#     else:
#         pearson_flat = float("nan")
#
#     # Mean per-site Pearson (common in gene-expression prediction papers)
#     per_site: List[float] = []
#     for j in range(int(y_true.shape[1])):
#         mj = obs[:, j]
#         if int(mj.sum()) < 2:
#             continue
#         vt = y_true[mj, j].astype(np.float64, copy=False)
#         vp = y_pred[mj, j].astype(np.float64, copy=False)
#         c = float(np.corrcoef(vt, vp)[0, 1])
#         if np.isfinite(c):
#             per_site.append(c)
#
#     mean_site_pearson = float(np.mean(per_site)) if per_site else float("nan")
#
#     return {
#         "mse": mse,
#         "rmse": rmse,
#         "mae": mae,
#         "pearson_flat": pearson_flat,
#         "mean_site_pearson": mean_site_pearson,
#     }
#
#
# def _filter_ids_by_manifest(ids: Sequence[str], manifest: Mapping[str, Path]) -> List[str]:
#     return [sid for sid in ids if sid in manifest]
#
#
# def run_dnameth_beta_prediction(
#     cfg: Mapping[str, Any],
#     *,
#     train_index: SampleIndex,
#     test_index: SampleIndex,
#     cache_index: CacheIndex,
#     project_field: str | None,
#     device: str,
# ) -> List[dict]:
#     """
#     Optional evaluation task:
#       Train a multi-target regressor (MLP) to predict DNA methylation beta values
#       from slide embeddings, and evaluate on the test split.
#
#     Returns a list of results entries to be appended to results.json.
#     """
#     beta_cfg = (cfg.get("dnameth_beta_prediction") or {}) if isinstance(cfg, Mapping) else {}
#     if not bool(beta_cfg.get("enabled", False)):
#         return []
#
#     ds_cfg = cfg.get("dataset", {}) or {}
#     train_root = ds_cfg.get("train", {}).get("root_dir")
#     test_root = ds_cfg.get("test", {}).get("root_dir")
#     vocab_path = ds_cfg.get("cpgpt_vocab_path")
#
#     if train_root is None or test_root is None:
#         raise ValueError("dnameth_beta_prediction requires dataset.train.root_dir and dataset.test.root_dir.")
#     if vocab_path is None:
#         raise ValueError("dnameth_beta_prediction requires dataset.cpgpt_vocab_path pointing to CpGPT vocab json.")
#
#     projects = beta_cfg.get("projects", None)
#     projects_set = set(map(str, projects)) if isinstance(projects, (list, tuple)) else None
#
#     num_probe_files = int(beta_cfg.get("num_probe_files", 10))
#     max_sites = int(beta_cfg.get("max_sites", 2048))
#     seed = int(beta_cfg.get("seed", 42))
#     min_sites_per_sample = int(beta_cfg.get("min_sites_per_sample", 1))
#
#     # Hyperparams: reuse classifier block (keeps config surface small)
#     clf_cfg = cfg.get("classifier", {}) or {}
#     hidden_dim = int(clf_cfg.get("hidden_dim", 256))
#     epochs = int(clf_cfg.get("epochs", 50))
#     batch_size = int(clf_cfg.get("batch_size", 64))
#     lr = float(clf_cfg.get("lr", 3e-4))
#     weight_decay = float(clf_cfg.get("weight_decay", 0.0))
#
#     _LOG.info(
#         "dnameth_beta_prediction enabled: num_probe_files=%d max_sites=%d seed=%d min_sites_per_sample=%d",
#         num_probe_files,
#         max_sites,
#         seed,
#         min_sites_per_sample,
#     )
#
#     vocab_sites = _load_vocab_sites(vocab_path)
#
#     # Collect sample ids + beta paths (optionally filtered by project)
#     def collect(index: SampleIndex, root_dir: str | Path) -> Tuple[List[str], Dict[str, Path]]:
#         ids: List[str] = []
#         mapping: Dict[str, Path] = {}
#         for sample in index:
#             if projects_set is not None and project_field:
#                 proj = sample.get(project_field, default=None)
#                 if proj is None or str(proj) not in projects_set:
#                     continue
#
#             p = _beta_path_for_sample(sample, root_dir)
#             if p is None:
#                 continue
#             if not p.exists():
#                 continue
#
#             sid = str(sample.sample_id)
#             ids.append(sid)
#             mapping[sid] = p
#         return ids, mapping
#
#     train_ids_all, train_beta = collect(train_index, train_root)
#     test_ids_all, test_beta = collect(test_index, test_root)
#
#     if not train_ids_all or not test_ids_all:
#         _LOG.info("Skipping dnameth_beta_prediction: no train/test samples after path/project filtering.")
#         return []
#
#     # Select sites from train beta files
#     target_sites = _choose_target_sites(
#         list(train_beta.values()),
#         vocab_sites,
#         num_probe_files=num_probe_files,
#         max_sites=max_sites,
#         seed=seed,
#     )
#
#     sites_preview = target_sites[:10]
#     _LOG.info("Selected %d CpG sites (preview=%s)", len(target_sites), sites_preview)
#
#     # Build targets once (shared across all embedding models)
#     train_ids, y_train, m_train = _build_targets(
#         train_ids_all,
#         train_beta,
#         target_sites,
#         min_sites_per_sample=min_sites_per_sample,
#     )
#     test_ids, y_test, m_test = _build_targets(
#         test_ids_all,
#         test_beta,
#         target_sites,
#         min_sites_per_sample=min_sites_per_sample,
#     )
#
#     id_to_row_train = {sid: i for i, sid in enumerate(train_ids)}
#     id_to_row_test = {sid: i for i, sid in enumerate(test_ids)}
#
#     results: List[dict] = []
#
#     for model_name, embedders in cache_index.model_embedders.items():
#         for embedder in embedders:
#             m_train_manifest = cache_index.manifests[(model_name, "train", embedder)]
#             m_test_manifest = cache_index.manifests[(model_name, "test", embedder)]
#
#             train_ids_f = _filter_ids_by_manifest(train_ids, m_train_manifest)
#             test_ids_f = _filter_ids_by_manifest(test_ids, m_test_manifest)
#
#             if not train_ids_f or not test_ids_f:
#                 _LOG.info(
#                     "Skipping dnameth_beta_prediction for %s|%s: no samples after manifest filtering.",
#                     model_name,
#                     embedder,
#                 )
#                 continue
#
#             # Align Y/mask to filtered ids
#             tr_idx = np.asarray([id_to_row_train[sid] for sid in train_ids_f], dtype=int)
#             te_idx = np.asarray([id_to_row_test[sid] for sid in test_ids_f], dtype=int)
#
#             y_tr = y_train[tr_idx]
#             m_tr = m_train[tr_idx]
#             y_te = y_test[te_idx]
#             m_te = m_test[te_idx]
#
#             # Load embeddings
#             train_vecs = load_vectors(train_ids_f, m_train_manifest, desc=f"load {model_name}|{embedder} (train) [beta]")
#             test_vecs = load_vectors(test_ids_f, m_test_manifest, desc=f"load {model_name}|{embedder} (test) [beta]")
#
#             x_tr = np.stack([train_vecs[sid] for sid in train_ids_f]).astype(np.float32, copy=False)
#             x_te = np.stack([test_vecs[sid] for sid in test_ids_f]).astype(np.float32, copy=False)
#
#             x_tr, x_te = _standardize_x(x_tr, x_te)
#
#             predictor = _train_beta_predictor(
#                 x_tr,
#                 y_tr,
#                 m_tr,
#                 device=device,
#                 hidden_dim=hidden_dim,
#                 epochs=epochs,
#                 batch_size=batch_size,
#                 lr=lr,
#                 weight_decay=weight_decay,
#                 seed=seed,
#                 progress_desc=f"train beta [{model_name}|{embedder}]",
#             )
#
#             pred = _predict_beta(predictor, x_te, device=device)
#             metrics = _masked_metrics(y_te, pred, m_te)
#
#             # Some helpful dataset stats
#             mean_sites_train = float(m_tr.sum(axis=1).mean()) if m_tr.size else float("nan")
#             mean_sites_test = float(m_te.sum(axis=1).mean()) if m_te.size else float("nan")
#
#             results.append(
#                 {
#                     "model": model_name,
#                     "embedder": embedder,
#                     "task_group": "dnameth_beta_prediction",
#                     "task": "ALL__dnameth_beta_values",
#                     "type": "multitarget_regression",
#                     "project": None,
#                     "protocol": "train->test",
#                     "samples": {"train": int(x_tr.shape[0]), "test": int(x_te.shape[0])},
#                     "targets": {
#                         "num_sites": int(len(target_sites)),
#                         "sites_preview": sites_preview,
#                         "selection": {
#                             "num_probe_files": int(num_probe_files),
#                             "max_sites": int(max_sites),
#                             "seed": int(seed),
#                         },
#                         "projects_filter": sorted(projects_set) if projects_set is not None else None,
#                     },
#                     "observed": {
#                         "mean_sites_per_sample_train": mean_sites_train,
#                         "mean_sites_per_sample_test": mean_sites_test,
#                     },
#                     "metrics": metrics,
#                 }
#             )
#
#     return results