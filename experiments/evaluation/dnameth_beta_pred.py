from __future__ import annotations

import json
import logging
import math
import random
import re
import sys
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from matplotlib.colors import LinearSegmentedColormap
from tqdm.auto import tqdm


@dataclass(frozen=True)
class ModelSpec:
    name: str
    backbone: str
    init: str
    color: str | Sequence[str]
    checkpoint_path: str | None = None
    clip_output: bool = False


INDEX_PATH: str = "../../data/example_index.jsonl"
ROOT_DIR: str = "../../data"
PROJECT_FILTERS: list[str] | None = None
OUTPUT_PATH: str = "outputs/prediction.json"

PROTOCOL: str = "cv"
SEED: int = 42
TEST_SIZE: float = 0.2
FOLDS: int = 5

DEVICE: str = "cuda"
GIGAPATH_SERIES_EPOCHS: int = 30
FEATHER_SERIES_EPOCHS: int = 70
BATCH_SIZE: int = 64
LR: float = 2e-4
WEIGHT_DECAY: float = 0.0
HIDDEN_DIM: int = 256

TRAIN_SLIDE_ENCODER: bool = False

SITE_SELECTION_METHODS: List[str] = ["hybrid"]

PAPER_STD_THRESHOLD: float = 0.2
PAPER_IMBALANCE_THRESHOLD: float = 0.7
PAPER_MIN_OBS_FRAC: float = 1.0
# Set to 0 to use all available training samples for paper-style site stats.
PAPER_STATS_NUM_SAMPLES: int = 0
# Set to 0 to keep the natural number of sites remaining after filtering.
PAPER_MAX_SITES: int = 0

HYBRID_STD_THRESHOLD: float = 0.08
HYBRID_IMBALANCE_THRESHOLD: float = 0.8
HYBRID_MIN_OBS_FRAC: float = 0.95
# Set to 0 to use all available training samples for hybrid site stats.
HYBRID_STATS_NUM_SAMPLES: int = 0
# Set to 0 to keep the natural number of sites remaining after filtering.
HYBRID_MAX_SITES: int = 0

BASELINE_NUM_PROBE_FILES: int = 10
BASELINE_MAX_SITES: int = 65591

MIN_SITES_PER_SAMPLE: int = 1
TEST_MIN_PERCENT_TUMOR_CELLS: float | None = None
CLIP_PREDICTIONS_TO_UNIT_INTERVAL: bool = False

PLOT_MAX_POINTS_PER_FOLD: int = 8000
PLOT_MAX_POINTS_PER_MODEL: int = 28000
PLOT_HEXBIN_GRIDSIZE: int = 65
PLOT_DPI: int = 220
VAL_FRACTION: float = 0.05

BAR_METRICS: List[str] = [
    "pearson_flat",
    "median_site_pearson",
    "mean_site_pearson",
    "frac_sites_corr_gt_0.4",
]

BAR_METRIC_LABELS: Dict[str, str] = {
    "pearson_flat": "Flat Pearson",
    "median_site_pearson": "Median site r",
    "mean_site_pearson": "Mean site r",
    "frac_sites_corr_gt_0.4": "Frac site r > 0.4",
    "frac_sites_corr_gt_0.6": "Frac site r > 0.6",
    "rmse": "RMSE",
    "mae": "MAE",
    "mse": "MSE",
}

SCATTER_DENSITY_COLORS: List[str] = ["#F7FBFF", "#2594F6", "#5FB4FF", "#FFE44D"]

BACKGROUND = "white"
GRID_COLOR = "#DEE7F0"
AXIS_COLOR = "#D0D8E2"
TEXT_COLOR = "#15243A"
TITLE_SIZE = 14
LABEL_SIZE = 14
TICK_SIZE = 14

MODEL_SPECS: List[ModelSpec] = [
    ModelSpec(
        name="GigaPath",
        backbone="gigapath",
        init="base",
        color="#D7ECFF",
    ),
    ModelSpec(
        name="HistoMethyl GigaPath",
        backbone="gigapath",
        init="clip",
        checkpoint_path="../../checkpoints/histomethyl_gigapath.ckpt",
        color=["#52A7F0", "#5FB4FF"],
        clip_output=True,
    ),
    ModelSpec(
        name="Feather",
        backbone="feather",
        init="base",
        color="#DAFFE3",
    ),
    ModelSpec(
        name="HistoMethyl Feather",
        backbone="feather",
        init="clip",
        checkpoint_path="../../checkpoints/histomethyl_feather.ckpt",
        color=["#60D07C", "#76E592"],
        clip_output=True,
    ),
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
_LOG = logging.getLogger("dnameth_beta_pred")

plt.rcParams["font.family"] = ["Inter", "DejaVu Sans", "sans-serif"]


def _repo_root() -> Path:
    p = Path(__file__).resolve()
    for d in [p, *p.parents]:
        if (d / ".git").exists():
            return d
    return p.parents[2]


_REPO_ROOT = _repo_root()
_THIS_DIR = Path(__file__).resolve().parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from hescape.models.image_models.image_encoder import ImageEncoder  # noqa: E402

CPGPT_VOCAB_PATH: str = str((_REPO_ROOT / "data" / "cpgpt_files" / "dependencies" / "model" / "vocab" / "large.json").resolve())
SLIDE_FEATURE_DIMS: Dict[str, int] = {
    "gigapath": 768,
    "titan": 768,
    "prism": 1280,
    "feather": 512,
}


@dataclass(frozen=True)
class SampleRecord:
    sample_id: str
    slide_dir: str
    beta_path: str
    project_id: str
    percent_tumor_cells: float | None


def _resolve_user_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (Path(__file__).resolve().parent / p).resolve()


def _project_list() -> List[str] | None:
    if PROJECT_FILTERS is None:
        return None
    out = [str(x) for x in PROJECT_FILTERS if str(x).strip() != ""]
    return out or None


def _safe_float(x: Any) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    if not np.isfinite(v):
        return None
    return float(v)


def load_records(index_path: str, root_dir: str, project_filter: str | None) -> List[SampleRecord]:
    root = _resolve_user_path(root_dir)
    recs: List[SampleRecord] = []
    with _resolve_user_path(index_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if project_filter is not None and row["project_id"] != project_filter:
                continue

            slide = row["slide"]
            tile_local_path = slide.get("tile_local_path")
            beta_local_path = row["methylation_beta"].get("local_path")
            if tile_local_path is None or beta_local_path is None:
                continue

            slide_qc = slide.get("slide_qc") or {}
            recs.append(
                SampleRecord(
                    sample_id=str(slide["file_id"]),
                    slide_dir=str(root / tile_local_path),
                    beta_path=str(root / beta_local_path),
                    project_id=str(row["project_id"]),
                    percent_tumor_cells=_safe_float(slide_qc.get("percent_tumor_cells")),
                )
            )

    print(f"loaded {len(recs)} records from {project_filter}")
    return recs


def iter_beta_lines(beta_path: Path) -> Iterable[Tuple[str, str]]:
    with beta_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) < 2:
                continue
            yield parts[0], parts[1]


def parse_beta(raw: str) -> float | None:
    raw = raw.strip()
    if not raw:
        return None
    if raw.upper() in {"NA", "N/A", "NAN", "NULL"}:
        return None
    try:
        v = float(raw)
    except Exception:
        return None
    if not np.isfinite(v):
        return None
    return float(v)


def _sample_paths_for_stats(paths: Sequence[Path], *, seed: int, max_samples: int) -> List[Path]:
    sampled = list(paths)
    if max_samples > 0 and len(sampled) > max_samples:
        rng = random.Random(int(seed))
        sampled = rng.sample(sampled, k=int(max_samples))
    return sampled


def _collect_site_stats(
    beta_paths: Sequence[Path],
    *,
    desc: str,
    allowed_sites: set[str] | None = None,
) -> Tuple[Dict[str, List[float]], int]:
    stats: Dict[str, List[float]] = {}
    n_files = 0

    for p in tqdm(beta_paths, desc=desc, leave=False):
        n_files += 1
        for site, raw in iter_beta_lines(p):
            if allowed_sites is not None and site not in allowed_sites:
                continue
            v = parse_beta(raw)
            if v is None:
                continue
            rec = stats.get(site)
            if rec is None:
                rec = [0.0, 0.0, 0.0, 0.0, 0.0]
                stats[site] = rec

            n = rec[0] + 1.0
            delta = v - rec[1]
            mean = rec[1] + delta / n
            rec[2] = rec[2] + delta * (v - mean)
            rec[0] = n
            rec[1] = mean
            if v < 0.5:
                rec[3] += 1.0
            elif v > 0.5:
                rec[4] += 1.0

    return stats, n_files


def _filter_sites_from_stats(
    stats: Mapping[str, Sequence[float]],
    *,
    n_files: int,
    min_obs_frac: float,
    std_threshold: float,
    imbalance_threshold: float,
    max_sites: int,
) -> List[Tuple[str, float]]:
    candidates: List[Tuple[str, float]] = []
    denom_files = max(1.0, float(n_files))

    for site, rec in stats.items():
        n_obs = float(rec[0])
        obs_frac = n_obs / denom_files
        if obs_frac < float(min_obs_frac):
            continue
        if n_obs < 2.0:
            continue
        std = math.sqrt(max(0.0, float(rec[2]) / (n_obs - 1.0)))
        if std < float(std_threshold):
            continue
        denom = max(n_obs, 1.0)
        if max(float(rec[3]) / denom, float(rec[4]) / denom) > float(imbalance_threshold):
            continue
        candidates.append((str(site), float(std)))

    candidates.sort(key=lambda t: float(t[1]), reverse=True)
    if max_sites > 0:
        candidates = candidates[: int(max_sites)]
    return candidates


def choose_sites_paper(train_beta_paths: Sequence[Path], seed: int) -> Tuple[List[str], Dict[str, Any]]:
    paths = list(train_beta_paths)
    paths = _sample_paths_for_stats(paths, seed=seed, max_samples=PAPER_STATS_NUM_SAMPLES)
    stats, n_files = _collect_site_stats(paths, desc="paper site stats")
    candidates = _filter_sites_from_stats(
        stats,
        n_files=n_files,
        min_obs_frac=PAPER_MIN_OBS_FRAC,
        std_threshold=PAPER_STD_THRESHOLD,
        imbalance_threshold=PAPER_IMBALANCE_THRESHOLD,
        max_sites=PAPER_MAX_SITES,
    )

    sites = [s for (s, _std) in candidates]
    summary = {
        "method": "paper",
        "n_sites": int(len(sites)),
        "stats_num_samples": "all" if PAPER_STATS_NUM_SAMPLES <= 0 else int(PAPER_STATS_NUM_SAMPLES),
        "max_sites": "all" if PAPER_MAX_SITES <= 0 else int(PAPER_MAX_SITES),
    }
    print(f"paper style: {summary}")
    return sites, summary


def load_vocab_sites(vocab_path: str) -> List[str]:
    data = json.load(open(vocab_path, "r", encoding="utf-8"))
    if isinstance(data, list):
        return [str(x) for x in data]
    if isinstance(data, dict):
        for key in ("input", "sites", "var_names", "features"):
            if key in data and isinstance(data[key], list):
                return [str(x) for x in data[key]]
    return []


def choose_sites_baseline_vocab(train_beta_paths: Sequence[Path], seed: int) -> Tuple[List[str], Dict[str, Any]]:
    vocab = set(load_vocab_sites(CPGPT_VOCAB_PATH))
    paths = list(train_beta_paths)
    rng = random.Random(int(seed))
    if BASELINE_NUM_PROBE_FILES > 0 and len(paths) > BASELINE_NUM_PROBE_FILES:
        paths = rng.sample(paths, k=BASELINE_NUM_PROBE_FILES)

    observed: set[str] = set()
    for p in tqdm(paths, desc="baseline site stats", leave=False):
        for site, _raw in iter_beta_lines(p):
            if site in vocab:
                observed.add(site)

    sites = sorted(observed)
    if BASELINE_MAX_SITES > 0 and len(sites) > BASELINE_MAX_SITES:
        sites = rng.sample(sites, k=BASELINE_MAX_SITES)
        sites.sort()

    summary = {"method": "vocab", "n_sites": int(len(sites))}
    print(f"vocab style: {summary}")
    return sites, summary


def choose_sites_hybrid(train_beta_paths: Sequence[Path], seed: int) -> Tuple[List[str], Dict[str, Any]]:
    vocab = set(load_vocab_sites(CPGPT_VOCAB_PATH))
    paths = _sample_paths_for_stats(list(train_beta_paths), seed=seed, max_samples=HYBRID_STATS_NUM_SAMPLES)
    stats, n_files = _collect_site_stats(paths, desc="hybrid site stats", allowed_sites=vocab)
    candidates = _filter_sites_from_stats(
        stats,
        n_files=n_files,
        min_obs_frac=HYBRID_MIN_OBS_FRAC,
        std_threshold=HYBRID_STD_THRESHOLD,
        imbalance_threshold=HYBRID_IMBALANCE_THRESHOLD,
        max_sites=HYBRID_MAX_SITES,
    )

    sites = [s for (s, _std) in candidates]
    summary = {
        "method": "hybrid",
        "n_sites": int(len(sites)),
        "stats_num_samples": "all" if HYBRID_STATS_NUM_SAMPLES <= 0 else int(HYBRID_STATS_NUM_SAMPLES),
        "max_sites": "all" if HYBRID_MAX_SITES <= 0 else int(HYBRID_MAX_SITES),
        "std_threshold": float(HYBRID_STD_THRESHOLD),
        "imbalance_threshold": float(HYBRID_IMBALANCE_THRESHOLD),
        "min_obs_frac": float(HYBRID_MIN_OBS_FRAC),
    }
    print(f"hybrid style: {summary}")
    return sites, summary


def load_beta_vector(beta_path: Path, site_to_idx: Mapping[str, int]) -> Tuple[np.ndarray, np.ndarray]:
    s = len(site_to_idx)
    y = np.zeros((s,), dtype=np.float32)
    m = np.zeros((s,), dtype=np.float32)

    remaining = s
    for site, raw in iter_beta_lines(beta_path):
        if remaining == 0:
            break
        idx = site_to_idx.get(site)
        if idx is None:
            continue
        v = parse_beta(raw)
        if v is None:
            continue
        y[idx] = float(v)
        if m[idx] == 0.0:
            m[idx] = 1.0
            remaining -= 1

    return y, m


def build_targets(records: Sequence[SampleRecord], sites: Sequence[str]) -> Tuple[List[SampleRecord], np.ndarray, np.ndarray]:
    site_to_idx = {str(s): i for i, s in enumerate(sites)}

    kept: List[SampleRecord] = []
    ys: List[np.ndarray] = []
    ms: List[np.ndarray] = []

    for rec in tqdm(records, desc="load targets", leave=False):
        y, m = load_beta_vector(Path(rec.beta_path), site_to_idx)
        if float(m.sum()) < float(MIN_SITES_PER_SAMPLE):
            continue
        kept.append(rec)
        ys.append(y)
        ms.append(m)

    if not kept:
        return [], np.zeros((0, len(sites)), dtype=np.float32), np.zeros((0, len(sites)), dtype=np.float32)

    return kept, np.stack(ys, 0), np.stack(ms, 0)


def load_slide_encoder_from_clip(image_encoder: ImageEncoder, ckpt_path: str | Path) -> None:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    slide_sd = {k.split("slide_encoder.", 1)[1]: v for k, v in sd.items() if "slide_encoder." in k}
    image_encoder.slide_encoder.load_state_dict(slide_sd, strict=False)


class BetaPredictor(nn.Module):
    def __init__(self, spec: ModelSpec, n_sites: int):
        super().__init__()

        slide_mode = "full" if TRAIN_SLIDE_ENCODER else "frozen"
        embed_dim = int(SLIDE_FEATURE_DIMS[str(spec.backbone)])

        self.image_encoder = ImageEncoder(
            model_name=str(spec.backbone),
            embed_dim=embed_dim,
            proj="linear",
            tile_finetune="frozen",
            slide_finetune=slide_mode,
            use_slide_encoder=True,
        )

        if spec.init == "clip":
            if spec.checkpoint_path is None:
                raise ValueError(f"Model '{spec.name}' requires a checkpoint_path for clip init.")
            load_slide_encoder_from_clip(self.image_encoder, str(_resolve_user_path(spec.checkpoint_path)))

        if not TRAIN_SLIDE_ENCODER:
            for p in self.image_encoder.parameters():
                p.requires_grad = False

        self.beta_head = nn.Sequential(
            nn.Linear(embed_dim, int(HIDDEN_DIM)),
            nn.ReLU(inplace=True),
            nn.Linear(int(HIDDEN_DIM), int(n_sites)),
        )

    def forward(self, slide_dirs: Sequence[str]) -> torch.Tensor:
        x = self.image_encoder.forward(list(slide_dirs), skip_head=True)
        return self.beta_head(x)


def masked_mse(pred: torch.Tensor, y: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    diff = (pred - y) * m
    return diff.pow(2).sum() / torch.clamp(m.sum(), min=1.0)


def _split_train_validation(
    slide_dirs: Sequence[str],
    y: np.ndarray,
    m: np.ndarray,
    *,
    seed: int,
) -> Tuple[List[str], np.ndarray, np.ndarray, List[str], np.ndarray, np.ndarray]:
    n = len(slide_dirs)
    if n == 0:
        return [], y[:0], m[:0], [], y[:0], m[:0]
    if n == 1:
        return list(slide_dirs), y, m, [], y[:0], m[:0]

    val_count = max(1, int(round(float(n) * float(VAL_FRACTION))))
    val_count = min(val_count, n - 1)

    rng = np.random.RandomState(int(seed))
    perm = np.arange(n, dtype=np.int64)
    rng.shuffle(perm)
    val_idx = np.sort(perm[:val_count])
    train_idx = np.sort(perm[val_count:])

    train_dirs = [slide_dirs[int(i)] for i in train_idx.tolist()]
    val_dirs = [slide_dirs[int(i)] for i in val_idx.tolist()]
    return train_dirs, y[train_idx], m[train_idx], val_dirs, y[val_idx], m[val_idx]


def epochs_for_spec(spec: ModelSpec) -> int:
    backbone = str(spec.backbone).strip().lower()
    if backbone == "gigapath":
        return int(GIGAPATH_SERIES_EPOCHS)
    if backbone == "feather":
        return int(FEATHER_SERIES_EPOCHS)
    return int(max(GIGAPATH_SERIES_EPOCHS, FEATHER_SERIES_EPOCHS))


def train_one(
    model: BetaPredictor,
    slide_dirs: Sequence[str],
    y: np.ndarray,
    m: np.ndarray,
    *,
    epochs: int,
    seed: int,
) -> float:
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()

    if not TRAIN_SLIDE_ENCODER:
        model.image_encoder.eval()

    train_dirs, y_train, m_train, val_dirs, y_val, m_val = _split_train_validation(
        list(slide_dirs),
        y,
        m,
        seed=seed,
    )

    y_t = torch.from_numpy(y_train).float()
    m_t = torch.from_numpy(m_train).float()
    y_val_t = torch.from_numpy(y_val).float() if len(val_dirs) > 0 else None
    m_val_t = torch.from_numpy(m_val).float() if len(val_dirs) > 0 else None

    class DS(torch.utils.data.Dataset):
        def __init__(self, dirs, y, m):
            self.dirs = list(dirs)
            self.y = y
            self.m = m

        def __len__(self):
            return len(self.dirs)

        def __getitem__(self, i):
            return self.dirs[i], self.y[i], self.m[i]

    def collate(batch):
        dirs = [b[0] for b in batch]
        yb = torch.stack([b[1] for b in batch], 0)
        mb = torch.stack([b[2] for b in batch], 0)
        return dirs, yb, mb

    dl = torch.utils.data.DataLoader(
        DS(train_dirs, y_t, m_t),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate,
    )
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.95),
    )

    last = 0.0
    num_epochs = max(1, int(epochs))
    best_val_loss = float("inf")
    best_state: Dict[str, torch.Tensor] | None = None
    epoch_bar = tqdm(range(num_epochs), desc="epochs", leave=False)
    for e in epoch_bar:
        epoch_loss_sum = 0.0
        epoch_steps = 0
        for dirs, yb, mb in dl:
            yb = yb.to(device)
            mb = mb.to(device)
            pred = model(dirs)
            loss = masked_mse(pred, yb, mb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            last = float(loss.detach().cpu().item())
            epoch_loss_sum += last
            epoch_steps += 1

        train_loss = epoch_loss_sum / max(epoch_steps, 1)

        val_loss = float("nan")
        if y_val_t is not None and m_val_t is not None and len(val_dirs) > 0:
            model.eval()
            with torch.no_grad():
                val_loss_sum = 0.0
                val_steps = 0
                for i in range(0, len(val_dirs), BATCH_SIZE):
                    val_chunk = val_dirs[i : i + BATCH_SIZE]
                    yb = y_val_t[i : i + BATCH_SIZE].to(device)
                    mb = m_val_t[i : i + BATCH_SIZE].to(device)
                    pred = model(val_chunk)
                    val_loss_sum += float(masked_mse(pred, yb, mb).detach().cpu().item())
                    val_steps += 1
                val_loss = val_loss_sum / max(val_steps, 1)
            model.train()
            if not TRAIN_SLIDE_ENCODER:
                model.image_encoder.eval()

        epoch_bar.set_postfix(train=f"{train_loss:.4f}", val=("nan" if not np.isfinite(val_loss) else f"{val_loss:.4f}"))
        val_str = "nan" if not np.isfinite(val_loss) else f"{val_loss:.6f}"
        print(f"epoch {e + 1}/{num_epochs}, train_loss {train_loss:.6f}, val_loss {val_str}")

        if np.isfinite(val_loss) and float(val_loss) < float(best_val_loss):
            best_val_loss = float(val_loss)
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)

    return last


def predict(model: BetaPredictor, slide_dirs: Sequence[str]) -> np.ndarray:
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    out: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(slide_dirs), BATCH_SIZE):
            chunk = slide_dirs[i : i + BATCH_SIZE]
            p = model(chunk).detach().cpu().numpy().astype(np.float32, copy=False)
            out.append(p)

    return np.concatenate(out, 0) if out else np.zeros((0, 0), np.float32)


def postprocess_pred(pred: np.ndarray, spec: ModelSpec) -> np.ndarray:
    _ = spec
    if CLIP_PREDICTIONS_TO_UNIT_INTERVAL:
        return np.clip(pred, 0.0, 1.0)
    return pred


def metrics(y: np.ndarray, pred: np.ndarray, m: np.ndarray) -> Dict[str, float]:
    diff = (pred - y) * m
    denom = float(m.sum()) if float(m.sum()) > 0 else 1.0
    mse = float((diff * diff).sum() / denom)
    mae = float(np.abs(diff).sum() / denom)
    rmse = float(math.sqrt(mse))

    obs = m.astype(bool)
    if int(obs.sum()) >= 2:
        pearson = float(np.corrcoef(y[obs].astype(np.float64), pred[obs].astype(np.float64))[0, 1])
    else:
        pearson = float("nan")

    return {"mse": mse, "rmse": rmse, "mae": mae, "pearson_flat": pearson}


def per_site_metrics(y: np.ndarray, pred: np.ndarray, m: np.ndarray) -> Dict[str, float]:
    yt = y.astype(np.float64)
    yp = pred.astype(np.float64)
    mm = m.astype(np.float64)

    n = mm.sum(0)
    sum_t = (yt * mm).sum(0)
    sum_p = (yp * mm).sum(0)
    sum_tt = ((yt * yt) * mm).sum(0)
    sum_pp = ((yp * yp) * mm).sum(0)
    sum_tp = ((yt * yp) * mm).sum(0)

    mu_t = np.divide(sum_t, n, out=np.zeros_like(sum_t), where=n >= 2)
    mu_p = np.divide(sum_p, n, out=np.zeros_like(sum_p), where=n >= 2)

    var_t = sum_tt - n * mu_t * mu_t
    var_p = sum_pp - n * mu_p * mu_p
    cov = sum_tp - n * mu_t * mu_p

    denom = np.sqrt(np.maximum(var_t, 0.0) * np.maximum(var_p, 0.0))
    corr = np.full_like(denom, np.nan, dtype=np.float64)

    ok = np.logical_and(n >= 2, denom > 1e-12)
    corr[ok] = cov[ok] / denom[ok]

    valid = np.isfinite(corr)
    median_site_pearson = float(np.median(corr[valid])) if bool(valid.any()) else float("nan")
    mean_site_pearson = float(np.mean(corr[valid])) if bool(valid.any()) else float("nan")

    return {
        "median_site_pearson": median_site_pearson,
        "mean_site_pearson": mean_site_pearson,
        "frac_sites_corr_gt_0.4": float(np.nanmean((corr > 0.4).astype(np.float64))),
        "frac_sites_corr_gt_0.6": float(np.nanmean((corr > 0.6).astype(np.float64))),
    }


def split_holdout(n: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    idx = np.arange(n)
    rng = np.random.RandomState(SEED)
    rng.shuffle(idx)
    n_test = max(1, min(n - 1, int(round(TEST_SIZE * n))))
    return [(idx[n_test:], idx[:n_test])]


def kfold_indices(n: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    idx = np.arange(n)
    rng = np.random.RandomState(SEED)
    rng.shuffle(idx)

    sizes = [n // FOLDS] * FOLDS
    for i in range(n % FOLDS):
        sizes[i] += 1

    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    start = 0
    for sz in sizes:
        te = idx[start : start + sz]
        tr = np.concatenate([idx[:start], idx[start + sz :]])
        splits.append((tr, te))
        start += sz

    return splits


def metric_summary(metric_values: Sequence[float]) -> Dict[str, float | None]:
    vals = np.asarray([float(v) for v in metric_values if np.isfinite(float(v))], dtype=float)
    if vals.size == 0:
        return {"mean": None, "std": None}
    if vals.size == 1:
        return {"mean": round(float(vals[0]), 6), "std": 0.0}
    return {"mean": round(float(vals.mean()), 6), "std": round(float(vals.std(ddof=1)), 6)}


def sample_plot_points(y: np.ndarray, pred: np.ndarray, m: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    obs = m.astype(bool)
    true_vals = y[obs].astype(np.float32, copy=False)
    pred_vals = pred[obs].astype(np.float32, copy=False)

    if true_vals.size <= PLOT_MAX_POINTS_PER_FOLD:
        return true_vals, pred_vals

    rng = np.random.RandomState(seed)
    idx = rng.choice(true_vals.size, size=PLOT_MAX_POINTS_PER_FOLD, replace=False)
    idx.sort()
    return true_vals[idx], pred_vals[idx]


def choose_sites(method: str, train_beta_paths: Sequence[Path], seed: int) -> Tuple[List[str], Dict[str, Any]]:
    if method == "paper":
        return choose_sites_paper(train_beta_paths, seed)
    if method == "hybrid":
        return choose_sites_hybrid(train_beta_paths, seed)
    if method == "vocab":
        return choose_sites_baseline_vocab(train_beta_paths, seed)
    raise ValueError(method)


def aggregate_project_rows(project_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str], Dict[str, List[float]]] = {}
    for row in project_rows:
        key = (str(row["task"]), str(row["model"]))
        if key not in grouped:
            grouped[key] = {}
        for metric_name, metric_value in row["metrics"].items():
            grouped[key].setdefault(metric_name, []).append(float(metric_value))

    results: List[Dict[str, Any]] = []
    for task_name in SITE_SELECTION_METHODS:
        for spec in MODEL_SPECS:
            key = (task_name, spec.name)
            if key not in grouped:
                continue

            metric_out: Dict[str, float | None] = {}
            for metric_name in sorted(grouped[key].keys()):
                summary = metric_summary(grouped[key][metric_name])
                metric_out[f"{metric_name}_mean"] = summary["mean"]
                metric_out[f"{metric_name}_std"] = summary["std"]

            results.append({"task": task_name, "model": spec.name, "results": metric_out})

    return results


def _slugify(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_").lower()
    return slug or "plot"


def _stable_seed_offset(*parts: object) -> int:
    h = hashlib.md5()
    for part in parts:
        h.update(str(part).encode("utf-8"))
        h.update(b"::")
    return int(h.hexdigest()[:8], 16)


def _task_label(task_name: str) -> str:
    mapping = {
        "paper": "Paper-style sites",
        "hybrid": "Hybrid sites",
        "vocab": "CpGPT vocab sites",
    }
    return mapping.get(str(task_name), str(task_name))


def _merge_plot_chunks(chunks: Sequence[Tuple[np.ndarray, np.ndarray]], seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if not chunks:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    true_parts = [c[0] for c in chunks if c[0].size > 0]
    pred_parts = [c[1] for c in chunks if c[1].size > 0]
    if not true_parts or not pred_parts:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    true_vals = np.concatenate(true_parts, axis=0)
    pred_vals = np.concatenate(pred_parts, axis=0)

    if true_vals.size == 0 or pred_vals.size == 0:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    if true_vals.size <= PLOT_MAX_POINTS_PER_MODEL:
        return true_vals.astype(np.float32, copy=False), pred_vals.astype(np.float32, copy=False)

    rng = np.random.RandomState(seed)
    idx = rng.choice(true_vals.size, size=PLOT_MAX_POINTS_PER_MODEL, replace=False)
    idx.sort()
    return true_vals[idx].astype(np.float32, copy=False), pred_vals[idx].astype(np.float32, copy=False)


def _density_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "shared_density_hm_gigapath",
        SCATTER_DENSITY_COLORS,
    )


def _style_scatter_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(BACKGROUND)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXIS_COLOR)
    ax.spines["bottom"].set_color(AXIS_COLOR)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(axis="both", colors=TEXT_COLOR, labelsize=TICK_SIZE)
    ax.grid(True, linewidth=0.8, alpha=0.85, color=GRID_COLOR)


def plot_project_scatter_summary(
    project_name: str,
    task_name: str,
    plot_data: Mapping[str, Tuple[np.ndarray, np.ndarray]],
    out_dir: Path,
) -> None:
    models = [spec for spec in MODEL_SPECS if spec.name in plot_data]
    if not models:
        return

    fig, axes = plt.subplots(1, len(models), figsize=(4.5 * len(models), 4.25), squeeze=False)
    fig.patch.set_facecolor(BACKGROUND)

    for col_idx, spec in enumerate(models):
        ax = axes[0][col_idx]
        true_vals, pred_vals = plot_data.get(spec.name, (np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)))

        if true_vals.size == 0:
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes, color=TEXT_COLOR)
        else:
            ax.hexbin(
                true_vals,
                pred_vals,
                gridsize=PLOT_HEXBIN_GRIDSIZE,
                extent=(0.0, 1.0, 0.0, 1.0),
                mincnt=1,
                bins="log",
                cmap=_density_cmap(),
                linewidths=0.0,
            )

        ax.plot([0.0, 1.0], [0.0, 1.0], linewidth=1.2, color="#7D8FA3", linestyle=(0, (4, 3)), zorder=3)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(spec.name, color=TEXT_COLOR, fontsize=TITLE_SIZE, pad=10)
        ax.set_xlabel("True beta", color=TEXT_COLOR, fontsize=LABEL_SIZE, labelpad=8)
        ax.set_ylabel("Predicted beta" if col_idx == 0 else "", color=TEXT_COLOR, fontsize=LABEL_SIZE, labelpad=10)
        _style_scatter_axes(ax)

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{_slugify(project_name)}_{_slugify(task_name)}_scatter.pdf", dpi=PLOT_DPI, bbox_inches="tight", facecolor=BACKGROUND)
    plt.close(fig)


def _available_projects(index_path: str) -> List[str]:
    seen: List[str] = []
    done = set()
    with _resolve_user_path(index_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            project_id = str(row["project_id"])
            if project_id not in done:
                seen.append(project_id)
                done.add(project_id)
    return seen


def _filter_test_records(records: Sequence[SampleRecord]) -> List[SampleRecord]:
    if TEST_MIN_PERCENT_TUMOR_CELLS is None:
        return list(records)
    return [
        r
        for r in records
        if r.percent_tumor_cells is not None and r.percent_tumor_cells >= float(TEST_MIN_PERCENT_TUMOR_CELLS)
    ]


def run_project(project_name: str) -> Dict[str, Any] | None:
    records = load_records(INDEX_PATH, ROOT_DIR, project_name)
    records = [r for r in records if Path(r.slide_dir).exists() and Path(r.beta_path).exists()]
    if len(records) == 0:
        _LOG.info("Skipping %s because no usable records were found.", project_name)
        return None

    if PROTOCOL == "holdout":
        splits = split_holdout(len(records))
    elif len(records) >= FOLDS:
        splits = kfold_indices(len(records))
    else:
        _LOG.info("Skipping %s because n=%d is smaller than folds=%d.", project_name, len(records), FOLDS)
        return None

    project_rows: List[Dict[str, Any]] = []
    project_plot_chunks: Dict[Tuple[str, str], List[Tuple[np.ndarray, np.ndarray]]] = {}

    for fold_idx, (tr_idx, te_idx) in enumerate(splits, start=1):
        train_records = [records[i] for i in tr_idx.tolist()]
        test_records_full = [records[i] for i in te_idx.tolist()]
        test_records = _filter_test_records(test_records_full)

        if len(test_records) == 0:
            _LOG.info("Skipping %s fold %d because test set is empty after tumor-cell filtering.", project_name, fold_idx)
            continue

        train_beta_paths = [Path(r.beta_path) for r in train_records]

        for task_name in SITE_SELECTION_METHODS:
            sites, _summary = choose_sites(task_name, train_beta_paths, seed=SEED + fold_idx)
            kept_tr, y_tr, m_tr = build_targets(train_records, sites)
            kept_te, y_te, m_te = build_targets(test_records, sites)

            if len(kept_tr) == 0 or len(kept_te) == 0:
                continue

            tr_dirs = [r.slide_dir for r in kept_tr]
            te_dirs = [r.slide_dir for r in kept_te]

            for spec in MODEL_SPECS:
                if spec.init == "clip":
                    if spec.checkpoint_path is None:
                        raise ValueError(f"Model '{spec.name}' is missing checkpoint_path.")
                    if not _resolve_user_path(spec.checkpoint_path).exists():
                        raise FileNotFoundError(spec.checkpoint_path)

                model = BetaPredictor(spec=spec, n_sites=len(sites))
                train_one(
                    model,
                    tr_dirs,
                    y_tr,
                    m_tr,
                    epochs=epochs_for_spec(spec),
                    seed=SEED + fold_idx + (_stable_seed_offset(project_name, task_name, spec.name) % 10007),
                )
                pred = predict(model, te_dirs)
                pred = postprocess_pred(pred, spec)

                metric_values = {**metrics(y_te, pred, m_te), **per_site_metrics(y_te, pred, m_te)}
                plot_true, plot_pred = sample_plot_points(
                    y_te,
                    pred,
                    m_te,
                    seed=SEED + fold_idx + (_stable_seed_offset(task_name, spec.name) % 997),
                )

                project_rows.append({"task": task_name, "model": spec.name, "metrics": metric_values})
                project_plot_chunks.setdefault((task_name, spec.name), []).append((plot_true, plot_pred))

    if not project_rows:
        _LOG.info("Skipping %s because no prediction rows were produced.", project_name)
        return None

    results = aggregate_project_rows(project_rows)
    plot_dir = _resolve_user_path(OUTPUT_PATH).parent / "plots" / "prediction"

    for task_name in SITE_SELECTION_METHODS:
        task_results = [row for row in results if str(row["task"]) == str(task_name)]
        if not task_results:
            continue

        scatter_data = {
            spec.name: _merge_plot_chunks(
                project_plot_chunks.get((task_name, spec.name), []),
                seed=SEED + (_stable_seed_offset(project_name, task_name, spec.name) % 10007),
            )
            for spec in MODEL_SPECS
            if (task_name, spec.name) in project_plot_chunks
        }
        plot_project_scatter_summary(project_name, task_name, scatter_data, plot_dir)

    return {"project": project_name, "results": results}


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    projects = _project_list()
    if projects is None:
        projects = _available_projects(INDEX_PATH)

    project_outputs: List[Dict[str, Any]] = []
    for project_name in projects:
        out = run_project(project_name)
        if out is not None:
            project_outputs.append(out)

    out_path = _resolve_user_path(OUTPUT_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(project_outputs, f, indent=2)

    _LOG.info("Wrote %s", out_path)


if __name__ == "__main__":
    main()
