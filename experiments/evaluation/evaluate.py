from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
from omegaconf import OmegaConf
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, train_test_split
from tqdm.auto import tqdm

from hescape._utils import find_root
from hescape.evaluation import SampleIndex, load_samples

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from utils.cache import CacheIndex, discover_cache
from utils.io import load_vectors
from utils.labels import (
    build_project_map,
    prepare_binary_labels,
    prepare_mortality_labels,
    prepare_multiclass_labels,
    prepare_survival_arrays,
)
from utils.metrics import classification_metrics, harrell_c_index
from utils.models import fit_cox_risk, predict_proba, train_classifier
from utils.tasks import TaskSpec, expand_tasks


def _project_root() -> Path:
    return Path(find_root()).resolve()


def _merge_cfg_dicts(base: Any, extra: Any, *, path: Tuple[str, ...] = ()) -> Any:
    if isinstance(base, Mapping) and isinstance(extra, Mapping):
        out: Dict[str, Any] = dict(base)
        for k, v in extra.items():
            if k in out:
                out[k] = _merge_cfg_dicts(out[k], v, path=path + (str(k),))
            else:
                out[str(k)] = v
        return out

    if isinstance(base, list) and isinstance(extra, list):
        if path and path[-1] in {"filter_sets", "subset_filter_sets"}:
            return list(base) + list(extra)
        return list(extra)

    return extra


def _load_cfg() -> dict:
    OmegaConf.register_new_resolver("project_root", lambda: str(_project_root()))
    cfg_dir = _project_root() / "experiments" / "eval_configs"

    base_path = cfg_dir / "evaluate.yaml"
    # base_path = cfg_dir / "evaluate_mini.yaml"
    base = OmegaConf.to_container(OmegaConf.load(base_path), resolve=True)

    extra_path = cfg_dir / "evaluate_extra.yaml"
    if extra_path.exists():
        extra = OmegaConf.to_container(OmegaConf.load(extra_path), resolve=True)
        base = _merge_cfg_dicts(base, extra)

    if not isinstance(base, Mapping):
        raise ValueError("Merged config must be a mapping at the top level.")

    fs = base.get("filter_sets", None)
    sfs = base.get("subset_filter_sets", None)
    if isinstance(fs, list) and isinstance(sfs, list):
        base = dict(base)
        base["filter_sets"] = list(fs) + list(sfs)
        base.pop("subset_filter_sets", None)

    return dict(base)


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _counts_binary(y: np.ndarray) -> Dict[str, int]:
    c = Counter(np.asarray(y, dtype=int).tolist())
    return {"negative": int(c.get(0, 0)), "positive": int(c.get(1, 0))}


def _counts_multiclass(y: np.ndarray, class_names: List[str]) -> Dict[str, int]:
    c = Counter(np.asarray(y, dtype=int).tolist())
    return {class_names[i]: int(c.get(i, 0)) for i in range(len(class_names))}


def _event_counts(events: np.ndarray) -> Dict[str, int]:
    c = Counter(np.asarray(events, dtype=int).tolist())
    return {"events": int(c.get(1, 0)), "censored": int(c.get(0, 0)), "n": int(events.shape[0])}


def _is_missing(val: object) -> bool:
    if val is None:
        return True
    s = str(val).strip()
    if s == "":
        return True
    if s.lower() in {"none", "null", "nan", "na", "n/a"}:
        return True
    return False


def _as_list(val: Any) -> List[Any]:
    if val is None:
        return []
    if isinstance(val, (list, tuple)):
        return list(val)
    return [val]


def _passes_condition(value: object, cond: Mapping[str, Any]) -> bool:
    missing_policy = str(cond.get("missing", "drop")).strip().lower()
    if _is_missing(value):
        return missing_policy != "drop"

    if "include" in cond and cond.get("include") is not None:
        allowed = {str(x) for x in _as_list(cond.get("include"))}
        if str(value) not in allowed:
            return False

    if "exclude" in cond and cond.get("exclude") is not None:
        banned = {str(x) for x in _as_list(cond.get("exclude"))}
        if str(value) in banned:
            return False

    has_min = cond.get("min") is not None
    has_max = cond.get("max") is not None
    if has_min or has_max:
        try:
            fv = float(value)
        except Exception:
            return missing_policy != "drop"
        if not np.isfinite(fv):
            return missing_policy != "drop"
        if has_min and fv < float(cond["min"]):
            return False
        if has_max and fv > float(cond["max"]):
            return False

    return True


def _apply_subset_filters(
    sample_ids: Sequence[str],
    arrays: Tuple[np.ndarray, ...],
    *,
    index: SampleIndex,
    filters: Sequence[Mapping[str, Any]] | None,
    project_labels: Mapping[str, str | None] | None,
) -> Tuple[List[str], Tuple[np.ndarray, ...]]:
    if not filters:
        return list(sample_ids), arrays

    fields = sorted({str(f["field"]) for f in filters if f.get("field") is not None})
    label_maps = {field: index.labels(field) for field in fields}

    keep_idx: List[int] = []
    for i, sid in enumerate(sample_ids):
        ok = True
        for cond in filters:
            field = cond.get("field", None)
            if field is None:
                continue
            field = str(field)

            projects = cond.get("projects", None)
            if projects is not None and project_labels is not None:
                allowed = {str(p) for p in _as_list(projects)}
                if project_labels.get(sid) not in allowed:
                    continue

            val = label_maps[field].get(sid, None)
            if not _passes_condition(val, cond):
                ok = False
                break

        if ok:
            keep_idx.append(i)

    if len(keep_idx) == len(sample_ids):
        return list(sample_ids), arrays

    idx = np.asarray(keep_idx, dtype=int)
    filtered_ids = [sample_ids[i] for i in keep_idx]
    filtered_arrays = tuple(arr[idx] for arr in arrays)
    return filtered_ids, filtered_arrays


def _filter_ids_to_available_cache(
    sample_ids: Sequence[str],
    arrays: Tuple[np.ndarray, ...],
    *,
    cache_keys: set[str],
) -> Tuple[List[str], Tuple[np.ndarray, ...], int]:
    keep_idx = [i for i, sid in enumerate(sample_ids) if sid in cache_keys]
    idx = np.asarray(keep_idx, dtype=int)
    filtered_ids = [sample_ids[i] for i in keep_idx]
    filtered_arrays = tuple(arr[idx] for arr in arrays)
    missing = int(len(sample_ids) - len(filtered_ids))
    return filtered_ids, filtered_arrays, missing


def _group_labels_for_ids(index: SampleIndex, sample_ids: Sequence[str], group_field: str | None) -> np.ndarray | None:
    if not group_field:
        return None

    groups: List[str] = []
    for sid in sample_ids:
        sample = index.get(str(sid))
        group = sample.get(group_field, default=None)
        if _is_missing(group):
            group = sid
        groups.append(str(group))
    return np.asarray(groups, dtype=object)


def _labels_per_group(y: np.ndarray, groups: np.ndarray, *, num_classes: int) -> np.ndarray:
    group_to_label: Dict[str, int] = {}
    for label, group in zip(np.asarray(y, dtype=int).reshape(-1), groups):
        key = str(group)
        if key in group_to_label and group_to_label[key] != int(label):
            raise ValueError(f"Group {key!r} has mixed labels; grouped CV requires one label per group.")
        group_to_label[key] = int(label)
    return np.bincount(np.fromiter(group_to_label.values(), dtype=int), minlength=int(num_classes))


def _iter_stratified_group_folds(
    y: np.ndarray,
    groups: np.ndarray,
    *,
    folds: int,
    seed: int,
) -> Sequence[Tuple[np.ndarray, np.ndarray]]:
    group_to_label: Dict[str, int] = {}
    for label, group in zip(np.asarray(y, dtype=int).reshape(-1), groups):
        key = str(group)
        if key in group_to_label and group_to_label[key] != int(label):
            raise ValueError(f"Group {key!r} has mixed labels; grouped CV requires one label per group.")
        group_to_label[key] = int(label)

    unique_groups = np.asarray(sorted(group_to_label), dtype=object)
    group_y = np.asarray([group_to_label[str(group)] for group in unique_groups], dtype=int)
    splitter = StratifiedKFold(n_splits=int(folds), shuffle=True, random_state=int(seed))

    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for tr_gidx, te_gidx in splitter.split(unique_groups, group_y):
        tr_groups = {str(unique_groups[i]) for i in tr_gidx}
        te_groups = {str(unique_groups[i]) for i in te_gidx}
        tr_idx = np.asarray([i for i, group in enumerate(groups) if str(group) in tr_groups], dtype=int)
        te_idx = np.asarray([i for i, group in enumerate(groups) if str(group) in te_groups], dtype=int)
        out.append((tr_idx, te_idx))
    return out


def _metric_stats_from_dicts(metric_dicts: Sequence[Mapping[str, Any]]) -> Tuple[Dict[str, float], Dict[str, float]]:
    sums: Dict[str, float] = defaultdict(float)
    sums_sq: Dict[str, float] = defaultdict(float)
    counts: Dict[str, int] = defaultdict(int)

    for md in metric_dicts:
        for k, v in md.items():
            if not isinstance(k, str):
                continue
            if k.startswith("_"):
                continue
            if isinstance(v, (int, float, np.integer, np.floating)):
                fv = float(v)
                if np.isfinite(fv):
                    sums[k] += fv
                    sums_sq[k] += fv * fv
                    counts[k] += 1

    means: Dict[str, float] = {}
    stdevs: Dict[str, float] = {}
    for k in sorted(counts.keys()):
        c = int(counts[k])
        mean = float(sums[k] / c)
        means[k] = mean
        if c <= 1:
            stdevs[k] = 0.0
        else:
            var = max(0.0, (sums_sq[k] - c * mean * mean) / (c - 1))
            stdevs[k] = float(np.sqrt(var))

    return means, stdevs


def _aggregate_metrics(metric_dicts: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    means, _ = _metric_stats_from_dicts(metric_dicts)
    return means


def _round_metric_value(val: Any, *, digits: int = 4) -> Any:
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if np.isfinite(fv):
            return round(fv, int(digits))
        return fv
    return val


def _format_metrics_for_output(
    metrics: Mapping[str, Any],
    *,
    mode: str,
    digits: int = 4,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    keep_confusion = mode == "verbose"

    for key, value in metrics.items():
        if key == "_confusion_matrix":
            if keep_confusion:
                out[key] = value
            continue
        if isinstance(value, (int, float, np.integer, np.floating)):
            out[str(key)] = _round_metric_value(value, digits=digits)

    return out


def _format_model_name(model: Any, embedder: Any) -> str:
    model_s = str(model)
    embedder_s = str(embedder)
    return f"{model_s}: {embedder_s}"


def _format_results_for_output(
    rows: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    digits: int = 4,
) -> List[dict]:
    out: List[dict] = []
    for row in rows:
        metrics = row.get("metrics", None)
        if not isinstance(metrics, Mapping):
            continue

        item = {
            "model": _format_model_name(row.get("model", ""), row.get("embedder", "")),
            "task": str(row.get("task", "")),
            "metrics": _format_metrics_for_output(metrics, mode=mode, digits=digits),
        }

        metrics_stdev = row.get("metrics_stdev", None)
        if isinstance(metrics_stdev, Mapping):
            item["metrics_stdev"] = _format_metrics_for_output(metrics_stdev, mode="default", digits=digits)

        out.append(item)
    return out


def _format_averages_for_output(
    rows: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    digits: int = 4,
    include_project: bool,
) -> List[dict]:
    out: List[dict] = []
    for row in rows:
        metrics = row.get("metrics", None)
        if not isinstance(metrics, Mapping):
            continue
        item = {
            "model": _format_model_name(row.get("model", ""), row.get("embedder", "")),
            "metrics": _format_metrics_for_output(metrics, mode=mode, digits=digits),
        }
        metrics_stdev = row.get("metrics_stdev", None)
        if isinstance(metrics_stdev, Mapping):
            item["metrics_stdev"] = _format_metrics_for_output(metrics_stdev, mode="default", digits=digits)
        if include_project:
            item["project"] = row.get("project", None)
        out.append(item)
    return out


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate cached slide embeddings on downstream tasks.")
    parser.add_argument(
        "--only-project",
        action="append",
        default=[],
        help="Run only tasks for this project. Can be passed more than once.",
    )
    parser.add_argument("--cptac-only", action="store_true", help="Shortcut for --only-project CPTAC-GBM.")
    parser.add_argument(
        "--merge-existing",
        action="store_true",
        help="Merge newly computed rows into existing output JSON files, replacing rows for --only-project projects.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override protocol.seed for this run.")
    return parser.parse_args()


def _formatted_project_from_task(task_name: str) -> str:
    return str(task_name).split("__", 1)[0]


def _formatted_row_matches_projects(row: Mapping[str, Any], projects: set[str]) -> bool:
    task_name = str(row.get("task", ""))
    return any(task_name == project or task_name.startswith(f"{project}_") or task_name.startswith(f"{project}__") for project in projects)


def _merge_formatted_results(
    existing_rows: Sequence[Mapping[str, Any]],
    new_rows: Sequence[Mapping[str, Any]],
    *,
    projects: set[str],
) -> List[dict]:
    kept = [dict(row) for row in existing_rows if not _formatted_row_matches_projects(row, projects)]
    return kept + [dict(row) for row in new_rows]


def _compute_formatted_averages(rows: Sequence[Mapping[str, Any]], *, include_project: bool) -> List[dict]:
    stats: Dict[Tuple[str, str | None], Dict[str, Any]] = {}
    for row in rows:
        model = str(row.get("model", ""))
        project = _formatted_project_from_task(str(row.get("task", ""))) if include_project else None
        key = (model, project)
        if key not in stats:
            stats[key] = {
                "sum": defaultdict(float),
                "count": defaultdict(int),
                "std_sum": defaultdict(float),
                "std_count": defaultdict(int),
            }

        metrics = row.get("metrics", {}) or {}
        if isinstance(metrics, Mapping):
            for metric, value in metrics.items():
                if isinstance(value, (int, float, np.integer, np.floating)):
                    fv = float(value)
                    if np.isfinite(fv):
                        stats[key]["sum"][str(metric)] += fv
                        stats[key]["count"][str(metric)] += 1

        metrics_stdev = row.get("metrics_stdev", {}) or {}
        if isinstance(metrics_stdev, Mapping):
            for metric, value in metrics_stdev.items():
                if isinstance(value, (int, float, np.integer, np.floating)):
                    fv = float(value)
                    if np.isfinite(fv):
                        stats[key]["std_sum"][str(metric)] += fv
                        stats[key]["std_count"][str(metric)] += 1

    out: List[dict] = []
    for (model, project), values in sorted(stats.items()):
        metrics = {
            metric: _round_metric_value(values["sum"][metric] / values["count"][metric])
            for metric in sorted(values["count"])
            if int(values["count"][metric]) > 0
        }
        metrics_stdev = {
            metric: _round_metric_value(values["std_sum"][metric] / values["std_count"][metric])
            for metric in sorted(values["std_count"])
            if int(values["std_count"][metric]) > 0
        }
        item: Dict[str, Any] = {"model": model, "metrics": metrics}
        if metrics_stdev:
            item["metrics_stdev"] = metrics_stdev
        if include_project:
            item["project"] = project
        out.append(item)
    return out


def _merge_task_summaries(
    existing_tasks: Sequence[Mapping[str, Any]],
    new_tasks: Sequence[Mapping[str, Any]],
    *,
    projects: set[str],
) -> List[dict]:
    kept = [dict(row) for row in existing_tasks if not _formatted_row_matches_projects(row, projects)]
    return kept + [dict(row) for row in new_tasks]


def _split_holdout_indices(
    n: int,
    *,
    y: np.ndarray | None,
    groups: np.ndarray | None = None,
    test_size: float,
    seed: int,
    stratify: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.arange(int(n), dtype=int)
    if groups is not None:
        groups = np.asarray(groups)
        unique_groups = np.asarray(sorted(set(str(g) for g in groups)), dtype=object)
        if unique_groups.shape[0] == int(n):
            groups = None
        else:
            group_labels = None
            if stratify and y is not None:
                group_to_label: Dict[str, int] = {}
                for label, group in zip(np.asarray(y, dtype=int).reshape(-1), groups):
                    key = str(group)
                    if key in group_to_label and group_to_label[key] != int(label):
                        raise ValueError(f"Group {key!r} has mixed labels; grouped holdout requires one label per group.")
                    group_to_label[key] = int(label)
                group_labels = np.asarray([group_to_label[str(g)] for g in unique_groups], dtype=int)

            tr_groups, te_groups = train_test_split(
                unique_groups,
                test_size=float(test_size),
                random_state=int(seed),
                shuffle=True,
                stratify=group_labels,
            )
            tr_set = {str(g) for g in tr_groups}
            te_set = {str(g) for g in te_groups}
            tr = np.asarray([i for i, group in enumerate(groups) if str(group) in tr_set], dtype=int)
            te = np.asarray([i for i, group in enumerate(groups) if str(group) in te_set], dtype=int)
            return tr, te

    strat = y if (stratify and y is not None) else None
    tr, te = train_test_split(
        idx,
        test_size=float(test_size),
        random_state=int(seed),
        shuffle=True,
        stratify=strat,
    )
    return np.asarray(tr, dtype=int), np.asarray(te, dtype=int)


def _protocol_cfg(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    p = cfg.get("protocol", {}) or {}
    if not isinstance(p, Mapping):
        return {}
    return dict(p)


def _classifier_cfg(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    c = cfg.get("classifier", {}) or {}
    if not isinstance(c, Mapping):
        return {}
    return dict(c)


def _output_cfg(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    c = cfg.get("output", {}) or {}
    if not isinstance(c, Mapping):
        return {}
    return dict(c)


def _output_mode(cfg: Mapping[str, Any]) -> str:
    out_cfg = _output_cfg(cfg)
    mode = str(out_cfg.get("mode", "default")).strip().lower()
    if mode not in {"default", "verbose"}:
        raise ValueError(f"Unsupported output.mode={mode!r}. Expected 'default' or 'verbose'.")
    return mode


def _output_file(cfg: Mapping[str, Any], key: str, default_name: str) -> str:
    out_cfg = _output_cfg(cfg)
    value = str(out_cfg.get(key, default_name)).strip()
    if not value:
        raise ValueError(f"output.{key} must not be empty.")
    return value


def _cohort_controls_cfg(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    c = cfg.get("cohort_controls", {}) or {}
    if not isinstance(c, Mapping):
        return {}
    return dict(c)


def _filter_set_applies_to_project(
    filters: Sequence[Mapping[str, Any]] | None,
    *,
    project: str | None,
) -> bool:
    scope = _filter_set_project_scope(filters)
    if project is None:
        return True
    if scope is None:
        return True
    return str(project) in scope


def _include_unfiltered_for_project(
    cfg: Mapping[str, Any],
    *,
    project: str | None,
    has_project_filters: bool,
) -> bool:
    if not has_project_filters:
        return True

    cohort_cfg = _cohort_controls_cfg(cfg)
    default_include = bool(cohort_cfg.get("default_include_unfiltered", True))
    by_project = cohort_cfg.get("include_unfiltered_by_project", {}) or {}
    if not isinstance(by_project, Mapping):
        by_project = {}

    if project is None:
        return default_include

    if str(project) in by_project:
        return bool(by_project[str(project)])

    return default_include


def _default_metrics(cfg: Mapping[str, Any]) -> Dict[str, List[str]]:
    defaults = cfg.get("metrics", {}) or {}
    if not isinstance(defaults, Mapping):
        defaults = {}

    cls = list(defaults.get("classification", ["auroc_macro", "auprc_macro", "f1_macro"]))
    if "auprc_macro" not in cls:
        cls.append("auprc_macro")

    surv = list(defaults.get("survival", ["c_index"]))

    return {"classification": cls, "survival": surv}


def _protocol_seeds(protocol: Mapping[str, Any]) -> List[int]:
    seeds_cfg = protocol.get("seeds", None)
    if seeds_cfg is None:
        return [int(protocol.get("seed", 42))]
    if isinstance(seeds_cfg, (list, tuple)):
        seeds = [int(seed) for seed in seeds_cfg]
    else:
        seeds = [int(seeds_cfg)]
    if not seeds:
        raise ValueError("protocol.seeds must contain at least one seed.")
    return seeds


def _train_seed(clf_seed: Any, split_seed: int, fold: int = 0) -> int:
    base = int(split_seed) if clf_seed is None else int(clf_seed)
    return base * 1000 + int(fold)


def _evaluate_classification(
    x: np.ndarray,
    y: np.ndarray,
    *,
    num_classes: int,
    class_names: List[str],
    protocol: Mapping[str, Any],
    clf_cfg: Mapping[str, Any],
    metric_list: Sequence[str],
    progress_prefix: str,
    groups: np.ndarray | None = None,
) -> Dict[str, Any]:
    ptype = str(protocol.get("type", "cv")).strip().lower()
    seeds = _protocol_seeds(protocol)
    folds = int(protocol.get("folds", 5))
    test_size = float(protocol.get("test_size", 0.2))

    clf_type: str = str(clf_cfg.get("type", "logreg"))
    device: str = str(clf_cfg.get("device", "cpu"))
    hidden_dim: int = int(clf_cfg.get("hidden_dim", 256))
    epochs: int = int(clf_cfg.get("epochs", 50))
    batch_size: int = int(clf_cfg.get("batch_size", 64))
    lr: float = float(clf_cfg.get("lr", 3e-4))
    weight_decay: float = float(clf_cfg.get("weight_decay", 0.0))
    clf_seed = clf_cfg.get("seed", None)
    show_progress: bool = bool(clf_cfg.get("show_progress", False))

    y = np.asarray(y, dtype=np.int64).reshape(-1)
    x = np.asarray(x)
    groups = None if groups is None else np.asarray(groups)
    if groups is not None and len(set(str(g) for g in groups)) == int(x.shape[0]):
        groups = None
    n = int(x.shape[0])

    if ptype in {"holdout", "split"}:
        split_metrics: List[dict] = []
        sample_counts: List[dict] = []
        for seed in seeds:
            tr_idx, te_idx = _split_holdout_indices(n, y=y, groups=groups, test_size=test_size, seed=seed, stratify=True)

            x_tr = x[tr_idx]
            y_tr = y[tr_idx]
            x_te = x[te_idx]
            y_te = y[te_idx]

            if np.unique(y_tr).size < 2 or np.unique(y_te).size < 2:
                raise ValueError(f"Holdout split for seed {seed} produced a degenerate train/test label distribution.")

            model = train_classifier(
                x_tr,
                y_tr,
                num_classes=num_classes,
                clf_type=clf_type,
                device=device,
                hidden_dim=hidden_dim,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                seed=_train_seed(clf_seed, seed),
                show_progress=show_progress,
                progress_desc=f"{progress_prefix} [holdout seed {seed}]",
            )
            proba = predict_proba(model, x_te, num_classes=num_classes, device=device)
            split_metrics.append(classification_metrics(y_te, proba, class_names, metric_list))
            sample_counts.append({"train": int(x_tr.shape[0]), "test": int(x_te.shape[0])})

        metrics, metrics_stdev = _metric_stats_from_dicts(split_metrics)

        return {
            "protocol": "holdout",
            "samples": {
                "total": int(n),
                "seeds": seeds,
                "num_splits": int(len(split_metrics)),
                "per_seed": sample_counts,
            },
            "metrics": metrics,
            "metrics_stdev": metrics_stdev,
        }

    if ptype in {"cv", "kfold", "crossval"}:
        if n < folds:
            raise ValueError(f"Not enough samples for {folds}-fold CV (n={n}).")

        counts = np.bincount(y.astype(int), minlength=int(num_classes))
        if int(counts.min()) < int(folds):
            raise ValueError(
                f"Not enough samples per class for {folds}-fold stratified CV. "
                f"Counts={counts.tolist()}."
            )

        if groups is not None:
            group_counts = _labels_per_group(y, groups, num_classes=int(num_classes))
            if int(group_counts.min()) < int(folds):
                raise ValueError(
                    f"Not enough groups per class for {folds}-fold stratified grouped CV. "
                    f"Group counts={group_counts.tolist()}."
                )
        samples_meta = {
            "total": int(n),
            "folds": int(folds),
            "seeds": seeds,
            "num_splits": int(len(seeds) * folds),
        }
        if groups is not None:
            samples_meta["groups"] = int(len(set(str(g) for g in groups)))
        fold_metrics: List[dict] = []

        for seed in seeds:
            if groups is None:
                splitter = StratifiedKFold(n_splits=int(folds), shuffle=True, random_state=int(seed))
                split_iter = splitter.split(x, y)
            else:
                split_iter = _iter_stratified_group_folds(y, groups, folds=int(folds), seed=int(seed))

            for fold, (tr_idx, te_idx) in enumerate(split_iter, start=1):
                x_tr = x[tr_idx]
                y_tr = y[tr_idx]
                x_te = x[te_idx]
                y_te = y[te_idx]

                if np.unique(y_tr).size < 2 or np.unique(y_te).size < 2:
                    raise ValueError(f"CV split {fold} for seed {seed} produced a degenerate train/test label distribution.")

                model = train_classifier(
                    x_tr,
                    y_tr,
                    num_classes=num_classes,
                    clf_type=clf_type,
                    device=device,
                    hidden_dim=hidden_dim,
                    epochs=epochs,
                    batch_size=batch_size,
                    lr=lr,
                    weight_decay=weight_decay,
                    seed=_train_seed(clf_seed, seed, fold),
                    show_progress=show_progress,
                    progress_desc=f"{progress_prefix} [seed {seed} cv {fold}/{folds}]",
                )
                proba = predict_proba(model, x_te, num_classes=num_classes, device=device)
                m = classification_metrics(y_te, proba, class_names, metric_list)
                fold_metrics.append(m)

        mean_metrics, stdev_metrics = _metric_stats_from_dicts(fold_metrics)
        return {
            "protocol": "cv",
            "samples": samples_meta,
            "metrics": mean_metrics,
            "metrics_stdev": stdev_metrics,
        }

    raise ValueError(f"Unsupported protocol.type={ptype!r} (expected 'cv' or 'holdout').")


def _evaluate_survival(
    x: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    *,
    protocol: Mapping[str, Any],
    clf_cfg: Mapping[str, Any],
    metric_list: Sequence[str],
    progress_prefix: str,
    groups: np.ndarray | None = None,
) -> Dict[str, Any]:
    ptype = str(protocol.get("type", "cv")).strip().lower()
    seeds = _protocol_seeds(protocol)
    folds = int(protocol.get("folds", 5))
    test_size = float(protocol.get("test_size", 0.2))
    device: str = str(clf_cfg.get("device", "cpu"))

    x = np.asarray(x)
    times = np.asarray(times, dtype=float).reshape(-1)
    events = np.asarray(events, dtype=np.int64).reshape(-1)
    groups = None if groups is None else np.asarray(groups)
    if groups is not None and len(set(str(g) for g in groups)) == int(x.shape[0]):
        groups = None
    n = int(x.shape[0])

    def _score(
        x_tr: np.ndarray,
        t_tr: np.ndarray,
        e_tr: np.ndarray,
        x_te: np.ndarray,
        t_te: np.ndarray,
        e_te: np.ndarray,
    ) -> Dict[str, float]:
        risk = fit_cox_risk(x_tr, t_tr, e_tr, x_te, device=device)
        out: Dict[str, float] = {}
        if "c_index" in metric_list:
            out["c_index"] = float(harrell_c_index(t_te, e_te, risk))
        return out

    if ptype in {"holdout", "split"}:
        split_metrics: List[dict] = []
        sample_counts: List[dict] = []
        for seed in seeds:
            tr_idx, te_idx = _split_holdout_indices(n, y=None, groups=groups, test_size=test_size, seed=seed, stratify=False)
            x_tr = x[tr_idx]
            t_tr = times[tr_idx]
            e_tr = events[tr_idx]
            x_te = x[te_idx]
            t_te = times[te_idx]
            e_te = events[te_idx]

            split_metrics.append(_score(x_tr, t_tr, e_tr, x_te, t_te, e_te))
            sample_counts.append({"train": int(x_tr.shape[0]), "test": int(x_te.shape[0])})

        metrics, metrics_stdev = _metric_stats_from_dicts(split_metrics)
        return {
            "protocol": "holdout",
            "samples": {
                "total": int(n),
                "seeds": seeds,
                "num_splits": int(len(split_metrics)),
                "per_seed": sample_counts,
            },
            "metrics": metrics,
            "metrics_stdev": metrics_stdev,
        }

    if ptype in {"cv", "kfold", "crossval"}:
        if n < folds:
            raise ValueError(f"Not enough samples for {folds}-fold CV (n={n}).")

        if groups is not None:
            group_count = int(len(set(str(g) for g in groups)))
            if group_count < int(folds):
                raise ValueError(f"Not enough groups for {folds}-fold grouped CV (groups={group_count}).")
        samples_meta = {
            "total": int(n),
            "folds": int(folds),
            "seeds": seeds,
            "num_splits": int(len(seeds) * folds),
        }
        if groups is not None:
            samples_meta["groups"] = int(len(set(str(g) for g in groups)))
        fold_metrics: List[dict] = []

        for seed in seeds:
            if groups is None:
                splitter = KFold(n_splits=int(folds), shuffle=True, random_state=int(seed))
                split_iter = splitter.split(x)
            else:
                splitter = GroupKFold(n_splits=int(folds))
                split_iter = splitter.split(x, groups=groups)

            for _fold, (tr_idx, te_idx) in enumerate(split_iter, start=1):
                x_tr = x[tr_idx]
                t_tr = times[tr_idx]
                e_tr = events[tr_idx]
                x_te = x[te_idx]
                t_te = times[te_idx]
                e_te = events[te_idx]

                m = _score(x_tr, t_tr, e_tr, x_te, t_te, e_te)
                fold_metrics.append(m)

        mean_metrics, stdev_metrics = _metric_stats_from_dicts(fold_metrics)
        return {
            "protocol": "cv",
            "samples": samples_meta,
            "metrics": mean_metrics,
            "metrics_stdev": stdev_metrics,
        }

    raise ValueError(f"Unsupported protocol.type={ptype!r} (expected 'cv' or 'holdout').")


def _compute_result_averages(results: Sequence[dict]) -> List[dict]:
    stats: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for row in results:
        model = row.get("model", None)
        embedder = row.get("embedder", None)
        metrics = row.get("metrics", None)
        metrics_stdev = row.get("metrics_stdev", None)
        if model is None or embedder is None or not isinstance(metrics, dict):
            continue

        key = (str(model), str(embedder))
        if key not in stats:
            stats[key] = {
                "sum": defaultdict(float),
                "count": defaultdict(int),
                "std_sum": defaultdict(float),
                "std_count": defaultdict(int),
                "n_results": 0,
            }

        stats[key]["n_results"] += 1

        for k, v in metrics.items():
            if isinstance(k, str) and k.startswith("_"):
                continue
            if isinstance(v, (int, float, np.integer, np.floating)):
                fv = float(v)
                if np.isfinite(fv):
                    stats[key]["sum"][str(k)] += fv
                    stats[key]["count"][str(k)] += 1

        if isinstance(metrics_stdev, Mapping):
            for k, v in metrics_stdev.items():
                if isinstance(k, str) and k.startswith("_"):
                    continue
                if isinstance(v, (int, float, np.integer, np.floating)):
                    fv = float(v)
                    if np.isfinite(fv):
                        stats[key]["std_sum"][str(k)] += fv
                        stats[key]["std_count"][str(k)] += 1

    out: List[dict] = []
    for (model, embedder) in sorted(stats.keys()):
        sums: Dict[str, float] = stats[(model, embedder)]["sum"]
        counts: Dict[str, int] = stats[(model, embedder)]["count"]
        std_sums: Dict[str, float] = stats[(model, embedder)]["std_sum"]
        std_counts: Dict[str, int] = stats[(model, embedder)]["std_count"]
        n_results: int = int(stats[(model, embedder)]["n_results"])

        metric_names = sorted([k for k, c in counts.items() if int(c) > 0])
        avg_metrics = {k: float(sums[k] / counts[k]) for k in metric_names}
        metric_counts = {k: int(counts[k]) for k in metric_names}

        metric_std_names = sorted([k for k, c in std_counts.items() if int(c) > 0])
        avg_metrics_stdev = {k: float(std_sums[k] / std_counts[k]) for k in metric_std_names}

        out.append(
            {
                "model": model,
                "embedder": embedder,
                "n_results": n_results,
                "metrics": avg_metrics,
                "metrics_stdev": avg_metrics_stdev,
                "metric_counts": metric_counts,
            }
        )

    return out


def _compute_project_averages(results: Sequence[dict]) -> List[dict]:
    stats: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    for row in results:
        project = row.get("project", None)
        if project is None:
            continue

        model = row.get("model", None)
        embedder = row.get("embedder", None)
        metrics = row.get("metrics", None)
        metrics_stdev = row.get("metrics_stdev", None)
        if model is None or embedder is None or not isinstance(metrics, dict):
            continue

        key = (str(model), str(embedder), str(project))
        if key not in stats:
            stats[key] = {
                "sum": defaultdict(float),
                "count": defaultdict(int),
                "std_sum": defaultdict(float),
                "std_count": defaultdict(int),
                "n_results": 0,
            }

        stats[key]["n_results"] += 1

        for k, v in metrics.items():
            if isinstance(k, str) and k.startswith("_"):
                continue
            if isinstance(v, (int, float, np.integer, np.floating)):
                fv = float(v)
                if np.isfinite(fv):
                    stats[key]["sum"][str(k)] += fv
                    stats[key]["count"][str(k)] += 1

        if isinstance(metrics_stdev, Mapping):
            for k, v in metrics_stdev.items():
                if isinstance(k, str) and k.startswith("_"):
                    continue
                if isinstance(v, (int, float, np.integer, np.floating)):
                    fv = float(v)
                    if np.isfinite(fv):
                        stats[key]["std_sum"][str(k)] += fv
                        stats[key]["std_count"][str(k)] += 1

    out: List[dict] = []
    for (model, embedder, project) in sorted(stats.keys()):
        sums: Dict[str, float] = stats[(model, embedder, project)]["sum"]
        counts: Dict[str, int] = stats[(model, embedder, project)]["count"]
        std_sums: Dict[str, float] = stats[(model, embedder, project)]["std_sum"]
        std_counts: Dict[str, int] = stats[(model, embedder, project)]["std_count"]
        n_results: int = int(stats[(model, embedder, project)]["n_results"])

        metric_names = sorted([k for k, c in counts.items() if int(c) > 0])
        avg_metrics = {k: float(sums[k] / counts[k]) for k in metric_names}
        metric_counts = {k: int(counts[k]) for k in metric_names}

        metric_std_names = sorted([k for k, c in std_counts.items() if int(c) > 0])
        avg_metrics_stdev = {k: float(std_sums[k] / std_counts[k]) for k in metric_std_names}

        out.append(
            {
                "model": model,
                "embedder": embedder,
                "project": project,
                "n_results": n_results,
                "metrics": avg_metrics,
                "metrics_stdev": avg_metrics_stdev,
                "metric_counts": metric_counts,
            }
        )

    return out


def _base_model_name(model_name: str) -> str:
    s = str(model_name)
    if "_epoch_" in s:
        return s.rsplit("_epoch_", 1)[0]
    return s


def _mean_metric_for_model(results: Sequence[dict], *, model_name: str, metric_key: str) -> float:
    vals: List[float] = []
    for row in results:
        if str(row.get("model", "")) != str(model_name):
            continue
        metrics = row.get("metrics", None)
        if not isinstance(metrics, dict):
            continue
        v = metrics.get(metric_key, None)
        if isinstance(v, (int, float, np.integer, np.floating)):
            fv = float(v)
            if np.isfinite(fv):
                vals.append(fv)
    if not vals:
        return float("nan")
    return float(np.mean(np.asarray(vals, dtype=float)))


def _select_best_epoch_per_base(results: Sequence[dict], *, metric_key: str) -> Dict[str, str]:
    base_to_models: Dict[str, List[str]] = defaultdict(list)

    for row in results:
        m = row.get("model", None)
        if m is None:
            continue
        name = str(m)
        base_to_models[_base_model_name(name)].append(name)

    for base in list(base_to_models.keys()):
        base_to_models[base] = sorted(set(base_to_models[base]))

    best: Dict[str, str] = {}

    for base, models in sorted(base_to_models.items()):
        scored: List[Tuple[str, float]] = []
        for m in models:
            s = _mean_metric_for_model(results, model_name=m, metric_key=metric_key)
            scored.append((m, s))

        finite = [(m, s) for (m, s) in scored if np.isfinite(float(s))]
        if finite:
            finite.sort(key=lambda t: float(t[1]), reverse=True)
            best[base] = finite[0][0]
            continue

        last = [m for m in models if m.endswith("_epoch_last")]
        best[base] = sorted(last)[0] if last else models[0]

    return best


def _filter_results_to_best_epochs(results: Sequence[dict], best_epoch_by_base: Mapping[str, str]) -> List[dict]:
    out: List[dict] = []
    for row in results:
        m = row.get("model", None)
        if m is None:
            continue
        name = str(m)
        base = _base_model_name(name)
        if best_epoch_by_base.get(base) == name:
            out.append(row)
    return out


def _load_single_index(cfg: Mapping[str, Any]) -> Tuple[SampleIndex, str | None, Mapping[str, str | None] | None]:
    ds_cfg = cfg.get("dataset", {}) or {}
    if not isinstance(ds_cfg, Mapping):
        raise ValueError("dataset config must be a mapping.")

    index_path = ds_cfg.get("index_path")
    root_dir = ds_cfg.get("root_dir")
    if index_path is None or root_dir is None:
        raise ValueError("dataset.index_path and dataset.root_dir must be set.")

    tcga_cfg = ds_cfg.get("tcga") or {}
    project_field: str | None = tcga_cfg.get("field") if isinstance(tcga_cfg, Mapping) else None

    index: SampleIndex = load_samples(
        index_path=str(index_path),
        root_dir=str(root_dir),
        cpgpt_vocab_path=ds_cfg.get("cpgpt_vocab_path"),
        processed_beta_dir=ds_cfg.get("processed_beta_dir"),
        dropna=bool(ds_cfg.get("dropna", True)),
        require_dnameth=False,
    )

    project_labels = build_project_map(index, project_field) if project_field else None
    return index, project_field, project_labels


def _task_name_for(project_tag: str, task: TaskSpec) -> str:
    if task.type == "mortality":
        hz = int(task.horizon_days) if task.horizon_days is not None else -1
        return f"{project_tag}__mortality_{hz}d__{task.time_field}__{task.event_field}"
    if task.label_field is not None:
        return f"{project_tag}__{task.label_field}"
    if task.time_field is not None and task.event_field is not None:
        return f"{project_tag}__{task.time_field}__{task.event_field}"
    return f"{project_tag}__{task.group}"


def _normalize_filter_sets(cfg: Mapping[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    raw = cfg.get("filter_sets", None)
    if raw is None:
        raw = cfg.get("subset_filter_sets", None)

    if isinstance(raw, list):
        for i, item in enumerate(raw):
            if not isinstance(item, Mapping):
                raise ValueError("filter_sets entries must be mappings.")
            name = item.get("name", None)
            if name is None:
                name = f"filtered_{i}"
            filters = item.get("filters", item.get("subset_filters", item.get("conditions", [])))
            if filters is None:
                filters = []
            if not isinstance(filters, list):
                raise ValueError(f"filter_sets[{i}].filters must be a list.")
            out.append({"name": str(name), "filters": filters})
        return out

    subset_filters = cfg.get("subset_filters", []) or []
    if isinstance(subset_filters, list) and subset_filters:
        out.append({"name": "filtered_0", "filters": subset_filters})

    return out


def _filter_set_project_scope(filters: Sequence[Mapping[str, Any]] | None) -> set[str] | None:
    if not filters:
        return set()

    union: set[str] = set()
    for cond in filters:
        if not isinstance(cond, Mapping):
            continue
        if "projects" not in cond or cond.get("projects") is None:
            return None
        union |= {str(x) for x in _as_list(cond.get("projects"))}
    return union


def _collect_filter_summaries(
    *,
    index: SampleIndex,
    filter_sets: Sequence[Mapping[str, Any]],
    project_labels: Mapping[str, str | None] | None,
) -> List[dict]:
    if project_labels is None:
        return []

    known_projects = sorted({str(p) for p in project_labels.values() if p is not None})
    out: List[dict] = []
    seen: set[Tuple[str, str]] = set()

    for fs in filter_sets:
        name = str(fs.get("name", "filtered"))
        filters = fs.get("filters", []) or []
        scope = _filter_set_project_scope(filters)

        if scope is None:
            projects = known_projects
        else:
            projects = sorted(str(p) for p in scope if p is not None)

        for project in projects:
            key = (name, project)
            if key in seen:
                continue
            seen.add(key)

            base_ids = [sid for sid, proj in project_labels.items() if proj == project]
            if not base_ids:
                continue

            dummy = (np.arange(len(base_ids), dtype=int),)
            filtered_ids, _ = _apply_subset_filters(
                base_ids,
                dummy,
                index=index,
                filters=filters,
                project_labels=project_labels,
            )

            before_n = int(len(base_ids))
            after_n = int(len(filtered_ids))
            pct = 100.0 * after_n / max(1, before_n)

            out.append(
                {
                    "filter": name,
                    "project": project,
                    "retained": f"{after_n}/{before_n} ({pct:.1f}%)",
                }
            )

    return out


def _compact_task_summary(
    *,
    task_name: str,
    task_type: str,
    class_names: Sequence[str],
    y: np.ndarray,
) -> Dict[str, Any] | None:
    if task_type not in {"binary", "multiclass", "mortality"}:
        return None

    if len(class_names) == 2:
        counts = _counts_binary(y)
        return {
            "task": task_name,
            "negative": counts["negative"],
            "positive": counts["positive"],
        }

    counts = _counts_multiclass(y, list(class_names))
    row: Dict[str, Any] = {"task": task_name}
    row.update(counts)
    return row


def main() -> None:
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    cfg = _load_cfg()
    if args.seed is not None:
        protocol_cfg = dict(cfg.get("protocol", {}) or {})
        protocol_cfg["seed"] = int(args.seed)
        protocol_cfg["seeds"] = [int(args.seed)]
        cfg["protocol"] = protocol_cfg
        classifier_cfg = dict(cfg.get("classifier", {}) or {})
        classifier_cfg["seed"] = int(args.seed)
        cfg["classifier"] = classifier_cfg

    only_projects = {str(project) for project in args.only_project}
    if args.cptac_only:
        only_projects.add("CPTAC-GBM")
    if args.merge_existing and not only_projects:
        raise ValueError("--merge-existing requires --only-project or --cptac-only.")

    cache_dir = Path(cfg["cache"]["dir"]).resolve()
    out_dir = Path(cfg["output"]["dir"]).resolve()
    output_mode = _output_mode(cfg)

    protocol = _protocol_cfg(cfg)
    group_field = protocol.get("group_field", "case_submitter_id")
    clf_cfg = _classifier_cfg(cfg)
    defaults = _default_metrics(cfg)

    filter_sets = _normalize_filter_sets(cfg)
    for fs in filter_sets:
        if not isinstance(fs.get("filters", []), list):
            raise ValueError("Each filter_set must contain a list under 'filters'.")

    logging.info("Loading dataset index...")
    index, project_field, project_labels = _load_single_index(cfg)
    logging.info("Loaded %d samples", len(index))
    if project_field:
        logging.info("Project filtering enabled using field '%s'.", project_field)

    filter_summaries = _collect_filter_summaries(
        index=index,
        filter_sets=filter_sets,
        project_labels=project_labels if project_field else None,
    )

    logging.info("Scanning embedding cache under %s", cache_dir)
    cache_index: CacheIndex = discover_cache(cache_dir)
    logging.info(
        "Discovered %d model(s): %s",
        len(cache_index.model_embedders),
        ", ".join(sorted(cache_index.model_embedders.keys())),
    )

    cache_keys: Dict[Tuple[str, str], set[str]] = {}
    for (model_name, embedder), cache_map in cache_index.manifests.items():
        cache_keys[(model_name, embedder)] = set(map(str, cache_map.keys()))

    model_pairs: List[Tuple[str, str]] = []
    for model_name, embedders in cache_index.model_embedders.items():
        for embedder in embedders:
            model_pairs.append((model_name, embedder))

    tasks_cfg = cfg.get("tasks", {}) or {}
    if not isinstance(tasks_cfg, Mapping):
        raise ValueError("cfg.tasks must be a mapping.")
    tasks: List[TaskSpec] = expand_tasks(tasks_cfg)
    if only_projects:
        tasks = [task for task in tasks if task.project in only_projects]
        logging.info("Restricting evaluation to project(s): %s", ", ".join(sorted(only_projects)))

    results_all: List[dict] = []
    task_summaries: List[dict] = []

    pbar = tqdm(desc="Evaluating", unit="probe", leave=True)

    try:
        for task in tasks:
            allowed_projects = [task.project] if (project_field and task.project) else None

            base_ids: List[str]
            base_arrays: Tuple[np.ndarray, ...]
            base_meta: Dict[str, Any] = {}

            try:
                if task.type == "binary":
                    assert task.label_field is not None
                    assert task.positive_label is not None and task.negative_label is not None
                    ids, y = prepare_binary_labels(
                        index,
                        task.label_field,
                        task.positive_label,
                        task.negative_label,
                        project_labels=project_labels if project_field else None,
                        allowed_projects=allowed_projects,
                    )
                    base_ids, base_arrays = ids, (y,)
                    base_meta = {
                        "num_classes": 2,
                        "class_names": [task.negative_label, task.positive_label],
                        "metric_list": task.metrics if task.metrics is not None else defaults["classification"],
                    }

                elif task.type == "multiclass":
                    assert task.label_field is not None
                    ids, y, class_names = prepare_multiclass_labels(
                        index,
                        task.label_field,
                        task.classes,
                        project_labels=project_labels if project_field else None,
                        allowed_projects=allowed_projects,
                    )
                    base_ids, base_arrays = ids, (y,)
                    base_meta = {
                        "num_classes": int(len(class_names)),
                        "class_names": list(class_names),
                        "metric_list": task.metrics if task.metrics is not None else defaults["classification"],
                    }

                elif task.type == "survival":
                    assert task.time_field is not None and task.event_field is not None
                    ids, t, e = prepare_survival_arrays(
                        index,
                        task.time_field,
                        task.event_field,
                        time_fallback_fields=task.time_fallback_fields,
                        vital_status_field=task.vital_status_field,
                        project_labels=project_labels if project_field else None,
                        allowed_projects=allowed_projects,
                    )
                    base_ids, base_arrays = ids, (t, e)
                    base_meta = {
                        "metric_list": task.metrics if task.metrics is not None else defaults["survival"],
                    }

                elif task.type == "mortality":
                    assert task.time_field is not None and task.event_field is not None
                    assert task.horizon_days is not None
                    ids, y, mort_meta = prepare_mortality_labels(
                        index,
                        task.time_field,
                        task.event_field,
                        horizon_days=float(task.horizon_days),
                        time_fallback_fields=task.time_fallback_fields,
                        vital_status_field=task.vital_status_field,
                        project_labels=project_labels if project_field else None,
                        allowed_projects=allowed_projects,
                    )
                    base_ids, base_arrays = ids, (y,)
                    hz = int(task.horizon_days)
                    base_meta = {
                        "num_classes": 2,
                        "class_names": [f"alive_{hz}d", f"dead_{hz}d"],
                        "metric_list": task.metrics if task.metrics is not None else defaults["classification"],
                        "mortality_meta": mort_meta,
                    }

                else:
                    raise ValueError(f"Unsupported task type: {task.type!r}")

            except ValueError as ex:
                logging.info("Skipping task '%s' (%s): %s", task.task_name, task.group, ex)
                continue

            matching_filter_sets: List[Tuple[str, List[Mapping[str, Any]] | None]] = []
            for fs in filter_sets:
                name = str(fs["name"])
                filters = fs.get("filters", []) or []
                if _filter_set_applies_to_project(filters, project=task.project):
                    matching_filter_sets.append((name, filters))

            include_unfiltered = _include_unfiltered_for_project(
                cfg,
                project=task.project,
                has_project_filters=bool(matching_filter_sets),
            )

            variants: List[Tuple[str | None, List[Mapping[str, Any]] | None]] = []
            if include_unfiltered:
                variants.append((None, None))
            variants.extend(matching_filter_sets)

            if not variants:
                logging.info(
                    "Skipping task '%s': unfiltered cohort disabled and no matching filtered cohorts were found.",
                    task.task_name,
                )
                continue

            for subset_name, subset_filters in variants:
                ids_v, arrays_v = _apply_subset_filters(
                    base_ids,
                    base_arrays,
                    index=index,
                    filters=subset_filters,
                    project_labels=project_labels if project_field else None,
                )

                if subset_name is not None and include_unfiltered and ids_v == base_ids:
                    continue

                project_tag = str(task.project) if task.project is not None else "ALL"
                if subset_name is not None:
                    project_tag = f"{project_tag}_{subset_name}"

                task_name_variant = _task_name_for(project_tag, task)

                if task.type in {"binary", "multiclass", "mortality"}:
                    compact = _compact_task_summary(
                        task_name=task_name_variant,
                        task_type=task.type,
                        class_names=list(base_meta["class_names"]),
                        y=arrays_v[0],
                    )
                    if compact is not None:
                        task_summaries.append(compact)

                if task.type in {"binary", "multiclass", "mortality"}:
                    y_v = arrays_v[0]
                    if np.unique(np.asarray(y_v, dtype=int)).size < 2:
                        logging.info("Skipping task '%s': need at least two classes after filtering.", task_name_variant)
                        continue

                any_model_ran = False

                for model_name, embedder in model_pairs:
                    try:
                        cache_map = cache_index.manifests[(model_name, embedder)]
                        ids_m, arrays_m, missing_n = _filter_ids_to_available_cache(
                            ids_v,
                            arrays_v,
                            cache_keys=cache_keys.get((model_name, embedder), set()),
                        )

                        if missing_n > 0:
                            logging.warning(
                                "Task '%s': %s|%s is missing %d/%d cached embeddings after filtering. Using %d available samples.",
                                task_name_variant,
                                model_name,
                                embedder,
                                missing_n,
                                len(ids_v),
                                len(ids_m),
                            )

                        if not ids_m:
                            logging.info(
                                "Skipping '%s' for %s|%s: no cached embeddings remain after filtering.",
                                task_name_variant,
                                model_name,
                                embedder,
                            )
                            continue

                        if task.type in {"binary", "multiclass", "mortality"}:
                            y_m = arrays_m[0]
                            if np.unique(np.asarray(y_m, dtype=int)).size < 2:
                                logging.info(
                                    "Skipping '%s' for %s|%s: labels became degenerate after cache filtering.",
                                    task_name_variant,
                                    model_name,
                                    embedder,
                                )
                                continue

                        vecs = load_vectors(ids_m, cache_map, desc=f"load {model_name}|{embedder} [{task_name_variant}]")
                        x = np.stack([np.squeeze(vecs[sid]) for sid in ids_m]).astype(np.float32, copy=False)
                        groups_m = _group_labels_for_ids(index, ids_m, str(group_field) if group_field else None)
                        any_model_ran = True

                        if task.type == "binary":
                            y_m = arrays_m[0]
                            class_names = list(base_meta["class_names"])
                            metric_list = list(base_meta["metric_list"])

                            eval_out = _evaluate_classification(
                                x,
                                y_m,
                                num_classes=2,
                                class_names=class_names,
                                protocol=protocol,
                                clf_cfg=clf_cfg,
                                metric_list=metric_list,
                                progress_prefix=f"train [{task_name_variant}|{model_name}|{embedder}]",
                                groups=groups_m,
                            )

                            row = {
                                "model": model_name,
                                "embedder": embedder,
                                "task_group": task.group,
                                "task": task_name_variant,
                                "type": "binary",
                                "project": project_tag,
                                "tcga_project": task.project,
                                "subset": subset_name,
                                "subset_filters": subset_filters if subset_filters else None,
                                "label_field": task.label_field,
                                "classes": class_names,
                                **eval_out,
                            }
                            results_all.append(row)

                        elif task.type == "multiclass":
                            y_m = arrays_m[0]
                            class_names = list(base_meta["class_names"])
                            metric_list = list(base_meta["metric_list"])

                            eval_out = _evaluate_classification(
                                x,
                                y_m,
                                num_classes=int(base_meta["num_classes"]),
                                class_names=class_names,
                                protocol=protocol,
                                clf_cfg=clf_cfg,
                                metric_list=metric_list,
                                progress_prefix=f"train [{task_name_variant}|{model_name}|{embedder}]",
                                groups=groups_m,
                            )

                            row = {
                                "model": model_name,
                                "embedder": embedder,
                                "task_group": task.group,
                                "task": task_name_variant,
                                "type": "multiclass",
                                "project": project_tag,
                                "tcga_project": task.project,
                                "subset": subset_name,
                                "subset_filters": subset_filters if subset_filters else None,
                                "label_field": task.label_field,
                                "classes": class_names,
                                **eval_out,
                            }
                            results_all.append(row)

                        elif task.type == "mortality":
                            y_m = arrays_m[0]
                            class_names = list(base_meta["class_names"])
                            metric_list = list(base_meta["metric_list"])

                            eval_out = _evaluate_classification(
                                x,
                                y_m,
                                num_classes=2,
                                class_names=class_names,
                                protocol=protocol,
                                clf_cfg=clf_cfg,
                                metric_list=metric_list,
                                progress_prefix=f"train-mort [{task_name_variant}|{model_name}|{embedder}]",
                                groups=groups_m,
                            )

                            row = {
                                "model": model_name,
                                "embedder": embedder,
                                "task_group": task.group,
                                "task": task_name_variant,
                                "type": "mortality",
                                "project": project_tag,
                                "tcga_project": task.project,
                                "subset": subset_name,
                                "subset_filters": subset_filters if subset_filters else None,
                                "time_field": task.time_field,
                                "time_fallback_fields": task.time_fallback_fields,
                                "event_field": task.event_field,
                                "vital_status_field": task.vital_status_field,
                                "classes": class_names,
                                **eval_out,
                            }
                            results_all.append(row)

                        elif task.type == "survival":
                            t_m = arrays_m[0]
                            e_m = arrays_m[1]
                            metric_list = list(base_meta["metric_list"])

                            eval_out = _evaluate_survival(
                                x,
                                t_m,
                                e_m,
                                protocol=protocol,
                                clf_cfg=clf_cfg,
                                metric_list=metric_list,
                                progress_prefix=f"train-surv [{task_name_variant}|{model_name}|{embedder}]",
                                groups=groups_m,
                            )

                            row = {
                                "model": model_name,
                                "embedder": embedder,
                                "task_group": task.group,
                                "task": task_name_variant,
                                "type": "survival",
                                "project": project_tag,
                                "tcga_project": task.project,
                                "subset": subset_name,
                                "subset_filters": subset_filters if subset_filters else None,
                                "time_field": task.time_field,
                                "time_fallback_fields": task.time_fallback_fields,
                                "event_field": task.event_field,
                                "vital_status_field": task.vital_status_field,
                                **eval_out,
                            }
                            results_all.append(row)

                        else:
                            raise ValueError(f"Unsupported task type: {task.type!r}")

                    except ValueError as ex:
                        logging.info("Skipping '%s' for %s|%s: %s", task_name_variant, model_name, embedder, ex)
                    except (KeyError, FileNotFoundError) as ex:
                        logging.info(
                            "Skipping '%s' for %s|%s: cache/vector missing: %s",
                            task_name_variant,
                            model_name,
                            embedder,
                            ex,
                        )
                    finally:
                        pbar.update(1)

                if not any_model_ran:
                    logging.info(
                        "Skipping task '%s': no model|embedder had usable cached embeddings after filtering.",
                        task_name_variant,
                    )

    finally:
        pbar.close()

    model_sel = cfg.get("model_selection", {}) or {}
    enabled = bool(model_sel.get("enabled", False))
    metric_key = str(model_sel.get("metric", "auroc_macro"))

    results = list(results_all)
    if enabled and results_all:
        best_epoch_by_base = _select_best_epoch_per_base(results_all, metric_key=metric_key)
        results = _filter_results_to_best_epochs(results_all, best_epoch_by_base)
        dropped = int(len(results_all) - len(results))
        logging.info(
            "Filtering results to best epochs using metric '%s': kept %d / %d rows (dropped %d).",
            metric_key,
            len(results),
            len(results_all),
            dropped,
        )

    _ensure_dir(out_dir)

    full_path = out_dir / _output_file(cfg, "results_full_file", "results_full.json")
    out_path = out_dir / _output_file(cfg, "results_file", "results.json")
    formatted_results = _format_results_for_output(results, mode=output_mode, digits=4)

    if args.merge_existing:
        if not out_path.exists():
            raise FileNotFoundError(f"Cannot merge results because {out_path} does not exist.")
        with out_path.open("r", encoding="utf-8") as f:
            existing_payload = json.load(f)
        existing_results = existing_payload.get("results", [])
        if not isinstance(existing_results, list):
            raise ValueError(f"Expected {out_path} to contain a list under 'results'.")
        formatted_results = _merge_formatted_results(existing_results, formatted_results, projects=only_projects)
        if full_path.exists():
            full_path.unlink()
        logging.info("Merged %d new formatted rows for project(s): %s", len(results), ", ".join(sorted(only_projects)))
    else:
        write_full = results_all != results
        if write_full:
            full_payload = {
                "results": _format_results_for_output(results_all, mode=output_mode, digits=4),
            }
            with full_path.open("w", encoding="utf-8") as f:
                json.dump(full_payload, f, indent=2)
        elif full_path.exists():
            full_path.unlink()

    out_payload = {"results": formatted_results}
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)

    if args.merge_existing:
        logging.info("Evaluation results merged into %s (mode=%s)", out_path, output_mode)
    elif results_all != results:
        logging.info("Evaluation results written to %s (full=%s, mode=%s)", out_path, full_path, output_mode)
    else:
        logging.info("Evaluation results written to %s (mode=%s); results_full.json omitted because it is identical.", out_path, output_mode)

    avg_path = out_dir / _output_file(cfg, "result_avg_file", "result_avg.json")
    if args.merge_existing:
        avg_payload = {
            "averages": _compute_formatted_averages(formatted_results, include_project=False),
            "project_averages": _compute_formatted_averages(formatted_results, include_project=True),
        }
    else:
        avg = _compute_result_averages(results)
        proj_avg = _compute_project_averages(results)
        avg_payload = {
            "averages": _format_averages_for_output(avg, mode=output_mode, digits=4, include_project=False),
            "project_averages": _format_averages_for_output(proj_avg, mode=output_mode, digits=4, include_project=True),
        }
    with avg_path.open("w", encoding="utf-8") as f:
        json.dump(avg_payload, f, indent=2)

    logging.info("Average results written to %s (mode=%s)", avg_path, output_mode)

    summary_path = out_dir / _output_file(cfg, "tasks_summary_file", "tasks_summary.json")
    summary_tasks = list(task_summaries)
    summary_filters = list(filter_summaries)
    if args.merge_existing and summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            existing_summary = json.load(f)
        summary_filters = existing_summary.get("filters", summary_filters)
        existing_tasks = existing_summary.get("tasks", [])
        if isinstance(existing_tasks, list):
            summary_tasks = _merge_task_summaries(existing_tasks, task_summaries, projects=only_projects)
    summary_payload = {
        "filters": summary_filters,
        "tasks": summary_tasks,
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    logging.info("Task summary written to %s", summary_path)


if __name__ == "__main__":
    main()
