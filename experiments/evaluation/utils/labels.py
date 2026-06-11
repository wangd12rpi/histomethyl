from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from hescape.evaluation import SampleIndex


def build_project_map(index: SampleIndex, project_field: str | None) -> Dict[str, str | None]:
    if not project_field:
        return {}
    mapping: Dict[str, str | None] = {}
    for sample in index:
        value = sample.get(project_field, default=None)
        mapping[sample.sample_id] = None if value is None else str(value)
    return mapping


def _allowed(
    sid: str,
    project_labels: Mapping[str, str | None] | None,
    allowed_projects: Sequence[str] | None,
) -> bool:
    if project_labels is None or allowed_projects is None:
        return True
    allowed = {str(p) for p in allowed_projects}
    return project_labels.get(sid) in allowed


def _is_missing_label(label: Any) -> bool:
    if label is None:
        return True
    s = str(label).strip()
    if s == "":
        return True
    if s.lower() in {"none", "null", "nan", "na", "n/a", "not reported"}:
        return True
    return False


def prepare_binary_labels(
    index: SampleIndex,
    label_field: str,
    positive: str,
    negative: str,
    *,
    project_labels: Mapping[str, str | None] | None = None,
    allowed_projects: Sequence[str] | None = None,
) -> Tuple[List[str], np.ndarray]:
    """
    Prepare (sample_ids, y) for a binary task.

    Important:
      - We stringify labels before comparison. This makes the helper robust to JSON/YAML booleans
        (e.g. mutations stored as true/false) and numeric encodings.
    """
    labels_map = index.labels(label_field)

    pos = str(positive)
    neg = str(negative)

    sample_ids: List[str] = []
    y: List[int] = []
    for sid, label in labels_map.items():
        if not _allowed(sid, project_labels, allowed_projects):
            continue
        if _is_missing_label(label):
            continue

        lab = str(label)
        if lab == pos:
            sample_ids.append(sid)
            y.append(1)
        elif lab == neg:
            sample_ids.append(sid)
            y.append(0)

    if not sample_ids:
        raise ValueError(
            f"No samples matched binary labels at field='{label_field}' for "
            f"positive='{positive}', negative='{negative}'."
        )
    return sample_ids, np.asarray(y, dtype=np.int64)


def prepare_multiclass_labels(
    index: SampleIndex,
    label_field: str,
    classes: Sequence[str] | None = None,
    *,
    project_labels: Mapping[str, str | None] | None = None,
    allowed_projects: Sequence[str] | None = None,
) -> Tuple[List[str], np.ndarray, List[str]]:
    labels_map = index.labels(label_field)

    if classes is None:
        observed: List[str] = []
        for sid, label in labels_map.items():
            if not _allowed(sid, project_labels, allowed_projects):
                continue
            if _is_missing_label(label):
                continue
            observed.append(str(label))
        if not observed:
            raise ValueError(f"No labels observed for field='{label_field}'.")
        classes = sorted(set(observed))

    classes = [str(c) for c in classes]
    class_to_id = {c: i for i, c in enumerate(classes)}

    sample_ids: List[str] = []
    y: List[int] = []
    for sid, label in labels_map.items():
        if not _allowed(sid, project_labels, allowed_projects):
            continue
        if _is_missing_label(label):
            continue
        lab = str(label)
        if lab in class_to_id:
            sample_ids.append(sid)
            y.append(class_to_id[lab])

    if not sample_ids:
        raise ValueError(f"No samples had labels among {classes} at field='{label_field}'.")

    return sample_ids, np.asarray(y, dtype=np.int64), list(classes)


def _parse_event(val: object) -> int | None:
    """
    Parse an event indicator from common encodings:
    - 0/1 ints
    - booleans
    - strings like "0","1","true","false","Alive","Dead"
    Returns None if cannot be parsed.
    """
    if val is None:
        return None
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, np.integer)):
        return 0 if int(val) == 0 else 1

    s = str(val).strip().lower()
    if s in {"1", "true", "t", "yes", "y", "dead", "deceased"}:
        return 1
    if s in {"0", "false", "f", "no", "n", "alive", "living", "censored"}:
        return 0
    return None


def prepare_survival_arrays(
    index: SampleIndex,
    time_field: str,
    event_field: str,
    *,
    time_fallback_fields: Sequence[str] | None = None,
    vital_status_field: str | None = None,
    project_labels: Mapping[str, str | None] | None = None,
    allowed_projects: Sequence[str] | None = None,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """
    Prepare (sample_ids, times, events) for right-censored survival evaluation.

    - time_field is attempted first; if missing/non-numeric, we try time_fallback_fields in order.
    - event_field is parsed as 0/1; if vital_status_field is provided, "Dead" overrides to event=1.
    - samples missing time or event are skipped.
    """
    time_fields: List[str] = [str(time_field)]
    if time_fallback_fields:
        time_fields.extend([str(x) for x in time_fallback_fields])

    time_maps = [index.labels(f) for f in time_fields]
    events_map = index.labels(event_field)
    vital_map = index.labels(vital_status_field) if vital_status_field else None

    sample_ids: List[str] = []
    times: List[float] = []
    events: List[int] = []

    for sid in index.ids():
        if not _allowed(sid, project_labels, allowed_projects):
            continue

        # time with fallbacks
        t: float | None = None
        for mp in time_maps:
            raw = mp.get(sid, None)
            if raw is None:
                continue
            try:
                tmp = float(raw)
            except Exception:
                continue
            if not math.isfinite(tmp):
                continue
            t = tmp
            break
        if t is None:
            continue

        # event with optional vital_status override
        e_raw = events_map.get(sid, None)
        e_parsed = _parse_event(e_raw)

        v_parsed: int | None = None
        if vital_map is not None:
            v_parsed = _parse_event(vital_map.get(sid, None))

        # If vital status explicitly indicates death, treat as event regardless of event_field encoding
        if v_parsed == 1:
            e = 1
        elif e_parsed is not None:
            e = int(e_parsed)
        elif v_parsed is not None:
            e = int(v_parsed)
        else:
            continue

        sample_ids.append(sid)
        times.append(t)
        events.append(e)

    if not sample_ids:
        raise ValueError(
            f"No survival samples with time='{time_field}' (fallbacks={time_fallback_fields}) "
            f"and event='{event_field}' (vital_status_field={vital_status_field})."
        )

    return sample_ids, np.asarray(times, dtype=float), np.asarray(events, dtype=np.int64)


def prepare_mortality_labels(
    index: SampleIndex,
    time_field: str,
    event_field: str,
    *,
    horizon_days: float,
    time_fallback_fields: Sequence[str] | None = None,
    vital_status_field: str | None = None,
    project_labels: Mapping[str, str | None] | None = None,
    allowed_projects: Sequence[str] | None = None,
) -> Tuple[List[str], np.ndarray, Dict[str, int]]:
    """
    Prepare fixed-horizon mortality labels from right-censored survival data.

    Labeling rule (common in WSI survival papers):
      - positive (1): death observed before horizon_days
      - negative (0): known to survive at least horizon_days
      - excluded: censored before horizon_days (unknown outcome by the horizon)

    Returns:
      (sample_ids, y, meta)
    meta includes simple bookkeeping counts (excluded and missingness).
    """
    time_fields: List[str] = [str(time_field)]
    if time_fallback_fields:
        time_fields.extend([str(x) for x in time_fallback_fields])

    time_maps = [index.labels(f) for f in time_fields]
    events_map = index.labels(event_field)
    vital_map = index.labels(vital_status_field) if vital_status_field else None

    sample_ids: List[str] = []
    y: List[int] = []

    meta: Dict[str, int] = {
        "excluded_censored_before_horizon": 0,
        "missing_time": 0,
        "missing_event": 0,
    }

    hz = float(horizon_days)

    for sid in index.ids():
        if not _allowed(sid, project_labels, allowed_projects):
            continue

        # time with fallbacks
        t: float | None = None
        for mp in time_maps:
            raw = mp.get(sid, None)
            if raw is None:
                continue
            try:
                tmp = float(raw)
            except Exception:
                continue
            if not math.isfinite(tmp):
                continue
            t = tmp
            break

        if t is None:
            meta["missing_time"] += 1
            continue

        # event with optional vital_status override
        e_raw = events_map.get(sid, None)
        e_parsed = _parse_event(e_raw)

        v_parsed: int | None = None
        if vital_map is not None:
            v_parsed = _parse_event(vital_map.get(sid, None))

        if v_parsed == 1:
            e = 1
        elif e_parsed is not None:
            e = int(e_parsed)
        elif v_parsed is not None:
            e = int(v_parsed)
        else:
            meta["missing_event"] += 1
            continue

        # label at horizon
        if float(t) >= hz:
            sample_ids.append(sid)
            y.append(0)
        else:
            if e == 1:
                sample_ids.append(sid)
                y.append(1)
            else:
                meta["excluded_censored_before_horizon"] += 1
                continue

    if not sample_ids:
        raise ValueError(
            f"No mortality samples at horizon_days={horizon_days} "
            f"with time='{time_field}' (fallbacks={time_fallback_fields}) "
            f"and event='{event_field}' (vital_status_field={vital_status_field})."
        )

    return sample_ids, np.asarray(y, dtype=np.int64), meta