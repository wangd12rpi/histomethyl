from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Mapping


@dataclass(slots=True)
class TaskSpec:
    group: str
    type: str  # "binary" | "multiclass" | "survival" | "mortality"
    project: str | None

    # classification
    label_field: str | None = None
    positive_label: str | None = None
    negative_label: str | None = None
    classes: List[str] | None = None

    # survival / mortality
    time_field: str | None = None
    event_field: str | None = None
    time_fallback_fields: List[str] | None = None
    vital_status_field: str | None = None

    # mortality: fixed horizon in days
    horizon_days: int | None = None

    # optional metrics override
    metrics: List[str] | None = None

    @property
    def task_name(self) -> str:
        proj = self.project or "ALL"

        if self.type == "mortality":
            hz = int(self.horizon_days) if self.horizon_days is not None else -1
            return f"{proj}__mortality_{hz}d__{self.time_field}__{self.event_field}"

        if self.label_field is not None:
            return f"{proj}__{self.label_field}"
        if self.time_field is not None and self.event_field is not None:
            return f"{proj}__{self.time_field}__{self.event_field}"
        return f"{proj}__{self.group}"


def _as_str_list(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, (list, tuple)):
        return [str(x) for x in val]
    return [str(val)]


def _as_project_list(val: Any) -> List[str | None]:
    if val is None:
        return [None]
    if isinstance(val, (list, tuple)):
        return [str(x) for x in val]
    return [str(val)]


def expand_tasks(tasks_cfg: Mapping[str, Any]) -> List[TaskSpec]:
    """
    Expand grouped task entries into concrete tasks.

    - If projects is a list, creates one TaskSpec per project.
    - If label_field is a list, creates one TaskSpec per label field.
    - For binary/multiclass: expands over (projects x label_fields).
    - For survival/mortality: expands over projects only.
    """
    out: List[TaskSpec] = []

    for group_name, cfg in tasks_cfg.items():
        if cfg.get("enabled", True) is False:
            continue

        ttype = str(cfg.get("type", "binary")).lower()
        projects = _as_project_list(cfg.get("projects", None))
        metrics = cfg.get("metrics", None)
        metrics_list = _as_str_list(metrics) if metrics is not None else None

        if ttype in {"binary", "binary_classification"}:
            label_fields = _as_str_list(cfg.get("label_field", cfg.get("label_fields")))
            pos = str(cfg["positive_label"])
            neg = str(cfg["negative_label"])

            for proj in projects:
                for lf in label_fields:
                    out.append(
                        TaskSpec(
                            group=str(group_name),
                            type="binary",
                            project=proj,
                            label_field=str(lf),
                            positive_label=pos,
                            negative_label=neg,
                            metrics=metrics_list,
                        )
                    )

        elif ttype in {"multiclass", "multiclass_classification", "classification"}:
            label_fields = _as_str_list(cfg.get("label_field", cfg.get("label_fields")))
            classes_cfg = cfg.get("classes", None)
            classes = _as_str_list(classes_cfg) if classes_cfg is not None else None

            for proj in projects:
                for lf in label_fields:
                    out.append(
                        TaskSpec(
                            group=str(group_name),
                            type="multiclass",
                            project=proj,
                            label_field=str(lf),
                            classes=classes,
                            metrics=metrics_list,
                        )
                    )

        elif ttype == "survival":
            time_field = str(cfg["time_field"])
            event_field = str(cfg["event_field"])
            time_fallback_fields = _as_str_list(cfg.get("time_fallback_fields", None)) or None
            vital_status_field = cfg.get("vital_status_field", None)
            vital_status_field = str(vital_status_field) if vital_status_field is not None else None

            for proj in projects:
                out.append(
                    TaskSpec(
                        group=str(group_name),
                        type="survival",
                        project=proj,
                        time_field=time_field,
                        event_field=event_field,
                        time_fallback_fields=time_fallback_fields,
                        vital_status_field=vital_status_field,
                        metrics=metrics_list,
                    )
                )

        elif ttype in {"mortality", "mortality_classification", "mortality_binary", "survival_binary"}:
            time_field = str(cfg["time_field"])
            event_field = str(cfg["event_field"])
            time_fallback_fields = _as_str_list(cfg.get("time_fallback_fields", None)) or None
            vital_status_field = cfg.get("vital_status_field", None)
            vital_status_field = str(vital_status_field) if vital_status_field is not None else None

            hz = cfg.get("horizon_days", cfg.get("horizon", None))
            if hz is None:
                raise ValueError(f"Mortality task '{group_name}' requires horizon_days.")
            horizon_days = int(float(hz))

            for proj in projects:
                out.append(
                    TaskSpec(
                        group=str(group_name),
                        type="mortality",
                        project=proj,
                        time_field=time_field,
                        event_field=event_field,
                        time_fallback_fields=time_fallback_fields,
                        vital_status_field=vital_status_field,
                        horizon_days=horizon_days,
                        metrics=metrics_list,
                    )
                )

        else:
            raise ValueError(f"Unsupported task type: {ttype!r} in task group '{group_name}'")

    return out
