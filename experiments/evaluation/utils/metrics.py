from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def classification_metrics(
    y_true: np.ndarray,
    proba: np.ndarray,
    class_names: Sequence[str],
    metric_list: Sequence[str],
) -> Dict[str, float]:
    """
    Compute a configurable set of classification metrics.

    Args:
        y_true: int array [N]
        proba: probability array [N, C]
        class_names: list of class names (length C), used for confusion matrix labeling
        metric_list: which metrics to return (subset of keys)

    Notes:
        - For multi-class AUROC/AUPRC we compute macro-average in one-vs-rest mode.
        - Always includes a JSON-serializable confusion matrix under key "_confusion_matrix".
    """
    metrics: Dict[str, float] = {}
    num_classes = int(proba.shape[1])
    y_pred = np.argmax(proba, axis=1)

    if num_classes > 2:
        Y = label_binarize(y_true, classes=list(range(num_classes)))
        auc_macro = float(roc_auc_score(Y, proba, average="macro", multi_class="ovr"))
        pr_macro = float(average_precision_score(Y, proba, average="macro"))
    else:
        pos = proba[:, 1]
        auc_macro = float(roc_auc_score(y_true, pos))
        pr_macro = float(average_precision_score(y_true, pos))

    acc = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    f1_mac = float(f1_score(y_true, y_pred, average="macro"))

    blob = {
        "auroc_macro": auc_macro,
        "auprc_macro": pr_macro,
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "f1_macro": f1_mac,
    }
    for k in metric_list:
        if k in blob:
            metrics[k] = float(blob[k])

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    metrics["_confusion_matrix"] = cm.tolist()
    return metrics


def harrell_c_index(times: np.ndarray, events: np.ndarray, scores: np.ndarray) -> float:
    """
    Harrell's C-index for right-censored survival data.
    scores: higher means higher risk.

    O(N^2) implementation (fine for typical evaluation sizes).
    """
    n = int(times.shape[0])
    assert times.shape == events.shape == scores.shape == (n,)

    concordant = 0.0
    permissible = 0.0
    ties = 0.0

    for i in range(n):
        for j in range(i + 1, n):
            # usable pair if smaller time has event=1
            if times[i] < times[j] and events[i] == 1:
                permissible += 1
                if scores[i] > scores[j]:
                    concordant += 1
                elif scores[i] == scores[j]:
                    ties += 1
            elif times[j] < times[i] and events[j] == 1:
                permissible += 1
                if scores[j] > scores[i]:
                    concordant += 1
                elif scores[j] == scores[i]:
                    ties += 1

    if permissible == 0:
        return float("nan")
    return float((concordant + 0.5 * ties) / permissible)