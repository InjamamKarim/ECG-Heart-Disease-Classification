"""Standardized multi-label evaluation metrics for PTB-XL."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


def find_optimal_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    grid: np.ndarray | None = None,
) -> np.ndarray:
    """Find per-class probability thresholds that maximize F1-score on validation data."""
    if grid is None:
        grid = np.linspace(0.1, 0.9, 81)

    num_classes = y_true.shape[1]
    best_thresholds = np.full(num_classes, 0.5, dtype=np.float32)

    for c in range(num_classes):
        best_f1 = -1.0
        best_th = 0.5
        yt = y_true[:, c]
        yp = y_prob[:, c]
        for th in grid:
            preds = (yp >= th).astype(np.int32)
            score = f1_score(yt, preds, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_th = float(th)
        best_thresholds[c] = best_th

    return best_thresholds


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | float = 0.5,
    class_names: list[str] | None = None,
) -> dict[str, object]:
    """Compute Macro AUROC, Macro AUPRC, Macro F1-score, and per-class breakdowns."""
    if class_names is None:
        class_names = SUPERCLASSES

    if isinstance(thresholds, (int, float)):
        th_arr = np.full(len(class_names), float(thresholds), dtype=np.float32)
    else:
        th_arr = np.asarray(thresholds, dtype=np.float32)

    y_pred = (y_prob >= th_arr[None, :]).astype(np.int32)

    per_class: dict[str, dict[str, float]] = {}
    aurocs, auprcs, f1s = [], [], []

    for idx, name in enumerate(class_names):
        yt = y_true[:, idx]
        yp = y_prob[:, idx]
        yhat = y_pred[:, idx]

        auroc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else float("nan")
        auprc = float(average_precision_score(yt, yp)) if yt.sum() > 0 else float("nan")
        f1 = float(f1_score(yt, yhat, zero_division=0))

        per_class[name] = {
            "auroc": auroc,
            "auprc": auprc,
            "f1": f1,
            "threshold": float(th_arr[idx]),
            "support": int(yt.sum()),
        }
        if not np.isnan(auroc):
            aurocs.append(auroc)
        if not np.isnan(auprc):
            auprcs.append(auprc)
        f1s.append(f1)

    return {
        "macro_auroc": float(np.mean(aurocs)) if aurocs else 0.0,
        "macro_auprc": float(np.mean(auprcs)) if auprcs else 0.0,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "per_class": per_class,
    }
