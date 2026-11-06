"""Binary classification metrics with explicit reporting of unavailable metrics."""

from __future__ import annotations

from typing import Any

import numpy as np


def _div(a: float, b: float) -> float | None:
    return None if b == 0 else float(a) / float(b)


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float, bootstrap: int = 200,
                   seed: int = 0, *, groups: list[int] | np.ndarray | None = None) -> dict[str, Any]:
    """Use supplied, row-aligned groups as bootstrap units (whole clusters, with replacement).

    Without groups, intervals are row-bootstrap/descriptive, not group-independent
    uncertainty. A CI requires >=2 units and >=20 resamples containing both classes.
    F1 is count-based; only a zero denominator makes it unavailable.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    if groups is None:
        units = [np.array([i]) for i in range(len(y))]
    else:
        group_ids = np.asarray(groups)
        if group_ids.ndim != 1 or len(group_ids) != len(y):
            raise ValueError("bootstrap groups must be one-dimensional and aligned with metric rows")
        members: dict[Any, list[int]] = {}
        for i, g in enumerate(group_ids.tolist()):
            if g is None or (isinstance(g, float) and not np.isfinite(g)):
                raise ValueError("bootstrap group identifiers must not be missing or non-finite")
            members.setdefault(g, []).append(i)
        units = [np.asarray(rows) for rows in members.values()]
    pred = (s >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    unavailable: dict[str, str] = {}
    both = pos > 0 and neg > 0
    auroc = ap = None
    ci = None
    vals = []
    if both:
        auroc = float(roc_auc_score(y, s))
        ap = float(average_precision_score(y, s))
        rng = np.random.default_rng(seed)
        if len(units) >= 2:
            for _ in range(bootstrap):
                selected = rng.integers(0, len(units), len(units))
                idx = np.concatenate([units[i] for i in selected])
                if 0 < y[idx].sum() < len(idx):
                    vals.append(roc_auc_score(y[idx], s[idx]))
        if len(vals) >= 20:
            ci = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
    else:
        unavailable["auroc"] = unavailable["average_precision"] = "evaluation set contains only one class"
    if ci is None:
        unavailable["auroc_bootstrap_95ci"] = (
            "AUROC undefined: evaluation set does not contain both classes" if not both else
            "fewer than two bootstrap units" if len(units) < 2 else
            "fewer than 20 bootstrap resamples contain both classes"
        )
    precision = _div(tp, tp + fp)
    recall = _div(tp, pos)
    if precision is None:
        unavailable["precision"] = "no positive predictions at threshold"
    if recall is None:
        unavailable["recall"] = unavailable["false_negative_rate"] = "no positive cases"
    fpr = _div(fp, neg)
    if fpr is None:
        unavailable["false_positive_rate"] = "no negative cases"
    f1 = _div(2 * tp, 2 * tp + fp + fn)
    if f1 is None:
        unavailable["f1"] = "no positive cases or positive predictions"
    # Expected calibration error (10 equal-width bins).
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (s >= lo) & ((s < hi) if hi < 1 else (s <= hi))
        if m.any():
            ece += m.mean() * abs(y[m].mean() - s[m].mean())
    return {
        "auroc": auroc,
        "auroc_bootstrap_95ci": ci,
        "auroc_bootstrap": {"method": "cluster" if groups is not None else "row_descriptive",
                            "resampling_unit": "effective_group" if groups is not None else "row",
                            "num_units": len(units), "requested_resamples": bootstrap,
                            "valid_resamples": len(vals), "seed": seed},
        "precision": precision,
        "recall": recall,
        "false_positive_rate": fpr,
        "false_negative_rate": None if recall is None else 1 - recall,
        "accuracy": _div(tp + tn, len(y)),
        "f1": f1,
        "average_precision": ap,
        "calibration_error_ece10": float(ece) if len(y) else None,
        "support_positive": pos,
        "support_negative": neg,
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "threshold": float(threshold),
        "unavailable": unavailable,
    }
