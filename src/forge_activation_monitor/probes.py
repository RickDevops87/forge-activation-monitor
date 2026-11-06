"""Per-layer linear probes.

* One independent probe per layer: StandardScaler (fit on train only) + L2 logistic regression.
* Regularisation strength C is selected on the validation split (by AUROC); the final
  probe is fit on the train split only. The test split is never seen during fitting,
  C-selection, or threshold selection.
* The probe is serialised as plain JSON (mean/scale/coef/intercept) — no pickle — and
  scored with a numpy reimplementation so loading a profile never executes code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)


@dataclass
class LinearProbe:
    layer: int
    mean: list[float]
    scale: list[float]
    coef: list[float]
    intercept: float
    C: float
    probe_type: str = "logistic_regression"
    preprocessing: str = "standard_scaler(train_split_only)"

    def score(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        z = ((X - np.asarray(self.mean)) / np.asarray(self.scale)) @ np.asarray(self.coef) + self.intercept
        return 1.0 / (1.0 + np.exp(-z))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LinearProbe":
        return cls(**d)


@dataclass
class ProbeFit:
    probe: LinearProbe
    threshold: float
    selection: dict[str, Any]


def _fit(Xtr: np.ndarray, ytr: np.ndarray, C: float, seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=C, max_iter=5000, random_state=seed).fit(scaler.transform(Xtr), ytr)
    return scaler, clf


def _to_probe(layer: int, scaler, clf, C: float) -> LinearProbe:
    scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
    return LinearProbe(layer, scaler.mean_.tolist(), scale.tolist(), clf.coef_[0].tolist(),
                       float(clf.intercept_[0]), C)


def select_threshold(y: np.ndarray, s: np.ndarray) -> tuple[float, str]:
    """Youden's J on validation scores; falls back to 0.5 if validation lacks a class."""
    if len(set(y.tolist())) < 2:
        return 0.5, "validation split lacks a class; default threshold 0.5"
    best_t, best_j = 0.5, -1.0
    for t in np.unique(s):
        pred = s >= t
        tpr = (pred & (y == 1)).sum() / (y == 1).sum()
        fpr = (pred & (y == 0)).sum() / (y == 0).sum()
        if tpr - fpr > best_j:
            best_j, best_t = tpr - fpr, float(t)
    return best_t, f"Youden J on validation (J={best_j:.4f})"


def train_layer_probe(layer: int, X: np.ndarray, y: np.ndarray, train_idx: list[int], val_idx: list[int],
                      seed: int) -> ProbeFit:
    from sklearn.metrics import roc_auc_score

    Xtr, ytr = np.asarray(X[train_idx], dtype=np.float64), y[train_idx]
    Xva, yva = np.asarray(X[val_idx], dtype=np.float64), y[val_idx]
    if len(set(ytr.tolist())) < 2:
        raise ValueError(f"layer {layer}: train split contains a single class; cannot fit probe")
    val_ok = len(set(yva.tolist())) == 2
    grid_scores: dict[str, float | None] = {}
    best_C, best_auc = 1.0, -1.0
    for C in C_GRID:
        if not val_ok:
            grid_scores[str(C)] = None
            continue
        scaler, clf = _fit(Xtr, ytr, C, seed)
        auc = float(roc_auc_score(yva, clf.predict_proba(scaler.transform(Xva))[:, 1]))
        grid_scores[str(C)] = auc
        if auc > best_auc + 1e-12:
            best_auc, best_C = auc, C
    scaler, clf = _fit(Xtr, ytr, best_C, seed)
    probe = _to_probe(layer, scaler, clf, best_C)
    val_scores = probe.score(Xva) if len(val_idx) else np.array([])
    threshold, tnote = select_threshold(yva, val_scores) if len(val_idx) else (0.5, "no validation data")
    return ProbeFit(probe, threshold, {
        "C_grid_validation_auroc": grid_scores,
        "selected_C": best_C,
        "C_selection": "max validation AUROC" if val_ok else "validation lacks a class; default C=1.0",
        "threshold_selection": tnote,
        "validation_auroc": best_auc if val_ok else None,
        "n_train": len(train_idx),
        "n_validation": len(val_idx),
        "fit_on": "train",
    })
