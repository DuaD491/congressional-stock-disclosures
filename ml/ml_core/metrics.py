"""Evaluation metrics shared by all experiments.

The primary model-selection metric is the top-decile SPY-excess return
(``mean_return_top_decile`` evaluated on ``excess_return_20d``); AUC and
top-decile precision are supporting metrics.
"""
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score


def auc_score(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """Rank-based AUC without sklearn, kept for the dependency-free baseline."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    positives = int(y_true.sum())
    negatives = int((1 - y_true).sum())
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=float)
    pos_rank_sum = ranks[y_true == 1].sum()
    return float((pos_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def precision_at_quantile(y_true: np.ndarray, y_score: np.ndarray, quantile: float = 0.9) -> Optional[float]:
    """Share of positives among rows scoring at or above the score quantile.

    Note: the cutoff is the quantile of the evaluated split's own scores, so
    this measures ranking quality within that split. Deployable selection
    thresholds come from validation scores (see the portfolio simulations).
    """
    if len(y_true) == 0:
        return None
    cutoff = np.quantile(y_score, quantile)
    mask = y_score >= cutoff
    if mask.sum() == 0:
        return None
    return float(np.mean(y_true[mask]))


def mean_return_top_quantile(returns: np.ndarray, scores: np.ndarray, quantile: float = 0.9) -> Optional[float]:
    """Mean realized return among rows scoring at or above the score quantile."""
    if len(returns) == 0:
        return None
    cutoff = np.quantile(scores, quantile)
    mask = scores >= cutoff
    if mask.sum() == 0:
        return None
    return float(np.mean(returns[mask]))


def top_quantile_tail_metrics(
    returns: np.ndarray,
    scores: np.ndarray,
    quantile: float = 0.9,
) -> dict[str, float | int]:
    """Measure overlap between the highest scores and realized returns.

    ``tail_recall`` is the share of the realized return tail that appears in
    the score-selected tail. The random-selection baseline equals the selected
    share, which can differ slightly from ``1 - quantile`` when ties occur.
    """
    realized = np.asarray(returns, dtype=float)
    ranked = np.asarray(scores, dtype=float)
    if realized.ndim != 1 or ranked.ndim != 1:
        raise ValueError("returns and scores must be one-dimensional")
    if len(realized) != len(ranked):
        raise ValueError("returns and scores must have equal length")
    if len(realized) == 0:
        raise ValueError("returns and scores must not be empty")
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must lie strictly between zero and one")
    if not np.isfinite(realized).all() or not np.isfinite(ranked).all():
        raise ValueError("returns and scores must contain only finite values")

    score_cutoff = float(np.quantile(ranked, quantile))
    return_cutoff = float(np.quantile(realized, quantile))
    selected = ranked >= score_cutoff
    actual_tail = realized >= return_cutoff
    overlap = selected & actual_tail
    selected_count = int(selected.sum())
    actual_tail_count = int(actual_tail.sum())
    overlap_count = int(overlap.sum())
    selected_share = float(selected.mean())
    tail_recall = float(overlap_count / actual_tail_count)
    tail_precision = float(overlap_count / selected_count)
    return {
        "score_cutoff": score_cutoff,
        "return_cutoff": return_cutoff,
        "selected_count": selected_count,
        "actual_tail_count": actual_tail_count,
        "overlap_count": overlap_count,
        "selected_share": selected_share,
        "actual_tail_share": float(actual_tail.mean()),
        "tail_recall": tail_recall,
        "tail_precision": tail_precision,
        "capture_lift": float(tail_recall / selected_share),
    }


def evaluate(frame: pd.DataFrame, scores: np.ndarray, *, target_col: str, return_col: str) -> dict[str, Optional[float]]:
    """Standard metric block used by every model comparison."""
    y = frame[target_col].to_numpy(dtype=int)
    returns = frame[return_col].to_numpy(dtype=float)
    if len(np.unique(y)) < 2:
        auc = None
    else:
        auc = float(roc_auc_score(y, scores))

    # Probability-like scores threshold at 0.5; decision-function scores at 0.
    if np.nanmin(scores) < 0.0 or np.nanmax(scores) > 1.0:
        preds = (scores >= 0.0).astype(int)
    else:
        preds = (scores >= 0.5).astype(int)

    return {
        "rows": int(len(frame)),
        "positive_rate": float(np.mean(y)) if len(y) else None,
        "auc": auc,
        "accuracy": float(np.mean(preds == y)) if len(y) else None,
        "f1": float(f1_score(y, preds, zero_division=0)) if len(y) else None,
        "precision_top_decile": precision_at_quantile(y, scores, quantile=0.9),
        "mean_return_top_decile": mean_return_top_quantile(returns, scores, quantile=0.9),
        "mean_return_all": float(np.mean(returns)) if len(returns) else None,
    }
