"""ISO/IEC 30107-3 & cross-domain evaluation metrics for IR-FAS-Next.

Label convention:
    - y_true == 0 : Real (Bona Fide)
    - y_true == 1 : Spoof (Presentation Attack)
    - real_scores : P(Real) in [0, 1], i.e. softmax(logits)[:, 0]
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def find_eer_threshold(
    y_true: np.ndarray, real_scores: np.ndarray
) -> Tuple[float, float]:
    y_true = np.asarray(y_true).astype(int)
    real_scores = np.asarray(real_scores, dtype=np.float64)
    y_bona = (y_true == 0).astype(int)
    if len(np.unique(y_bona)) < 2:
        return 0.0, 0.5
    fpr, tpr, thresholds = roc_curve(y_bona, real_scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.argmin(np.abs(fpr - fnr)))
    eer = float((fpr[idx] + fnr[idx]) * 0.5)
    thresh = float(thresholds[idx])
    if not np.isfinite(thresh):
        thresh = 0.5
    return eer, thresh


def compute_per_attack_apcer(
    y_true: np.ndarray,
    real_scores: np.ndarray,
    threshold: float,
    attack_types: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    real_scores = np.asarray(real_scores, dtype=np.float64)
    pred_real = real_scores >= threshold
    spoof_mask = y_true == 1
    if not np.any(spoof_mask):
        return {}
    if attack_types is None:
        return {"all_spoof": float(np.mean(pred_real[spoof_mask]))}
    attack_arr = np.asarray(list(attack_types))
    results: Dict[str, float] = {}
    for atk in sorted(set(attack_arr[spoof_mask].tolist())):
        mask = spoof_mask & (attack_arr == atk)
        if np.any(mask):
            results[str(atk)] = float(np.mean(pred_real[mask]))
    return results


def compute_tpr_at_fars(
    y_true: np.ndarray,
    real_scores: np.ndarray,
    target_fars: Iterable[float] = (1e-1, 1e-2, 1e-3, 1e-4),
) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    real_scores = np.asarray(real_scores, dtype=np.float64)
    y_bona = (y_true == 0).astype(int)
    if len(np.unique(y_bona)) < 2:
        return {f"tpr@far={far:.0e}": 0.0 for far in target_fars}
    fpr, tpr, _ = roc_curve(y_bona, real_scores, pos_label=1)
    out: Dict[str, float] = {}
    for far in target_fars:
        valid = np.where(fpr <= far)[0]
        if len(valid) > 0:
            tpr_val = float(tpr[valid[-1]])
        else:
            tpr_val = float(np.interp(far, fpr, tpr))
        out[f"tpr@far={far:.0e}"] = tpr_val
    return out


def compute_apcer_at_bpcers(
    y_true: np.ndarray,
    real_scores: np.ndarray,
    target_bpcers: Iterable[float] = (0.01, 0.05, 0.10),
    attack_types: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, object]]:
    y_true = np.asarray(y_true).astype(int)
    real_scores = np.asarray(real_scores, dtype=np.float64)
    bona_mask = y_true == 0
    spoof_mask = y_true == 1

    out: Dict[str, Dict[str, object]] = {}
    if not np.any(bona_mask) or not np.any(spoof_mask):
        for b in target_bpcers:
            out[f"bpcer={b:.2f}"] = {
                "target_bpcer": float(b),
                "actual_bpcer": 0.0,
                "threshold": 0.5,
                "apcer_overall": 0.0,
                "apcer_max": 0.0,
                "per_attack_apcer": {},
            }
        return out

    real_sorted = np.sort(real_scores[bona_mask])
    n_real = len(real_sorted)
    for b in target_bpcers:
        k = int(np.floor(float(b) * n_real))
        k = min(max(k, 0), n_real - 1)
        thresh = float(real_sorted[k])
        actual_bpcer = float(np.mean(real_scores[bona_mask] < thresh))
        per_atk = compute_per_attack_apcer(y_true, real_scores, thresh, attack_types)
        apcer_overall = float(np.mean(real_scores[spoof_mask] >= thresh))
        apcer_max = max(per_atk.values()) if per_atk else apcer_overall
        out[f"bpcer={b:.2f}"] = {
            "target_bpcer": float(b),
            "actual_bpcer": actual_bpcer,
            "threshold": thresh,
            "apcer_overall": apcer_overall,
            "apcer_max": float(apcer_max),
            "per_attack_apcer": per_atk,
        }
    return out


def compute_iso_metrics(
    y_true: np.ndarray,
    real_scores: np.ndarray,
    threshold: Optional[float] = None,
    attack_types: Optional[Sequence[str]] = None,
    domains: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Compute complete ISO/IEC 30107-3 metrics plus optional per-domain Real BPCER."""
    y_true = np.asarray(y_true).astype(int)
    real_scores = np.asarray(real_scores, dtype=np.float64)
    y_bona = (y_true == 0).astype(int)
    bona_mask = y_true == 0
    spoof_mask = y_true == 1

    eer, eer_thresh = find_eer_threshold(y_true, real_scores)
    thresh = float(eer_thresh if threshold is None else threshold)

    bpcer = float(np.mean(real_scores[bona_mask] < thresh)) if np.any(bona_mask) else 0.0
    apcer_overall = (
        float(np.mean(real_scores[spoof_mask] >= thresh)) if np.any(spoof_mask) else 0.0
    )
    per_atk = compute_per_attack_apcer(y_true, real_scores, thresh, attack_types)
    apcer_max = max(per_atk.values()) if per_atk else apcer_overall
    acer = 0.5 * (apcer_max + bpcer)
    hter = 0.5 * (apcer_overall + bpcer)
    pred_spoof = (real_scores < thresh).astype(int)
    accuracy = float(np.mean(pred_spoof == y_true))

    if len(np.unique(y_bona)) >= 2:
        roc_auc = float(roc_auc_score(y_bona, real_scores))
        pr_auc = float(average_precision_score(y_bona, real_scores))
    else:
        roc_auc = 0.0
        pr_auc = 0.0

    per_domain_bpcer: Dict[str, float] = {}
    if domains is not None and np.any(bona_mask):
        dom_arr = np.asarray(list(domains))
        for dom in sorted(set(dom_arr[bona_mask].tolist())):
            m = bona_mask & (dom_arr == dom)
            if np.any(m):
                per_domain_bpcer[str(dom)] = float(np.mean(real_scores[m] < thresh))

    return {
        "threshold": thresh,
        "eer_threshold": float(eer_thresh),
        "apcer_max": float(apcer_max),
        "apcer_overall": float(apcer_overall),
        "bpcer": float(bpcer),
        "acer": float(acer),
        "hter": float(hter),
        "eer": float(eer),
        "accuracy": float(accuracy),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "per_attack_apcer": per_atk,
        "per_domain_bpcer": per_domain_bpcer,
        "tpr_at_far": compute_tpr_at_fars(y_true, real_scores),
        "apcer_at_bpcer": compute_apcer_at_bpcers(
            y_true, real_scores, attack_types=attack_types
        ),
        "num_samples": int(len(y_true)),
        "num_real": int(np.sum(bona_mask)),
        "num_spoof": int(np.sum(spoof_mask)),
    }
