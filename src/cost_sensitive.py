import numpy as np


def evaluate_cost(y_true, p_phishing, threshold):
    y = np.asarray(y_true)
    p = np.asarray(p_phishing, dtype=float)

    if y.ndim != 1 or y.shape != p.shape or y.size == 0:
        raise ValueError("Label dan probabilitas harus berupa vektor dengan panjang yang sama.")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all():
        raise ValueError("Gunakan label 0/1 dan probabilitas yang berhingga.")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilitas harus berada di antara 0 dan 1.")

    actual = y == 1
    predicted = p >= threshold

    tp = int(np.count_nonzero(actual & predicted))
    fn = int(np.count_nonzero(actual & ~predicted))
    fp = int(np.count_nonzero(~actual & predicted))
    tn = int(np.count_nonzero(~actual & ~predicted))

    return {
        "threshold": float(threshold),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "biaya": 2 * fn + fp,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
    }


def choose_cost_threshold(y_val, p_val):
    p_val = np.asarray(p_val, dtype=float)
    evaluate_cost(y_val, p_val, threshold=0.5)

    all_negative = np.nextafter(p_val.max(), np.inf)
    thresholds = np.unique(np.r_[0.0, 0.5, p_val, all_negative])

    results = (evaluate_cost(y_val, p_val, t) for t in thresholds)
    best = min(
        results,
        key=lambda row: (row["biaya"], row["FN"], -row["threshold"]),
    )
    return best["threshold"]