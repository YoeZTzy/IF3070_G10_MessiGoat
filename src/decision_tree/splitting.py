import math

import numpy as np

# Ref: Quinlan (1993), C4.5: Programs for Machine Learning
# Ref: Cieslak et al. (2012), Hellinger Distance Decision Trees


def binary_entropy(w1, w_tot):
    if w_tot <= 0.0:
        return 0.0
    p1 = w1 / w_tot
    if p1 <= 0.0 or p1 >= 1.0:
        return 0.0
    p0 = 1.0 - p1
    return -(p1 * math.log2(p1) + p0 * math.log2(p0))


def binary_entropy_vec(w1, w_tot):
    p1 = np.divide(w1, w_tot, out=np.zeros_like(w_tot, dtype=np.float64), where=w_tot > 0.0)
    p0 = 1.0 - p1
    h = np.zeros_like(p1, dtype=np.float64)
    m1 = p1 > 0.0
    m0 = p0 > 0.0
    h[m1] -= p1[m1] * np.log2(p1[m1])
    h[m0] -= p0[m0] * np.log2(p0[m0])
    return h


def route_numeric_fractional(vals, idx, weights, threshold, p_left, p_right):
    miss_mask = np.isnan(vals)
    known_mask = ~miss_mask
    left_mask = known_mask & (vals <= threshold)
    right_mask = known_mask & (vals > threshold)
    if np.any(miss_mask):
        miss_idx = idx[miss_mask]
        miss_w = weights[miss_mask]
        l_idx = np.concatenate((idx[left_mask], miss_idx))
        l_w = np.concatenate((weights[left_mask], miss_w * p_left))
        r_idx = np.concatenate((idx[right_mask], miss_idx))
        r_w = np.concatenate((weights[right_mask], miss_w * p_right))
        keep_l = l_w > 1e-12
        keep_r = r_w > 1e-12
        return l_idx[keep_l], l_w[keep_l], r_idx[keep_r], r_w[keep_r]
    return idx[left_mask], weights[left_mask], idx[right_mask], weights[right_mask]


def route_categorical_branch(codes, idx, weights, target_code, p_branch, has_miss, miss_idx, miss_w):
    match_mask = codes == target_code
    if has_miss and p_branch > 0.0:
        c_idx = np.concatenate((idx[match_mask], miss_idx))
        c_w = np.concatenate((weights[match_mask], miss_w * p_branch))
        keep = c_w > 1e-12
        return c_idx[keep], c_w[keep]
    return idx[match_mask], weights[match_mask]


def best_numeric_split(col_vals, idx, y_sub, w_sub, w_total, feat_idx, criterion, min_samples_leaf, min_gain):
    vals = col_vals[idx]
    known_mask = ~np.isnan(vals)
    if int(np.count_nonzero(known_mask)) < 2:
        return None

    v_k, w_k, y_k = vals[known_mask], w_sub[known_mask], y_sub[known_mask]
    w_known = float(w_k.sum())
    if w_known <= 1e-12:
        return None
    w1_known = float(np.dot(w_k, y_k))
    w0_known = w_known - w1_known
    if w1_known <= 1e-12 or w0_known <= 1e-12 or float(v_k.min()) == float(v_k.max()):
        return None

    order = np.argsort(v_k, kind="mergesort")
    v_s, w_s, y_s = v_k[order], w_k[order], y_k[order]
    diff_idx = np.flatnonzero(v_s[1:] > v_s[:-1])
    if diff_idx.size == 0:
        return None

    cum_w = np.cumsum(w_s)
    cum_w1 = np.cumsum(w_s * y_s)
    w_left = cum_w[diff_idx]
    w_right = w_known - w_left
    scale = w_total / w_known
    valid = (
        (w_left > 1e-12)
        & (w_right > 1e-12)
        & (w_left * scale >= min_samples_leaf)
        & (w_right * scale >= min_samples_leaf)
    )
    if not np.any(valid):
        return None

    diff_idx = diff_idx[valid]
    w_left = w_left[valid]
    w_right = w_right[valid]
    w1_left = cum_w1[diff_idx]
    w1_right = w1_known - w1_left

    if criterion == "hellinger":
        w0_left = np.maximum(w_left - w1_left, 0.0)
        w0_right = np.maximum(w_right - w1_right, 0.0)
        term_l = np.sqrt(np.maximum(w1_left, 0.0) / w1_known) - np.sqrt(w0_left / w0_known)
        term_r = np.sqrt(np.maximum(w1_right, 0.0) / w1_known) - np.sqrt(w0_right / w0_known)
        scores = (w_known / w_total) * np.sqrt(term_l * term_l + term_r * term_r)
        best_pos = int(np.argmax(scores))
        best_score = float(scores[best_pos])
        if best_score <= min_gain:
            return None
        best_gain = best_ratio = best_score
    else:
        h_known = binary_entropy(w1_known, w_known)
        if h_known <= 1e-12:
            return None
        h_left = binary_entropy_vec(w1_left, w_left)
        h_right = binary_entropy_vec(w1_right, w_right)
        h_after = (w_left * h_left + w_right * h_right) / w_known
        gains = (w_known / w_total) * (h_known - h_after)
        best_pos = int(np.argmax(gains))
        best_gain = float(gains[best_pos])
        if best_gain <= min_gain:
            return None
        if criterion == "entropy":
            best_ratio = best_gain
        else:
            wl_b, wr_b = float(w_left[best_pos]), float(w_right[best_pos])
            w_miss = max(0.0, w_total - w_known)
            pl, pr = wl_b / w_total, wr_b / w_total
            split_info = -(pl * math.log2(pl) + pr * math.log2(pr))
            if w_miss > 1e-12:
                pm = w_miss / w_total
                split_info -= pm * math.log2(pm)
            if split_info <= 1e-12:
                return None
            best_ratio = best_gain / split_info

    wl_best, wr_best = float(w_left[best_pos]), float(w_right[best_pos])
    split_i = int(diff_idx[best_pos])
    v_lo, v_hi = float(v_s[split_i]), float(v_s[split_i + 1])
    thr = 0.5 * (v_lo + v_hi)
    if thr >= v_hi:
        thr = v_lo

    return {
        "feature_idx": feat_idx,
        "is_numeric": True,
        "threshold": thr,
        "gain": best_gain,
        "gain_ratio": best_ratio,
        "branch_probs": [wl_best / w_known, wr_best / w_known],
    }


def best_categorical_split(col_codes, idx, y_sub, w_sub, w_total, feat_idx, n_cats, criterion, min_samples_leaf, min_gain):
    if n_cats < 2:
        return None
    codes = col_codes[idx]
    known_mask = codes >= 0
    if not np.any(known_mask):
        return None

    c_k, w_k, y_k = codes[known_mask], w_sub[known_mask], y_sub[known_mask]
    w_known = float(w_k.sum())
    if w_known <= 1e-12:
        return None
    w1_known = float(np.dot(w_k, y_k))
    w0_known = w_known - w1_known
    if w1_known <= 1e-12 or w0_known <= 1e-12:
        return None

    counts_w = np.bincount(c_k, weights=w_k, minlength=n_cats)
    counts_w1 = np.bincount(c_k, weights=w_k * y_k, minlength=n_cats)
    active = np.flatnonzero(counts_w > 1e-12)
    if active.size < 2:
        return None

    w_act, w1_act = counts_w[active], counts_w1[active]
    if int(np.count_nonzero(w_act * (w_total / w_known) >= min_samples_leaf)) < 2:
        return None

    if criterion == "hellinger":
        w0_act = np.maximum(w_act - w1_act, 0.0)
        diff = np.sqrt(np.maximum(w1_act, 0.0) / w1_known) - np.sqrt(w0_act / w0_known)
        score = (w_known / w_total) * math.sqrt(float(np.dot(diff, diff)))
        if score <= min_gain:
            return None
        gain = ratio = score
    else:
        h_known = binary_entropy(w1_known, w_known)
        if h_known <= 1e-12:
            return None
        h_act = binary_entropy_vec(w1_act, w_act)
        h_after = float(np.dot(w_act, h_act) / w_known)
        gain = (w_known / w_total) * (h_known - h_after)
        if gain <= min_gain:
            return None
        if criterion == "entropy":
            ratio = gain
        else:
            p_act = w_act / w_total
            split_info = float(-np.sum(p_act * np.log2(p_act)))
            w_miss = max(0.0, w_total - w_known)
            if w_miss > 1e-12:
                pm = w_miss / w_total
                split_info -= pm * math.log2(pm)
            if split_info <= 1e-12:
                return None
            ratio = gain / split_info

    return {
        "feature_idx": feat_idx,
        "is_numeric": False,
        "active_codes": active,
        "gain": gain,
        "gain_ratio": ratio,
        "branch_probs": (w_act / w_known).tolist(),
    }
