import numpy as np

# Ref: Williams & Seeger (2001), Nystrom Method for Kernel Approximation
# Ref: Goldberger et al. (2004), Neighbourhood Components Analysis
# Ref: Arthur & Vassilvitskii (2007), k-means++
# Ref: Rahimi & Recht / Laplacian Kernel for Tabular Data
# Ref: Acklam (2003), Inverse Normal CDF Approximation


def standardize_clip(mat, means, stds):
    safe_sd = np.where(stds <= 1e-12, 1.0, stds)
    return np.where(stds <= 1e-12, 0.0, np.clip((mat - means) / safe_sd, -10.0, 10.0))


def norm_ppf(p):
    # Ref: Acklam (2003), Inverse Normal CDF Approximation
    a = (
        -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
        1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
        6.680131188771972e01, -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
        -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00,
    )
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)

    arr = np.asarray(p, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    valid = ~np.isnan(arr)
    if not np.any(valid):
        return out

    pv = np.clip(arr[valid], 1e-4, 1.0 - 1e-4)
    res = np.empty(pv.shape, dtype=np.float64)
    p_low, p_high = 0.02425, 1.0 - 0.02425
    low_m = pv < p_low
    high_m = pv > p_high
    mid_m = (~low_m) & (~high_m)

    if np.any(low_m):
        q = np.sqrt(-2.0 * np.log(pv[low_m]))
        num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        res[low_m] = num / den

    if np.any(mid_m):
        q = pv[mid_m] - 0.5
        r = q * q
        num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        den = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        res[mid_m] = num / den

    if np.any(high_m):
        q = np.sqrt(-2.0 * np.log(1.0 - pv[high_m]))
        num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        res[high_m] = -(num / den)

    out[valid] = res
    return out


def _softmax_rows(logits):
    mass = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return mass / np.sum(mass, axis=1, keepdims=True)


def learn_nca_l1_weights(Z, y_arr, seed, steps=240, lr=0.035, n_query=48, n_ref=320):
    # Ref: Goldberger et al. (2004), Neighbourhood Components Analysis
    rng = np.random.default_rng(seed)
    n, d = Z.shape
    if n < 4 or np.unique(y_arr).size < 2:
        return np.ones(d, dtype=np.float64)

    first, second = rng.integers(n, size=(2, 1024))
    d_init = np.abs(Z[first] - Z[second]).sum(axis=1)
    tau = max(float(np.median(d_init)) / 12.0, 1e-8)

    log_w = np.zeros(d, dtype=np.float64)
    moment = np.zeros(d, dtype=np.float64)
    variance = np.zeros(d, dtype=np.float64)
    q_size = min(n_query, n // 3)
    batch_size = min(n, q_size + n_ref)

    for step in range(1, steps + 1):
        batch = rng.choice(n, size=batch_size, replace=False)
        q_idx, r_idx = batch[:q_size], batch[q_size:]
        same = y_arr[q_idx, None] == y_arr[r_idx]
        valid = same.any(axis=1)
        if not np.any(valid):
            continue
        delta = np.abs(Z[q_idx[valid], None, :] - Z[r_idx])
        same = same[valid]
        w = np.exp(log_w)
        scores = -np.einsum("qrf,f->qr", delta, w) / tau
        p_same = _softmax_rows(np.where(same, scores, -np.inf))
        p_all = _softmax_rows(scores)
        diff = p_same - p_all
        grad = np.einsum("qr,qrf->f", diff, delta) * w / (len(diff) * tau)
        grad += 0.001 * log_w
        moment = 0.9 * moment + 0.1 * grad
        variance = 0.999 * variance + 0.001 * (grad * grad)
        m_hat = moment / (1.0 - 0.9 ** step)
        v_hat = variance / (1.0 - 0.999 ** step)
        log_w = np.clip(log_w - lr * m_hat / (np.sqrt(v_hat) + 1e-8), -5.0, 5.0)

    return np.exp(log_w)


def abs_corr_with_y(mat, y_arr):
    yc = y_arr - float(np.mean(y_arr))
    ynorm = float(np.linalg.norm(yc))
    if ynorm <= 1e-12:
        return np.zeros(mat.shape[1], dtype=np.float64)
    mc = mat - np.mean(mat, axis=0)
    denom = np.linalg.norm(mc, axis=0) * ynorm
    corr = np.divide(mc.T @ yc, denom, out=np.zeros(mat.shape[1], dtype=np.float64), where=denom > 1e-12)
    return np.abs(corr)


def univariate_auc_numpy(x, y_arr):
    mask = ~np.isnan(x)
    if int(np.count_nonzero(mask)) < 2:
        return 0.5
    xv, yv = x[mask], y_arr[mask]
    n1 = int(np.count_nonzero(yv == 1.0))
    n0 = int(yv.size - n1)
    if n1 == 0 or n0 == 0:
        return 0.5
    order = np.argsort(xv, kind="mergesort")
    xs, ys = xv[order], yv[order]
    edges = np.flatnonzero(np.concatenate(([True], xs[1:] != xs[:-1], [True])))
    starts, ends = edges[:-1], edges[1:]
    avg_ranks = 0.5 * (starts + ends - 1) + 1.0
    ranks = np.repeat(avg_ranks, ends - starts)
    return (float(np.sum(ranks[ys == 1.0])) - n1 * (n1 + 1.0) * 0.5) / (n1 * n0)


def quick_l2_logistic_weights(Z, y_arr, reg=5.0, n_iter=15):
    n, d = Z.shape
    Z_aug = np.hstack((Z, np.ones((n, 1), dtype=np.float64)))
    theta = np.zeros(d + 1, dtype=np.float64)
    reg_diag = np.full(d + 1, float(reg), dtype=np.float64)
    reg_diag[-1] = 0.0
    diag_idx = np.arange(d + 1)
    for _ in range(n_iter):
        eta = np.clip(Z_aug @ theta, -30.0, 30.0)
        p = np.exp(-np.logaddexp(0.0, -eta))
        grad = Z_aug.T @ (p - y_arr) + reg_diag * theta
        zw = Z_aug * np.sqrt(np.maximum(p * (1.0 - p), 0.0))[:, None]
        hess = zw.T @ zw
        hess[diag_idx, diag_idx] += reg_diag + 1e-5
        try:
            delta = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            delta, _, _, _ = np.linalg.lstsq(hess, grad, rcond=None)
        if not np.isfinite(delta).all():
            break
        theta -= delta
        if float(np.max(np.abs(delta))) < 1e-4:
            break
    return np.nan_to_num(np.abs(theta[:-1]), nan=0.0, posinf=1.0, neginf=0.0)


def select_kmeanspp_landmarks(Z_w, m, rng, metric="l2"):
    # Ref: Arthur & Vassilvitskii (2007), k-means++
    n = Z_w.shape[0]
    m = min(m, n)
    first = int(rng.integers(0, n))
    chosen = [first]
    chosen_mask = np.zeros(n, dtype=bool)
    chosen_mask[first] = True

    if metric == "l1":
        d0 = np.abs(Z_w - Z_w[first]).sum(axis=1)
        min_d = d0 * d0
    else:
        z_norm = np.sum(Z_w * Z_w, axis=1)
        min_d = np.maximum(z_norm + z_norm[first] - 2.0 * (Z_w @ Z_w[first]), 0.0)
    min_d[first] = 0.0

    for _ in range(1, m):
        total = float(min_d.sum())
        if not np.isfinite(total) or total <= 1e-12:
            rem = np.flatnonzero(~chosen_mask)
            need = m - len(chosen)
            if rem.size > 0 and need > 0:
                extra = rng.choice(rem, size=min(need, rem.size), replace=False)
                chosen.extend(int(i) for i in extra)
            break
        nxt = int(rng.choice(n, p=min_d / total))
        chosen.append(nxt)
        chosen_mask[nxt] = True
        if metric == "l1":
            nd = np.abs(Z_w - Z_w[nxt]).sum(axis=1)
            new_d = nd * nd
        else:
            new_d = np.maximum(z_norm + z_norm[nxt] - 2.0 * (Z_w @ Z_w[nxt]), 0.0)
        min_d = np.minimum(min_d, new_d)
        min_d[chosen_mask] = 0.0

    return Z_w[np.array(chosen, dtype=np.int64)].copy()


def pairwise_l1_chunked(A, B, chunk_size=32):
    # Ref: Rahimi & Recht / Laplacian Kernel for Tabular Data
    n, m = A.shape[0], B.shape[0]
    out = np.empty((n, m), dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        out[start:end] = np.abs(A[start:end, None, :] - B[None, :, :]).sum(axis=2)
    return out
