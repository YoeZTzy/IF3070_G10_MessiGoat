import numpy as np

from .encoding import is_missing_value, to_float_column
from .splitting import route_categorical_branch, route_numeric_fractional

# Ref: Landwehr, Hall, & Frank (2005), Logistic Model Trees


def sigmoid(eta):
    clipped = np.clip(eta, -30.0, 30.0)
    return np.exp(-np.logaddexp(0.0, -clipped))


def _logistic_objective(Z_aug, y, weights, theta, theta_prior, reg_diag):
    eta = np.clip(Z_aug @ theta, -30.0, 30.0)
    nll = float(np.dot(weights, np.logaddexp(0.0, eta) - y * eta))
    diff = theta - theta_prior
    return nll + 0.5 * float(np.dot(reg_diag * diff, diff))


def _solve_newton_step(Z_aug, s, grad, reg_diag, use_dual):
    n_samples, d = Z_aug.shape
    r = reg_diag + 1e-5
    sqrt_s = np.sqrt(np.maximum(s, 0.0))

    if use_dual and n_samples < d:
        # Identitas Woodbury agar ukuran sistem n x n saat fitur > sampel
        inv_r = 1.0 / r
        ag = inv_r * grad
        Z_s = Z_aug * sqrt_s[:, None]
        Z_sr = Z_s * inv_r[None, :]
        M = Z_sr @ Z_s.T
        diag = np.arange(n_samples)
        M[diag, diag] += 1.0
        rhs = Z_s @ ag
        try:
            u = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            M[diag, diag] += 1e-4
            try:
                u = np.linalg.solve(M, rhs)
            except np.linalg.LinAlgError:
                u, _, _, _ = np.linalg.lstsq(M, rhs, rcond=None)
        return ag - Z_sr.T @ u

    z_weighted = Z_aug * sqrt_s[:, None]
    hess = z_weighted.T @ z_weighted
    diag_idx = np.arange(d)
    hess[diag_idx, diag_idx] += r
    try:
        return np.linalg.solve(hess, grad)
    except np.linalg.LinAlgError:
        hess[diag_idx, diag_idx] += 1e-3
        try:
            return np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            delta, _, _, _ = np.linalg.lstsq(hess, grad, rcond=None)
            return delta


def fit_logistic_irls(Z_aug, y, weights, theta_prior, reg_diag, max_iter, use_dual=False):
    # Ref: Landwehr, Hall, & Frank (2005), Logistic Model Trees
    theta = theta_prior.copy()
    obj = _logistic_objective(Z_aug, y, weights, theta, theta_prior, reg_diag)

    for _ in range(max_iter):
        eta = np.clip(Z_aug @ theta, -30.0, 30.0)
        p = np.exp(-np.logaddexp(0.0, -eta))
        grad = Z_aug.T @ (weights * (p - y)) + reg_diag * (theta - theta_prior)
        s = weights * p * (1.0 - p)
        delta = _solve_newton_step(Z_aug, s, grad, reg_diag, use_dual=use_dual)

        dir_deriv = float(np.dot(grad, delta))
        if not np.isfinite(dir_deriv) or dir_deriv <= 1e-12:
            break

        step = 1.0
        accepted = False
        for _ in range(8):
            cand = theta - step * delta
            cand_obj = _logistic_objective(Z_aug, y, weights, cand, theta_prior, reg_diag)
            if np.isfinite(cand_obj) and cand_obj <= obj - 1e-4 * step * dir_deriv:
                theta, obj, accepted = cand, cand_obj, True
                break
            step *= 0.5

        if not accepted or step * float(np.max(np.abs(delta))) < 1e-4:
            break

    return theta[:-1].copy(), float(theta[-1])


def is_lmt_numeric_or_binary(col_arr):
    kind = col_arr.dtype.kind
    if kind in ("i", "u", "f", "b"):
        return True
    if kind in ("U", "S"):
        return False
    has_valid = False
    for v in col_arr:
        if is_missing_value(v):
            continue
        has_valid = True
        if not isinstance(v, (bool, np.bool_, int, float, np.integer, np.floating)):
            return False
    return has_valid


def prepare_lmt_matrix(model, raw_cols, n_rows, fitting):
    if fitting:
        model.lmt_feature_indices_ = [
            j for j, col in enumerate(raw_cols) if is_lmt_numeric_or_binary(col)
        ]
    d = len(model.lmt_feature_indices_)
    if d == 0:
        if fitting:
            model.lmt_medians_ = np.zeros(0, dtype=np.float64)
            model.lmt_means_ = np.zeros(0, dtype=np.float64)
            model.lmt_stds_ = np.zeros(0, dtype=np.float64)
        return np.zeros((n_rows, 0), dtype=np.float64)

    mat = np.column_stack([to_float_column(raw_cols[j]) for j in model.lmt_feature_indices_])
    if fitting:
        medians = np.zeros(d, dtype=np.float64)
        valid_cols = ~np.all(np.isnan(mat), axis=0)
        if np.any(valid_cols):
            medians[valid_cols] = np.nanmedian(mat[:, valid_cols], axis=0)
        nan_pos = np.isnan(mat)
        if np.any(nan_pos):
            mat[nan_pos] = np.take(medians, np.where(nan_pos)[1])
        means = np.mean(mat, axis=0)
        stds = np.std(mat, axis=0)
        safe_stds = np.where(stds <= 1e-12, 1.0, stds)
        Z = np.where(stds <= 1e-12, 0.0, np.clip((mat - means) / safe_stds, -10.0, 10.0))
        model.lmt_medians_ = medians
        model.lmt_means_ = means
        model.lmt_stds_ = np.where(stds <= 1e-12, 0.0, stds)
        return np.ascontiguousarray(Z, dtype=np.float64)

    nan_pos = np.isnan(mat)
    if np.any(nan_pos):
        mat[nan_pos] = np.take(model.lmt_medians_, np.where(nan_pos)[1])
    safe_stds = np.where(model.lmt_stds_ <= 0.0, 1.0, model.lmt_stds_)
    Z = np.where(
        model.lmt_stds_ <= 0.0, 0.0, np.clip((mat - model.lmt_means_) / safe_stds, -10.0, 10.0)
    )
    return np.ascontiguousarray(Z, dtype=np.float64)


def fit_lmt_models(model, cols, Z, y, root_idx, root_weights):
    d = Z.shape[1]
    if d == 0 or model.root_ is None:
        return
    Z_aug_all = np.ascontiguousarray(np.hstack((Z, np.ones((Z.shape[0], 1), dtype=np.float64))))
    root_reg_diag = np.full(d + 1, model.root_reg, dtype=np.float64)
    root_reg_diag[-1] = 0.0
    child_reg_diag = np.full(d + 1, model.leaf_reg, dtype=np.float64)

    def recurse(node, idx, weights, parent_theta, is_root):
        w_total = float(weights.sum())
        if is_root:
            prior = np.zeros(d + 1, dtype=np.float64)
            w_node, b_node = fit_logistic_irls(
                Z_aug_all[idx], y[idx], weights, prior, root_reg_diag,
                model.leaf_max_iter, use_dual=model.leaf_use_dual,
            )
        elif w_total >= model.min_samples_leaf and idx.size > 0:
            w_node, b_node = fit_logistic_irls(
                Z_aug_all[idx], y[idx], weights, parent_theta, child_reg_diag,
                model.leaf_max_iter, use_dual=model.leaf_use_dual,
            )
        else:
            w_node, b_node = parent_theta[:-1].copy(), float(parent_theta[-1])

        if node.is_leaf:
            node.leaf_w = w_node
            node.leaf_b = b_node
            return

        cur_theta = np.empty(d + 1, dtype=np.float64)
        cur_theta[:-1] = w_node
        cur_theta[-1] = b_node
        feat_idx = node.feature_idx

        if node.is_numeric:
            p_left, p_right = node.branch_probs
            l_idx, l_w, r_idx, r_w = route_numeric_fractional(
                cols[feat_idx][idx], idx, weights, node.threshold, p_left, p_right
            )
            recurse(node.left, l_idx, l_w, cur_theta, False)
            recurse(node.right, r_idx, r_w, cur_theta, False)
            return

        codes = cols[feat_idx][idx]
        vocab = model.cat_vocab_.get(feat_idx, {})
        miss_mask = codes < 0
        has_miss = bool(np.any(miss_mask))
        miss_idx = idx[miss_mask] if has_miss else None
        miss_w = weights[miss_mask] if has_miss else None

        for key, child in node.children.items():
            c_idx, c_w = route_categorical_branch(
                codes, idx, weights, vocab.get(key, -999), node.branch_probs.get(key, 0.0),
                has_miss, miss_idx, miss_w,
            )
            recurse(child, c_idx, c_w, cur_theta, False)

    recurse(model.root_, root_idx, root_weights, None, True)
