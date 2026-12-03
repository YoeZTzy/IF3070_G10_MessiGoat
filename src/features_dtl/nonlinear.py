import numpy as np
import pandas as pd

from .domain import LOG_TRANSFORM_COLS
from .kernel import (
    abs_corr_with_y,
    learn_nca_l1_weights,
    pairwise_l1_chunked,
    quick_l2_logistic_weights,
    select_kmeanspp_landmarks,
    standardize_clip,
    univariate_auc_numpy,
)


def compute_rank_map(fe, df, fitting):
    if fitting:
        fe.rank_grids_ = {}
        log_names = {f"log_{c}" for c in LOG_TRANSFORM_COLS}
        for col in df.columns:
            if col in log_names or not pd.api.types.is_numeric_dtype(df[col]):
                continue
            vals = df[col].to_numpy(dtype=np.float64)
            valid = vals[~np.isnan(vals)]
            if valid.size == 0:
                continue
            uvals = np.unique(valid)
            if uvals.size <= 1 or (uvals.size <= 2 and set(uvals.tolist()).issubset({0.0, 1.0})):
                continue
            fe.rank_grids_[col] = np.sort(valid)

    rank_map = {}
    for col, grid in fe.rank_grids_.items():
        vals = df[col].to_numpy(dtype=np.float64)
        mask = ~np.isnan(vals)
        ranked = np.full(vals.shape, np.nan, dtype=np.float64)
        if np.any(mask):
            lo = np.searchsorted(grid, vals[mask], side="left")
            hi = np.searchsorted(grid, vals[mask], side="right")
            ranked[mask] = (lo + hi) / (2.0 * grid.size)
        rank_map[col] = ranked
    return rank_map


def build_standard_z_base(fe, base_df, fitting):
    work = base_df.copy()
    if fitting:
        num_all = [c for c in work.columns if pd.api.types.is_numeric_dtype(work[c])]
        med_s = work[num_all].median(numeric_only=True).fillna(0.0)
        fe.nca_std_medians_ = {c: float(med_s[c]) for c in num_all}
        work = work[num_all].fillna(fe.nca_std_medians_).astype(np.float64)

        bin_set = {c for c in num_all if set(work[c].unique()).issubset({0.0, 1.0})}
        cont_cols = [c for c in num_all if c not in bin_set]
        fe.nca_std_skewed_ = [
            c for c in cont_cols if float(work[c].min()) >= 0.0 and float(work[c].skew()) > 1.5
        ]
        for c in fe.nca_std_skewed_:
            work[c] = np.log1p(work[c].clip(lower=0.0))

        low_s = work[cont_cols].quantile(0.005) if cont_cols else pd.Series(dtype=float)
        high_s = work[cont_cols].quantile(0.995) if cont_cols else pd.Series(dtype=float)
        fe.nca_std_clip_lows_ = {c: float(low_s[c]) for c in cont_cols}
        fe.nca_std_clip_highs_ = {c: float(high_s[c]) for c in cont_cols}
        for c in cont_cols:
            work[c] = work[c].clip(lower=fe.nca_std_clip_lows_[c], upper=fe.nca_std_clip_highs_[c])

        keep = [c for c in num_all if float(work[c].std(ddof=0)) > 1e-12]
        if len(keep) > 1:
            corr_mat = work[keep].corr().abs().to_numpy()
            drop_idx = set()
            for i in range(len(keep)):
                if i in drop_idx:
                    continue
                for j in range(i + 1, len(keep)):
                    if corr_mat[i, j] > 0.95:
                        drop_idx.add(j)
            keep = [c for idx, c in enumerate(keep) if idx not in drop_idx]
        fe.nca_std_cols_ = keep
        mat = work[fe.nca_std_cols_].to_numpy(dtype=np.float64, copy=True)
        fe.rbf_means_ = np.mean(mat, axis=0)
        fe.rbf_stds_ = np.std(mat, axis=0)
    else:
        work = work[fe.nca_std_cols_].copy()
        for c in fe.nca_std_cols_:
            work[c] = work[c].fillna(fe.nca_std_medians_[c]).astype(np.float64)
        for c in fe.nca_std_skewed_:
            if c in work.columns:
                work[c] = np.log1p(work[c].clip(lower=0.0))
        for c, lo in fe.nca_std_clip_lows_.items():
            if c in work.columns:
                work[c] = work[c].clip(lower=lo, upper=fe.nca_std_clip_highs_[c])
        mat = work[fe.nca_std_cols_].to_numpy(dtype=np.float64, copy=True)

    return standardize_clip(mat, fe.rbf_means_, fe.rbf_stds_), list(fe.nca_std_cols_)


def build_rank_z_base(fe, df, rank_for_base, fitting):
    if fitting:
        fe.rbf_rank_cols_ = list(fe.rank_grids_.keys())
        rank_set = set(fe.rbf_rank_cols_)
        fe.rbf_binary_cols_ = [
            c for c in df.columns
            if c not in rank_set
            and pd.api.types.is_numeric_dtype(df[c])
            and set(df[c].dropna().unique()).issubset({0, 1, 0.0, 1.0})
            and df[c].nunique(dropna=True) > 1
        ]

    blocks, col_names = [], []
    if fe.rbf_binary_cols_:
        bin_mat = df[fe.rbf_binary_cols_].to_numpy(dtype=np.float64, copy=True)
        if fitting:
            med = np.nanmedian(bin_mat, axis=0)
            fe.rbf_bin_medians_ = np.where(np.isnan(med), 0.0, med)
        nan_pos = np.isnan(bin_mat)
        if np.any(nan_pos):
            bin_mat[nan_pos] = np.take(fe.rbf_bin_medians_, np.where(nan_pos)[1])
        blocks.append(bin_mat)
        col_names.extend(fe.rbf_binary_cols_)

    if fe.rbf_rank_cols_:
        rank_mat = np.column_stack([rank_for_base[c] for c in fe.rbf_rank_cols_]).astype(np.float64)
        nan_pos = np.isnan(rank_mat)
        if np.any(nan_pos):
            rank_mat[nan_pos] = 0.0 if fe.use_rank_gauss else 0.5
        blocks.append(rank_mat)
        col_names.extend(fe.rbf_rank_cols_)

    if not blocks:
        return np.zeros((len(df), 0), dtype=np.float64), []

    base_mat = np.hstack(blocks)
    if fitting:
        fe.rbf_means_ = np.mean(base_mat, axis=0)
        fe.rbf_stds_ = np.std(base_mat, axis=0)
    return standardize_clip(base_mat, fe.rbf_means_, fe.rbf_stds_), col_names


def build_rbf_features(fe, df, base_df, rank_for_base, y_arr, fitting):
    n_rows = len(df)
    mode = fe._resolve_rbf_weight_mode()
    if mode == "nca" and fe.nca_base_scaling == "standard":
        Z_base, z_names = build_standard_z_base(fe, base_df, fitting=fitting)
    else:
        Z_base, z_names = build_rank_z_base(fe, df, rank_for_base, fitting=fitting)

    if fitting:
        fe.rbf_z_col_names_ = z_names
    if Z_base.shape[1] == 0:
        return {}, Z_base

    if fitting:
        if y_arr is not None and mode == "nca":
            fe.rbf_col_weights_ = learn_nca_l1_weights(
                Z_base, y_arr, seed=fe.random_state, steps=240, lr=0.035, n_query=48, n_ref=320
            )
        elif y_arr is not None and mode == "auc":
            scores = np.array(
                [abs(univariate_auc_numpy(Z_base[:, j], y_arr) - 0.5) for j in range(Z_base.shape[1])],
                dtype=np.float64,
            )
            w = np.maximum(scores, 0.02) ** fe.rbf_weight_power
            fe.rbf_col_weights_ = w / max(float(np.mean(w)), 1e-12)
        elif y_arr is not None and mode == "logistic":
            w = np.maximum(quick_l2_logistic_weights(Z_base, y_arr, reg=fe.rbf_weight_reg, n_iter=15), 0.02)
            fe.rbf_col_weights_ = w / max(float(np.mean(w)), 1e-12)
        elif y_arr is not None and mode == "corr":
            w = np.maximum(abs_corr_with_y(Z_base, y_arr), 0.05) ** 1.5
            fe.rbf_col_weights_ = w / max(float(np.mean(w)), 1e-12)
        else:
            fe.rbf_col_weights_ = np.ones(Z_base.shape[1], dtype=np.float64)

    Z_w = Z_base * fe.rbf_col_weights_
    if fitting:
        rng = np.random.default_rng(fe.random_state)
        lm_metric = "l1" if (mode == "nca" or fe.rbf_metric == "l1") else "l2"
        fe.rbf_landmarks_ = select_kmeanspp_landmarks(Z_w, fe.n_rbf_landmarks, rng, metric=lm_metric)

        s_n = min(600, n_rows)
        S = Z_w[rng.choice(n_rows, size=s_n, replace=False)]
        iu, ju = np.triu_indices(s_n, k=1)

        if fe.rbf_metric in ("l2", "both"):
            sn2 = np.sum(S * S, axis=1, keepdims=True)
            pos_d2 = np.maximum(sn2 + sn2.T - 2.0 * (S @ S.T), 0.0)[iu, ju]
            pos_d2 = pos_d2[pos_d2 > 0.0]
            fe.rbf_d_med_ = float(np.median(pos_d2)) if pos_d2.size > 0 else 1.0

        if fe.rbf_metric in ("l1", "both"):
            pos_l1 = pairwise_l1_chunked(S, S, chunk_size=32)[iu, ju]
            pos_l1 = pos_l1[pos_l1 > 0.0]
            fe.rbf_d_med_l1_ = float(np.median(pos_l1)) if pos_l1.size > 0 else 1.0

    L = fe.rbf_landmarks_
    kernel_cols = {}
    if fe.rbf_metric in ("l2", "both"):
        dist_sq = np.maximum(
            np.sum(Z_w * Z_w, axis=1, keepdims=True) + np.sum(L * L, axis=1) - 2.0 * (Z_w @ L.T), 0.0
        )
        denom = fe.rbf_d_med_ + 1e-8
        for ig, gamma in enumerate(fe.rbf_gammas):
            K = np.clip(np.nan_to_num(np.exp(-gamma * dist_sq / denom), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            for il in range(K.shape[1]):
                kernel_cols[f"rbf_g{ig}_l{il}"] = K[:, il]

    if fe.rbf_metric in ("l1", "both"):
        dist_l1 = pairwise_l1_chunked(Z_w, L, chunk_size=32)
        denom_l1 = fe.rbf_d_med_l1_ + 1e-8
        for ig, gamma in enumerate(fe.rbf_gammas):
            K = np.clip(np.nan_to_num(np.exp(-gamma * dist_l1 / denom_l1), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            for il in range(K.shape[1]):
                kernel_cols[f"lap_g{ig}_l{il}"] = K[:, il]

    return kernel_cols, Z_base


def build_pca_features(fe, df, fitting):
    if fitting:
        fe.pca_cols_ = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    mat = df[fe.pca_cols_].to_numpy(dtype=np.float64, copy=True)
    if fitting:
        med = np.nanmedian(mat, axis=0)
        fe.pca_medians_ = np.where(np.isnan(med), 0.0, med)
    nan_pos = np.isnan(mat)
    if np.any(nan_pos):
        mat[nan_pos] = np.take(fe.pca_medians_, np.where(nan_pos)[1])
    if fitting:
        fe.pca_means_ = np.mean(mat, axis=0)
        fe.pca_stds_ = np.std(mat, axis=0)
        Z = standardize_clip(mat, fe.pca_means_, fe.pca_stds_)
        k = min(fe.n_pca_components, Z.shape[0], Z.shape[1])
        _, _, vt = np.linalg.svd(Z, full_matrices=False)
        comps = vt[:k].T.copy()
        for j in range(k):
            if comps[int(np.argmax(np.abs(comps[:, j]))), j] < 0.0:
                comps[:, j] *= -1.0
        fe.pca_components_ = comps
    else:
        Z = standardize_clip(mat, fe.pca_means_, fe.pca_stds_)
    pcs = Z @ fe.pca_components_
    return pd.DataFrame(pcs, columns=[f"pca_{i + 1}" for i in range(pcs.shape[1])], index=df.index)
