import numpy as np
import pandas as pd

SENTINEL_COLS = ("usia_domain", "durasi_registrasi_domain")

SPECIAL_CHAR_COLS = (
    "jumlah_tanda_hubung",
    "jumlah_at",
    "jumlah_tanda_tanya",
    "jumlah_dan",
    "jumlah_sama_dengan",
    "jumlah_garis_bawah",
    "jumlah_tilde",
    "jumlah_persen",
    "jumlah_bintang",
    "jumlah_titik_dua",
    "jumlah_koma",
    "jumlah_titik_koma",
    "jumlah_dolar",
    "jumlah_spasi",
)

RISK_FLAG_COLS = (
    "alamat_ip",
    "token_https",
    "tld_di_path",
    "tld_di_subdomain",
    "subdomain_abnormal",
    "awalan_akhiran",
    "domain_acak",
    "layanan_pemendek",
    "merek_di_subdomain",
    "merek_di_path",
    "tld_mencurigakan",
    "judul_kosong",
    "domain_di_judul",
    "domain_terdaftar_whois",
    "catatan_dns",
    "indeks_google",
    "jumlah_garis_miring_ganda",
    "jumlah_tilde",
    "penggunaan_iframe",
    "ekstensi_path",
)

LOG_TRANSFORM_COLS = (
    "lalu_lintas_web",
    "usia_domain",
    "durasi_registrasi_domain",
    "jumlah_hyperlink",
    "panjang_url",
    "panjang_hostname",
    "panjang_kata_mentah",
    "kata_terpanjang_mentah",
    "kata_terpanjang_path",
    "jumlah_css_eksternal",
)


def _safe_log1p(series):
    vals = series.to_numpy(dtype=np.float64, copy=True)
    mask = ~np.isnan(vals)
    out = np.full(vals.shape, np.nan, dtype=np.float64)
    out[mask] = np.log1p(np.clip(vals[mask], 0.0, None))
    return out


def _safe_binary_flag(series, cond):
    vals = series.to_numpy(dtype=np.float64, copy=False)
    out = cond.astype(np.float64)
    if np.isnan(vals).any():
        out = np.where(np.isnan(vals), np.nan, out)
    return out


def _norm_ppf(p):
    # Ref: Acklam (2003), Inverse Normal CDF Approximation
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )

    arr = np.asarray(p, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    valid = ~np.isnan(arr)
    if not np.any(valid):
        return out

    pv = np.clip(arr[valid], 1e-4, 1.0 - 1e-4)
    res = np.empty(pv.shape, dtype=np.float64)

    p_low = 0.02425
    p_high = 1.0 - p_low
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
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    mass = np.exp(shifted)
    return mass / np.sum(mass, axis=1, keepdims=True)


def _learn_nca_l1_weights(Z, y_arr, seed, steps=240, lr=0.035, n_query=48, n_ref=320):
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
        q_idx = batch[:q_size]
        r_idx = batch[q_size:]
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


def _abs_corr_with_y(mat, y_arr):
    yc = y_arr - float(np.mean(y_arr))
    ynorm = float(np.linalg.norm(yc))
    if ynorm <= 1e-12:
        return np.zeros(mat.shape[1], dtype=np.float64)
    mc = mat - np.mean(mat, axis=0)
    mnorm = np.linalg.norm(mc, axis=0)
    denom = mnorm * ynorm
    corr = np.divide(
        mc.T @ yc,
        denom,
        out=np.zeros(mat.shape[1], dtype=np.float64),
        where=denom > 1e-12,
    )
    return np.abs(corr)


def _univariate_auc_numpy(x, y_arr):
    mask = ~np.isnan(x)
    if int(np.count_nonzero(mask)) < 2:
        return 0.5
    xv = x[mask]
    yv = y_arr[mask]
    n1 = int(np.count_nonzero(yv == 1.0))
    n0 = int(yv.size - n1)
    if n1 == 0 or n0 == 0:
        return 0.5
    order = np.argsort(xv, kind="mergesort")
    xs = xv[order]
    ys = yv[order]
    edges = np.flatnonzero(np.concatenate(([True], xs[1:] != xs[:-1], [True])))
    starts = edges[:-1]
    ends = edges[1:]
    avg_ranks = 0.5 * (starts + ends - 1) + 1.0
    ranks = np.repeat(avg_ranks, ends - starts)
    sum_r1 = float(np.sum(ranks[ys == 1.0]))
    return (sum_r1 - n1 * (n1 + 1.0) * 0.5) / (n1 * n0)


def _quick_l2_logistic_weights(Z, y_arr, reg=5.0, n_iter=15):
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
        s = p * (1.0 - p)
        zw = Z_aug * np.sqrt(np.maximum(s, 0.0))[:, None]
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


def _select_kmeanspp_landmarks(Z_w, m, rng, metric="l2"):
    # Ref: Arthur & Vassilvitskii (2007), k-means++
    n = Z_w.shape[0]
    m = min(m, n)
    first = int(rng.integers(0, n))
    chosen = [first]
    chosen_mask = np.zeros(n, dtype=bool)
    chosen_mask[first] = True

    if metric == "l1":
        min_d = np.abs(Z_w - Z_w[first]).sum(axis=1)
        min_d = min_d * min_d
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
            new_d = np.abs(Z_w - Z_w[nxt]).sum(axis=1)
            min_d = np.minimum(min_d, new_d * new_d)
            min_d[chosen_mask] = 0.0
        return Z_w[np.array(chosen, dtype=np.int64)].copy()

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
        new_d = np.maximum(z_norm + z_norm[nxt] - 2.0 * (Z_w @ Z_w[nxt]), 0.0)
        min_d = np.minimum(min_d, new_d)
        min_d[chosen_mask] = 0.0

    return Z_w[np.array(chosen, dtype=np.int64)].copy()


def _pairwise_l1_chunked(A, B, chunk_size=32):
    # Ref: Rahimi & Recht / Laplacian Kernel for Tabular Data
    n = A.shape[0]
    m = B.shape[0]
    out = np.empty((n, m), dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        out[start:end] = np.abs(A[start:end, None, :] - B[None, :, :]).sum(axis=2)
    return out


# Ref: Williams & Seeger (2001), Nystrom Method for Kernel Approximation
# Ref: Goldberger et al. (2004), Neighbourhood Components Analysis
# Ref: Arthur & Vassilvitskii (2007), k-means++
# Ref: Rahimi & Recht / Laplacian Kernel for Tabular Data
# Ref: Acklam (2003), Inverse Normal CDF Approximation
class DTLFeatureEngineer:
    def __init__(
        self,
        add_missing_flags=True,
        convert_sentinels=True,
        add_domain_features=True,
        add_log_transforms=True,
        add_interactions=True,
        add_rank_features=False,
        use_rank_gauss=False,
        add_spline_basis=False,
        spline_top_k=25,
        n_knots=4,
        add_pairwise_top_k=0,
        n_rbf_landmarks=0,
        rbf_gammas=(0.5, 1.5),
        rbf_metric="l2",
        rbf_use_feature_weights=False,
        rbf_weight_mode=None,
        rbf_weight_power=2.0,
        rbf_weight_reg=5.0,
        nca_base_scaling="standard",
        use_kernel_only_leaf=False,
        n_pca_components=0,
        random_state=42,
    ):
        if rbf_metric not in {"l2", "l1", "both"}:
            raise ValueError("Pilih rbf_metric: 'l2', 'l1', atau 'both'.")
        if nca_base_scaling not in {"standard", "rank"}:
            raise ValueError("Pilih nca_base_scaling: 'standard' atau 'rank'.")
        self.add_missing_flags = bool(add_missing_flags)
        self.convert_sentinels = bool(convert_sentinels)
        self.add_domain_features = bool(add_domain_features)
        self.add_log_transforms = bool(add_log_transforms)
        self.add_interactions = bool(add_interactions)
        self.add_rank_features = bool(add_rank_features)
        self.use_rank_gauss = bool(use_rank_gauss)
        self.add_spline_basis = bool(add_spline_basis)
        self.spline_top_k = int(spline_top_k)
        self.n_knots = int(n_knots)
        self.add_pairwise_top_k = int(add_pairwise_top_k)
        self.n_rbf_landmarks = int(n_rbf_landmarks)
        self.rbf_gammas = tuple(float(g) for g in rbf_gammas)
        self.rbf_metric = str(rbf_metric)
        self.rbf_use_feature_weights = bool(rbf_use_feature_weights)
        self.rbf_weight_mode = rbf_weight_mode
        self.rbf_weight_power = float(rbf_weight_power)
        self.rbf_weight_reg = float(rbf_weight_reg)
        self.nca_base_scaling = str(nca_base_scaling)
        self.use_kernel_only_leaf = bool(use_kernel_only_leaf)
        self.n_pca_components = int(n_pca_components)
        self.random_state = int(random_state)

        self.is_fitted_ = False
        self.raw_cols_ = []
        self.base_candidate_cols_ = []
        self.base_feature_names_ = []
        self.missing_cols_ = []
        self.sentinel_cols_ = []
        self.rank_grids_ = {}
        self.spline_cols_ = []
        self.spline_knots_ = np.zeros(0, dtype=np.float64)
        self.pairwise_cols_ = []
        self.pairwise_nonbinary_ = set()

        self.rbf_binary_cols_ = []
        self.rbf_rank_cols_ = []
        self.rbf_bin_medians_ = None
        self.nca_std_cols_ = []
        self.nca_std_medians_ = {}
        self.nca_std_skewed_ = []
        self.nca_std_clip_lows_ = {}
        self.nca_std_clip_highs_ = {}
        self.rbf_z_col_names_ = []
        self.rbf_means_ = None
        self.rbf_stds_ = None
        self.rbf_col_weights_ = None
        self.rbf_landmarks_ = None
        self.rbf_d_med_ = 1.0
        self.rbf_d_med_l1_ = 1.0

        self.pca_cols_ = []
        self.pca_medians_ = None
        self.pca_means_ = None
        self.pca_stds_ = None
        self.pca_components_ = None
        self.feature_names_ = []
        self.categorical_features_ = []
        self.numeric_features_ = []

    def _clean_input(self, df, fitting):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input harus berupa pandas DataFrame.")
        drop_cols = [c for c in ("id", "target") if c in df.columns]
        frame = df.drop(columns=drop_cols).copy()
        if fitting:
            self.raw_cols_ = list(frame.columns)
        else:
            missing = [c for c in self.raw_cols_ if c not in frame.columns]
            if missing:
                raise ValueError(f"Kolom berikut tidak ditemukan: {missing}")
            frame = frame[self.raw_cols_].copy()
        return frame

    def _compute_rank_map(self, df, fitting):
        if fitting:
            self.rank_grids_ = {}
            log_names = {f"log_{c}" for c in LOG_TRANSFORM_COLS}
            for col in df.columns:
                if col in log_names or not pd.api.types.is_numeric_dtype(df[col]):
                    continue
                vals = df[col].to_numpy(dtype=np.float64)
                valid = vals[~np.isnan(vals)]
                if valid.size == 0:
                    continue
                uvals = np.unique(valid)
                if uvals.size <= 2 and set(uvals.tolist()).issubset({0.0, 1.0}):
                    continue
                if uvals.size <= 1:
                    continue
                self.rank_grids_[col] = np.sort(valid)

        rank_map = {}
        for col, grid in self.rank_grids_.items():
            vals = df[col].to_numpy(dtype=np.float64)
            mask = ~np.isnan(vals)
            ranked = np.full(vals.shape, np.nan, dtype=np.float64)
            if np.any(mask):
                lo = np.searchsorted(grid, vals[mask], side="left")
                hi = np.searchsorted(grid, vals[mask], side="right")
                ranked[mask] = (lo + hi) / (2.0 * grid.size)
            rank_map[col] = ranked
        return rank_map

    def _resolve_rbf_weight_mode(self):
        if self.rbf_weight_mode is not None:
            return str(self.rbf_weight_mode)
        return "corr" if self.rbf_use_feature_weights else "none"

    def _build_standard_z_base(self, base_df, fitting):
        work = base_df.copy()
        if fitting:
            num_all = [c for c in work.columns if pd.api.types.is_numeric_dtype(work[c])]
            med_s = work[num_all].median(numeric_only=True).fillna(0.0)
            self.nca_std_medians_ = {c: float(med_s[c]) for c in num_all}
            work = work[num_all].fillna(self.nca_std_medians_).astype(np.float64)

            bin_set = {
                c for c in num_all if set(work[c].unique()).issubset({0.0, 1.0})
            }
            cont_cols = [c for c in num_all if c not in bin_set]
            self.nca_std_skewed_ = [
                c
                for c in cont_cols
                if float(work[c].min()) >= 0.0 and float(work[c].skew()) > 1.5
            ]
            for c in self.nca_std_skewed_:
                work[c] = np.log1p(work[c].clip(lower=0.0))

            low_s = work[cont_cols].quantile(0.005) if cont_cols else pd.Series(dtype=float)
            high_s = work[cont_cols].quantile(0.995) if cont_cols else pd.Series(dtype=float)
            self.nca_std_clip_lows_ = {c: float(low_s[c]) for c in cont_cols}
            self.nca_std_clip_highs_ = {c: float(high_s[c]) for c in cont_cols}
            for c in cont_cols:
                work[c] = work[c].clip(lower=self.nca_std_clip_lows_[c], upper=self.nca_std_clip_highs_[c])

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
            self.nca_std_cols_ = keep
            mat = work[self.nca_std_cols_].to_numpy(dtype=np.float64, copy=True)
            self.rbf_means_ = np.mean(mat, axis=0)
            self.rbf_stds_ = np.std(mat, axis=0)
        else:
            work = work[self.nca_std_cols_].copy()
            for c in self.nca_std_cols_:
                work[c] = work[c].fillna(self.nca_std_medians_[c]).astype(np.float64)
            for c in self.nca_std_skewed_:
                if c in work.columns:
                    work[c] = np.log1p(work[c].clip(lower=0.0))
            for c, lo in self.nca_std_clip_lows_.items():
                if c in work.columns:
                    work[c] = work[c].clip(lower=lo, upper=self.nca_std_clip_highs_[c])
            mat = work[self.nca_std_cols_].to_numpy(dtype=np.float64, copy=True)

        safe_sd = np.where(self.rbf_stds_ <= 1e-12, 1.0, self.rbf_stds_)
        Z_base = np.where(
            self.rbf_stds_ <= 1e-12,
            0.0,
            np.clip((mat - self.rbf_means_) / safe_sd, -10.0, 10.0),
        )
        return Z_base, list(self.nca_std_cols_)

    def _build_rank_z_base(self, df, rank_for_base, fitting):
        if fitting:
            self.rbf_rank_cols_ = list(self.rank_grids_.keys())
            rank_set = set(self.rbf_rank_cols_)
            self.rbf_binary_cols_ = [
                c
                for c in df.columns
                if c not in rank_set
                and pd.api.types.is_numeric_dtype(df[c])
                and set(df[c].dropna().unique()).issubset({0, 1, 0.0, 1.0})
                and df[c].nunique(dropna=True) > 1
            ]

        blocks = []
        col_names = []
        if self.rbf_binary_cols_:
            bin_mat = df[self.rbf_binary_cols_].to_numpy(dtype=np.float64, copy=True)
            if fitting:
                med = np.nanmedian(bin_mat, axis=0)
                self.rbf_bin_medians_ = np.where(np.isnan(med), 0.0, med)
            nan_pos = np.isnan(bin_mat)
            if np.any(nan_pos):
                bin_mat[nan_pos] = np.take(self.rbf_bin_medians_, np.where(nan_pos)[1])
            blocks.append(bin_mat)
            col_names.extend(self.rbf_binary_cols_)

        if self.rbf_rank_cols_:
            rank_mat = np.column_stack([rank_for_base[c] for c in self.rbf_rank_cols_]).astype(np.float64)
            nan_pos = np.isnan(rank_mat)
            if np.any(nan_pos):
                rank_mat[nan_pos] = 0.0 if self.use_rank_gauss else 0.5
            blocks.append(rank_mat)
            col_names.extend(self.rbf_rank_cols_)

        if not blocks:
            return np.zeros((len(df), 0), dtype=np.float64), []

        base_mat = np.hstack(blocks)
        if fitting:
            self.rbf_means_ = np.mean(base_mat, axis=0)
            self.rbf_stds_ = np.std(base_mat, axis=0)
        safe_sd = np.where(self.rbf_stds_ <= 1e-12, 1.0, self.rbf_stds_)
        Z_base = np.where(
            self.rbf_stds_ <= 1e-12,
            0.0,
            np.clip((base_mat - self.rbf_means_) / safe_sd, -10.0, 10.0),
        )
        return Z_base, col_names

    def _build_rbf_features(self, df, base_df, rank_for_base, y_arr, fitting):
        n_rows = len(df)
        mode = self._resolve_rbf_weight_mode()
        if mode == "nca" and self.nca_base_scaling == "standard":
            Z_base, z_names = self._build_standard_z_base(base_df, fitting=fitting)
        else:
            Z_base, z_names = self._build_rank_z_base(df, rank_for_base, fitting=fitting)

        if fitting:
            self.rbf_z_col_names_ = z_names

        if Z_base.shape[1] == 0:
            return {}, Z_base

        if fitting:
            if y_arr is not None and mode == "nca":
                self.rbf_col_weights_ = _learn_nca_l1_weights(
                    Z_base, y_arr, seed=self.random_state, steps=240, lr=0.035, n_query=48, n_ref=320
                )
            elif y_arr is not None and mode == "auc":
                scores = np.array(
                    [abs(_univariate_auc_numpy(Z_base[:, j], y_arr) - 0.5) for j in range(Z_base.shape[1])],
                    dtype=np.float64,
                )
                w = np.maximum(scores, 0.02) ** self.rbf_weight_power
                w = w / max(float(np.mean(w)), 1e-12)
                self.rbf_col_weights_ = w
            elif y_arr is not None and mode == "logistic":
                w_lr = _quick_l2_logistic_weights(
                    Z_base, y_arr, reg=self.rbf_weight_reg, n_iter=15
                )
                w = np.maximum(w_lr, 0.02)
                w = w / max(float(np.mean(w)), 1e-12)
                self.rbf_col_weights_ = w
            elif y_arr is not None and mode == "corr":
                corrs = _abs_corr_with_y(Z_base, y_arr)
                w = np.maximum(corrs, 0.05) ** 1.5
                w = w / max(float(np.mean(w)), 1e-12)
                self.rbf_col_weights_ = w
            else:
                self.rbf_col_weights_ = np.ones(Z_base.shape[1], dtype=np.float64)

        Z_w = Z_base * self.rbf_col_weights_

        if fitting:
            rng = np.random.default_rng(self.random_state)
            lm_metric = "l1" if (mode == "nca" or self.rbf_metric == "l1") else "l2"
            self.rbf_landmarks_ = _select_kmeanspp_landmarks(
                Z_w, self.n_rbf_landmarks, rng, metric=lm_metric
            )

            s_n = min(600, n_rows)
            s_idx = rng.choice(n_rows, size=s_n, replace=False)
            S = Z_w[s_idx]
            iu, ju = np.triu_indices(s_n, k=1)

            if self.rbf_metric in ("l2", "both"):
                sn2 = np.sum(S * S, axis=1, keepdims=True)
                pair_d2 = np.maximum(sn2 + sn2.T - 2.0 * (S @ S.T), 0.0)
                pos_d2 = pair_d2[iu, ju]
                pos_d2 = pos_d2[pos_d2 > 0.0]
                self.rbf_d_med_ = float(np.median(pos_d2)) if pos_d2.size > 0 else 1.0

            if self.rbf_metric in ("l1", "both"):
                pair_l1 = _pairwise_l1_chunked(S, S, chunk_size=32)
                pos_l1 = pair_l1[iu, ju]
                pos_l1 = pos_l1[pos_l1 > 0.0]
                self.rbf_d_med_l1_ = float(np.median(pos_l1)) if pos_l1.size > 0 else 1.0

        L = self.rbf_landmarks_
        kernel_cols = {}

        if self.rbf_metric in ("l2", "both"):
            z_norm = np.sum(Z_w * Z_w, axis=1, keepdims=True)
            l_norm = np.sum(L * L, axis=1)
            dist_sq = np.maximum(z_norm + l_norm - 2.0 * (Z_w @ L.T), 0.0)
            denom = self.rbf_d_med_ + 1e-8
            for ig, gamma in enumerate(self.rbf_gammas):
                K = np.exp(-gamma * dist_sq / denom)
                K = np.clip(np.nan_to_num(K, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
                for il in range(K.shape[1]):
                    kernel_cols[f"rbf_g{ig}_l{il}"] = K[:, il]

        if self.rbf_metric in ("l1", "both"):
            dist_l1 = _pairwise_l1_chunked(Z_w, L, chunk_size=32)
            denom_l1 = self.rbf_d_med_l1_ + 1e-8
            for ig, gamma in enumerate(self.rbf_gammas):
                K = np.exp(-gamma * dist_l1 / denom_l1)
                K = np.clip(np.nan_to_num(K, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
                for il in range(K.shape[1]):
                    kernel_cols[f"lap_g{ig}_l{il}"] = K[:, il]

        return kernel_cols, Z_base

    def _build_base_features(self, raw_df, y_arr, fitting):
        df = raw_df.copy()
        base_extra = {}

        if fitting:
            self.missing_cols_ = [c for c in df.columns if df[c].isna().any()]
            self.sentinel_cols_ = [c for c in SENTINEL_COLS if c in df.columns]

        neg_total = np.zeros(len(df), dtype=np.float64)
        for col in self.sentinel_cols_:
            neg_mask = df[col].to_numpy(dtype=np.float64) < 0.0
            neg_total += neg_mask.astype(np.float64)
            if self.add_missing_flags:
                base_extra[f"{col}__unknown"] = neg_mask.astype(np.float64)

        if self.add_missing_flags:
            for col in self.missing_cols_:
                base_extra[f"{col}__isna"] = df[col].isna().to_numpy(dtype=np.float64)
            raw_na_count = df.isna().sum(axis=1).to_numpy(dtype=np.float64)
            base_extra["total_missing_count"] = raw_na_count + neg_total

        if self.convert_sentinels:
            for col in self.sentinel_cols_:
                s = df[col].astype(np.float64)
                df[col] = s.mask(s < 0.0, np.nan)

        if self.add_domain_features:
            if {"panjang_hostname", "panjang_url"}.issubset(df.columns):
                len_url_pos = df["panjang_url"].astype(np.float64).clip(lower=0.0)
                base_extra["ratio_host_url"] = df["panjang_hostname"].astype(np.float64) / (len_url_pos + 1.0)

            avail_special = [c for c in SPECIAL_CHAR_COLS if c in df.columns]
            if avail_special:
                spec_sum = df[avail_special].astype(np.float64).sum(axis=1, min_count=1)
                base_extra["special_char_sum"] = spec_sum
                if "panjang_url" in df.columns:
                    len_url_pos = df["panjang_url"].astype(np.float64).clip(lower=0.0)
                    base_extra["special_char_ratio"] = spec_sum / (len_url_pos + 1.0)

            if "panjang_url" in df.columns:
                len_url_pos = df["panjang_url"].astype(np.float64).clip(lower=0.0)
                if "jumlah_titik" in df.columns:
                    base_extra["dots_per_len"] = df["jumlah_titik"].astype(np.float64) / (len_url_pos + 1.0)
                if "jumlah_garis_miring" in df.columns:
                    base_extra["slashes_per_len"] = df["jumlah_garis_miring"].astype(np.float64) / (len_url_pos + 1.0)
                if "jumlah_tanda_hubung" in df.columns:
                    base_extra["hyphens_per_len"] = df["jumlah_tanda_hubung"].astype(np.float64) / (len_url_pos + 1.0)

            if {"jumlah_subdomain", "jumlah_titik"}.issubset(df.columns):
                base_extra["subdomains_per_dot"] = df["jumlah_subdomain"].astype(np.float64) / (
                    df["jumlah_titik"].astype(np.float64).clip(lower=0.0) + 1.0
                )

            if {"kata_terpanjang_mentah", "kata_terpendek_mentah"}.issubset(df.columns):
                max_w = df["kata_terpanjang_mentah"].astype(np.float64)
                min_w = df["kata_terpendek_mentah"].astype(np.float64)
                base_extra["word_range_raw"] = max_w - min_w
                base_extra["word_ratio_raw"] = max_w / (min_w.clip(lower=0.0) + 1.0)

            if {"kata_terpanjang_host", "rata_kata_host"}.issubset(df.columns):
                base_extra["word_ratio_host"] = df["kata_terpanjang_host"].astype(np.float64) / (
                    df["rata_kata_host"].astype(np.float64).clip(lower=0.0) + 1e-5
                )

            if {"rata_kata_path", "rata_kata_host"}.issubset(df.columns):
                base_extra["diff_avg_word_path_host"] = (
                    df["rata_kata_path"].astype(np.float64) - df["rata_kata_host"].astype(np.float64)
                )

            if {"kata_terpanjang_path", "kata_terpanjang_host"}.issubset(df.columns):
                base_extra["ratio_word_path_host"] = df["kata_terpanjang_path"].astype(np.float64) / (
                    df["kata_terpanjang_host"].astype(np.float64).clip(lower=0.0) + 1.0
                )

            if {"rasio_hyperlink_internal", "rasio_hyperlink_eksternal"}.issubset(df.columns):
                h_int = df["rasio_hyperlink_internal"].astype(np.float64)
                h_ext = df["rasio_hyperlink_eksternal"].astype(np.float64)
                base_extra["hyperlink_int_vs_ext"] = h_int - h_ext
                base_extra["hyperlink_ratio_ext_to_int"] = h_ext / (h_int.clip(lower=0.0) + 1e-4)

            if {"rasio_media_internal", "rasio_media_eksternal"}.issubset(df.columns):
                base_extra["media_int_vs_ext"] = (
                    df["rasio_media_internal"].astype(np.float64)
                    - df["rasio_media_eksternal"].astype(np.float64)
                )

            if "lalu_lintas_web" in df.columns:
                base_extra["lalu_lintas_unranked"] = _safe_binary_flag(
                    df["lalu_lintas_web"], df["lalu_lintas_web"] == 0
                )
            if "peringkat_halaman" in df.columns:
                base_extra["peringkat_halaman_nol"] = _safe_binary_flag(
                    df["peringkat_halaman"], df["peringkat_halaman"] == 0
                )
                base_extra["peringkat_halaman_tinggi"] = _safe_binary_flag(
                    df["peringkat_halaman"], df["peringkat_halaman"] >= 10
                )
            if "jumlah_hyperlink" in df.columns:
                base_extra["jumlah_hyperlink_nol"] = _safe_binary_flag(
                    df["jumlah_hyperlink"], df["jumlah_hyperlink"] == 0
                )

            if {"indeks_google", "peringkat_halaman", "lalu_lintas_web", "usia_domain"}.issubset(df.columns):
                base_extra["domain_trust_score"] = (
                    (1.0 - df["indeks_google"].astype(np.float64))
                    + (df["peringkat_halaman"].astype(np.float64) > 0.0).astype(np.float64)
                    + (df["lalu_lintas_web"].astype(np.float64) > 0.0).astype(np.float64)
                    + (df["usia_domain"].fillna(-1.0).astype(np.float64) > 365.0).astype(np.float64)
                )

            avail_risk = [c for c in RISK_FLAG_COLS if c in df.columns]
            if avail_risk:
                base_extra["risk_flag_sum"] = df[avail_risk].astype(np.float64).sum(axis=1)

        if base_extra:
            df = pd.concat([df, pd.DataFrame(base_extra, index=df.index)], axis=1)

        base_df = df
        if fitting:
            self.base_candidate_cols_ = list(base_df.columns)

        if self.use_kernel_only_leaf and self.n_rbf_landmarks > 0:
            need_ranks = not (
                self._resolve_rbf_weight_mode() == "nca" and self.nca_base_scaling == "standard"
            )
            rank_map = self._compute_rank_map(base_df, fitting=fitting) if need_ranks else {}
            rank_for_base = (
                {col: _norm_ppf(arr) for col, arr in rank_map.items()}
                if (need_ranks and self.use_rank_gauss)
                else rank_map
            )
            kernel_cols, Z_base = self._build_rbf_features(
                base_df, base_df, rank_for_base, y_arr, fitting=fitting
            )
            z_df = pd.DataFrame(Z_base, columns=self.rbf_z_col_names_, index=df.index)
            if fitting:
                self.base_candidate_cols_ = list(self.rbf_z_col_names_)
            if kernel_cols:
                return pd.concat([z_df, pd.DataFrame(kernel_cols, index=df.index)], axis=1)
            return z_df

        extra = {}
        if self.add_log_transforms:
            for col in LOG_TRANSFORM_COLS:
                if col in df.columns:
                    extra[f"log_{col}"] = _safe_log1p(df[col])

        if self.add_interactions:
            log_hyp = _safe_log1p(df["jumlah_hyperlink"]) if "jumlah_hyperlink" in df.columns else None
            log_usia = _safe_log1p(df["usia_domain"]) if "usia_domain" in df.columns else None
            log_traffic = _safe_log1p(df["lalu_lintas_web"]) if "lalu_lintas_web" in df.columns else None
            gidx = df["indeks_google"].to_numpy(dtype=np.float64) if "indeks_google" in df.columns else None

            if log_hyp is not None and "peringkat_halaman" in df.columns:
                pr = df["peringkat_halaman"].to_numpy(dtype=np.float64)
                extra["inter_log_hyp_x_pagerank"] = log_hyp * (pr + 1.0)
            if log_usia is not None and "peringkat_halaman" in df.columns:
                pr = df["peringkat_halaman"].to_numpy(dtype=np.float64)
                extra["inter_log_usia_x_pagerank"] = log_usia * (pr + 1.0)
            if gidx is not None and "rasio_digit_url" in df.columns:
                extra["inter_gidx_x_digit_url"] = gidx * df["rasio_digit_url"].to_numpy(dtype=np.float64)
            if gidx is not None and log_hyp is not None:
                extra["inter_gidx_x_log_hyp"] = gidx * log_hyp
                extra["inter_not_gidx_x_log_hyp"] = (1.0 - gidx) * log_hyp
            if gidx is not None and log_usia is not None:
                extra["inter_gidx_x_log_usia"] = gidx * log_usia
                extra["inter_not_gidx_x_log_usia"] = (1.0 - gidx) * log_usia
            if gidx is not None and log_traffic is not None:
                extra["inter_gidx_x_log_traffic"] = gidx * log_traffic
                extra["inter_not_gidx_x_log_traffic"] = (1.0 - gidx) * log_traffic
            if gidx is not None and "peringkat_halaman" in df.columns:
                pr = df["peringkat_halaman"].to_numpy(dtype=np.float64)
                extra["inter_gidx_x_pagerank"] = gidx * (pr + 1.0)
                extra["inter_not_gidx_x_pagerank"] = (1.0 - gidx) * (pr + 1.0)
            if gidx is not None and "rasio_hyperlink_internal" in df.columns:
                extra["inter_gidx_x_int_hyp"] = gidx * df["rasio_hyperlink_internal"].to_numpy(dtype=np.float64)
            if gidx is not None and "rasio_hyperlink_eksternal" in df.columns:
                extra["inter_gidx_x_ext_hyp"] = gidx * df["rasio_hyperlink_eksternal"].to_numpy(dtype=np.float64)
            if gidx is not None and "domain_di_judul" in df.columns:
                dt = df["domain_di_judul"].to_numpy(dtype=np.float64)
                extra["inter_gidx_x_dom_title"] = gidx * dt
                extra["inter_not_gidx_x_dom_title"] = (1.0 - gidx) * dt
            if {"rasio_digit_url", "panjang_url"}.issubset(df.columns):
                extra["inter_digit_url_x_len_url"] = (
                    df["rasio_digit_url"].to_numpy(dtype=np.float64)
                    * df["panjang_url"].to_numpy(dtype=np.float64)
                )
            if log_traffic is not None and "peringkat_halaman" in df.columns:
                pr = np.clip(df["peringkat_halaman"].to_numpy(dtype=np.float64), 0.0, None)
                extra["inter_log_traffic_per_pagerank"] = log_traffic / (pr + 1.0)
            if log_hyp is not None and "panjang_url" in df.columns:
                lu = np.clip(df["panjang_url"].to_numpy(dtype=np.float64), 0.0, None)
                extra["inter_log_hyp_per_len_url"] = log_hyp / (lu + 1.0)
            if log_hyp is not None and "rasio_hyperlink_internal" in df.columns:
                extra["inter_int_hyp_x_log_hyp"] = (
                    df["rasio_hyperlink_internal"].to_numpy(dtype=np.float64) * log_hyp
                )
            if log_hyp is not None and "rasio_redirect_eksternal" in df.columns:
                extra["inter_ext_redir_x_log_hyp"] = (
                    df["rasio_redirect_eksternal"].to_numpy(dtype=np.float64) * log_hyp
                )
            if log_usia is not None and log_hyp is not None:
                extra["inter_log_usia_x_log_hyp"] = log_usia * log_hyp

        if extra:
            df = pd.concat([df, pd.DataFrame(extra, index=df.index)], axis=1)

        need_ranks = (
            self.add_rank_features
            or self.add_spline_basis
            or self.add_pairwise_top_k > 0
            or (
                self.n_rbf_landmarks > 0
                and not (self._resolve_rbf_weight_mode() == "nca" and self.nca_base_scaling == "standard")
            )
        )
        rank_map = self._compute_rank_map(df, fitting=fitting) if need_ranks else {}
        rank_gauss_map = (
            {col: _norm_ppf(arr) for col, arr in rank_map.items()}
            if (need_ranks and self.use_rank_gauss)
            else rank_map
        )

        nonlin_extra = {}
        if self.add_rank_features:
            for col, arr in rank_gauss_map.items():
                nonlin_extra[f"rank_{col}"] = arr

        if self.add_spline_basis and rank_map:
            if fitting:
                self.spline_knots_ = np.linspace(0.0, 1.0, self.n_knots + 2)[1:-1]
                cand_cols = list(rank_map.keys())
                if y_arr is not None:
                    scores = np.array(
                        [abs(_univariate_auc_numpy(rank_map[c], y_arr) - 0.5) for c in cand_cols],
                        dtype=np.float64,
                    )
                else:
                    mat = np.column_stack([np.where(np.isnan(rank_map[c]), 0.5, rank_map[c]) for c in cand_cols])
                    scores = np.var(mat, axis=0)
                order = np.argsort(-scores, kind="mergesort")
                self.spline_cols_ = [cand_cols[int(i)] for i in order[: self.spline_top_k]]

            for col in self.spline_cols_:
                r = rank_map[col]
                for ik, knot in enumerate(self.spline_knots_):
                    nonlin_extra[f"spline_{col}_k{ik + 1}"] = np.where(
                        np.isnan(r), np.nan, np.maximum(0.0, r - float(knot))
                    )

        if self.add_pairwise_top_k > 0:
            if fitting:
                log_names = {f"log_{c}" for c in LOG_TRANSFORM_COLS}
                cand_cols = [
                    c
                    for c in df.columns
                    if c not in log_names
                    and pd.api.types.is_numeric_dtype(df[c])
                    and df[c].nunique(dropna=True) > 1
                ]
                scores = []
                for c in cand_cols:
                    vals = rank_map[c] if c in rank_map else df[c].to_numpy(dtype=np.float64)
                    if y_arr is not None:
                        scores.append(abs(_univariate_auc_numpy(vals, y_arr) - 0.5))
                    else:
                        v_imp = np.where(np.isnan(vals), 0.5, vals)
                        scores.append(float(np.var(v_imp)))
                order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")
                self.pairwise_cols_ = [cand_cols[int(i)] for i in order[: self.add_pairwise_top_k]]
                self.pairwise_nonbinary_ = {c for c in self.pairwise_cols_ if c in rank_map}

            centered = []
            for c in self.pairwise_cols_:
                if c in rank_gauss_map:
                    centered.append(rank_gauss_map[c] if self.use_rank_gauss else rank_map[c] - 0.5)
                else:
                    centered.append(df[c].to_numpy(dtype=np.float64) - 0.5)

            k_pw = len(self.pairwise_cols_)
            for i in range(k_pw):
                if self.pairwise_cols_[i] in self.pairwise_nonbinary_:
                    nonlin_extra[f"sq_{i}"] = centered[i] * centered[i]
                for j in range(i + 1, k_pw):
                    nonlin_extra[f"pair_{i}_{j}"] = centered[i] * centered[j]

        if self.n_rbf_landmarks > 0:
            kernel_cols, _ = self._build_rbf_features(
                df, base_df, rank_gauss_map, y_arr, fitting=fitting
            )
            nonlin_extra.update(kernel_cols)

        if nonlin_extra:
            df = pd.concat([df, pd.DataFrame(nonlin_extra, index=df.index)], axis=1)

        if self.n_pca_components > 0:
            if fitting:
                self.pca_cols_ = [
                    c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
                ]
                mat = df[self.pca_cols_].to_numpy(dtype=np.float64, copy=True)
                med = np.nanmedian(mat, axis=0)
                med = np.where(np.isnan(med), 0.0, med)
                nan_pos = np.isnan(mat)
                if np.any(nan_pos):
                    mat[nan_pos] = np.take(med, np.where(nan_pos)[1])
                mu = np.mean(mat, axis=0)
                sd = np.std(mat, axis=0)
                safe_sd = np.where(sd <= 1e-12, 1.0, sd)
                Z = np.where(sd <= 1e-12, 0.0, np.clip((mat - mu) / safe_sd, -10.0, 10.0))

                k = min(self.n_pca_components, Z.shape[0], Z.shape[1])
                _, _, vt = np.linalg.svd(Z, full_matrices=False)
                comps = vt[:k].T.copy()
                for j in range(k):
                    pivot = int(np.argmax(np.abs(comps[:, j])))
                    if comps[pivot, j] < 0.0:
                        comps[:, j] *= -1.0

                self.pca_medians_ = med
                self.pca_means_ = mu
                self.pca_stds_ = sd
                self.pca_components_ = comps
                pcs = Z @ comps
            else:
                mat = df[self.pca_cols_].to_numpy(dtype=np.float64, copy=True)
                nan_pos = np.isnan(mat)
                if np.any(nan_pos):
                    mat[nan_pos] = np.take(self.pca_medians_, np.where(nan_pos)[1])
                safe_sd = np.where(self.pca_stds_ <= 1e-12, 1.0, self.pca_stds_)
                Z = np.where(
                    self.pca_stds_ <= 1e-12,
                    0.0,
                    np.clip((mat - self.pca_means_) / safe_sd, -10.0, 10.0),
                )
                pcs = Z @ self.pca_components_

            pca_df = pd.DataFrame(
                pcs,
                columns=[f"pca_{i + 1}" for i in range(pcs.shape[1])],
                index=df.index,
            )
            df = pd.concat([df, pca_df], axis=1)

        return df

    def fit(self, df, y=None):
        self.is_fitted_ = False
        raw_df = self._clean_input(df, fitting=True)
        y_arr = None
        if y is not None:
            y_arr = np.asarray(y, dtype=np.float64)
            if y_arr.ndim != 1 or len(y_arr) != len(raw_df):
                raise ValueError("y harus berupa vektor 1D dengan panjang sama dengan df.")

        feat_df = self._build_base_features(raw_df, y_arr, fitting=True)

        keep = [c for c in feat_df.columns if feat_df[c].nunique(dropna=True) > 1]
        keep_set = set(keep)
        self.feature_names_ = keep
        self.base_feature_names_ = [c for c in self.base_candidate_cols_ if c in keep_set]
        self.categorical_features_ = [
            c for c in keep if set(feat_df[c].dropna().unique()).issubset({0, 1, 0.0, 1.0})
        ]
        cat_set = set(self.categorical_features_)
        self.numeric_features_ = [c for c in keep if c not in cat_set]
        self.is_fitted_ = True
        return self

    def transform(self, df):
        if not self.is_fitted_:
            raise RuntimeError("Jalankan fit() sebelum memanggil transform().")
        raw_df = self._clean_input(df, fitting=False)
        feat_df = self._build_base_features(raw_df, None, fitting=False)
        return feat_df[self.feature_names_].copy()

    def fit_transform(self, df, y=None):
        return self.fit(df, y=y).transform(df)
