import numpy as np
import pandas as pd

from .domain import (
    LOG_TRANSFORM_COLS,
    SENTINEL_COLS,
    build_domain_features,
    build_interaction_features,
)
from .kernel import norm_ppf, univariate_auc_numpy
from .nonlinear import build_pca_features, build_rbf_features, compute_rank_map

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
        self.missing_cols_, self.sentinel_cols_ = [], []
        self.rank_grids_ = {}
        self.spline_cols_, self.spline_knots_ = [], np.zeros(0, dtype=np.float64)
        self.pairwise_cols_, self.pairwise_nonbinary_ = [], set()
        self.rbf_binary_cols_, self.rbf_rank_cols_ = [], []
        self.rbf_bin_medians_ = None
        self.nca_std_cols_, self.nca_std_skewed_ = [], []
        self.nca_std_medians_, self.nca_std_clip_lows_, self.nca_std_clip_highs_ = {}, {}, {}
        self.rbf_z_col_names_ = []
        self.rbf_means_ = self.rbf_stds_ = self.rbf_col_weights_ = self.rbf_landmarks_ = None
        self.rbf_d_med_ = self.rbf_d_med_l1_ = 1.0
        self.pca_cols_ = []
        self.pca_medians_ = self.pca_means_ = self.pca_stds_ = self.pca_components_ = None
        self.feature_names_, self.categorical_features_, self.numeric_features_ = [], [], []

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

    def _resolve_rbf_weight_mode(self):
        if self.rbf_weight_mode is not None:
            return str(self.rbf_weight_mode)
        return "corr" if self.rbf_use_feature_weights else "none"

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
            base_extra["total_missing_count"] = df.isna().sum(axis=1).to_numpy(dtype=np.float64) + neg_total

        if self.convert_sentinels:
            for col in self.sentinel_cols_:
                s = df[col].astype(np.float64)
                df[col] = s.mask(s < 0.0, np.nan)

        if self.add_domain_features:
            base_extra.update(build_domain_features(df))

        if base_extra:
            df = pd.concat([df, pd.DataFrame(base_extra, index=df.index)], axis=1)

        base_df = df
        if fitting:
            self.base_candidate_cols_ = list(base_df.columns)

        if self.use_kernel_only_leaf and self.n_rbf_landmarks > 0:
            need_ranks = not (self._resolve_rbf_weight_mode() == "nca" and self.nca_base_scaling == "standard")
            rank_map = compute_rank_map(self, base_df, fitting=fitting) if need_ranks else {}
            rank_for_base = (
                {c: norm_ppf(a) for c, a in rank_map.items()} if (need_ranks and self.use_rank_gauss) else rank_map
            )
            kernel_cols, Z_base = build_rbf_features(self, base_df, base_df, rank_for_base, y_arr, fitting=fitting)
            z_df = pd.DataFrame(Z_base, columns=self.rbf_z_col_names_, index=df.index)
            if fitting:
                self.base_candidate_cols_ = list(self.rbf_z_col_names_)
            return pd.concat([z_df, pd.DataFrame(kernel_cols, index=df.index)], axis=1) if kernel_cols else z_df

        extra = build_interaction_features(df, self.add_log_transforms, self.add_interactions)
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
        rank_map = compute_rank_map(self, df, fitting=fitting) if need_ranks else {}
        rank_gauss_map = (
            {c: norm_ppf(a) for c, a in rank_map.items()} if (need_ranks and self.use_rank_gauss) else rank_map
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
                    scores = np.array([abs(univariate_auc_numpy(rank_map[c], y_arr) - 0.5) for c in cand_cols])
                else:
                    mat = np.column_stack([np.where(np.isnan(rank_map[c]), 0.5, rank_map[c]) for c in cand_cols])
                    scores = np.var(mat, axis=0)
                self.spline_cols_ = [cand_cols[int(i)] for i in np.argsort(-scores, kind="mergesort")[: self.spline_top_k]]
            for col in self.spline_cols_:
                r = rank_map[col]
                for ik, knot in enumerate(self.spline_knots_):
                    nonlin_extra[f"spline_{col}_k{ik + 1}"] = np.where(np.isnan(r), np.nan, np.maximum(0.0, r - float(knot)))

        if self.add_pairwise_top_k > 0:
            if fitting:
                log_names = {f"log_{c}" for c in LOG_TRANSFORM_COLS}
                cand_cols = [
                    c for c in df.columns
                    if c not in log_names and pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique(dropna=True) > 1
                ]
                scores = []
                for c in cand_cols:
                    vals = rank_map[c] if c in rank_map else df[c].to_numpy(dtype=np.float64)
                    scores.append(
                        abs(univariate_auc_numpy(vals, y_arr) - 0.5)
                        if y_arr is not None
                        else float(np.var(np.where(np.isnan(vals), 0.5, vals)))
                    )
                order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")
                self.pairwise_cols_ = [cand_cols[int(i)] for i in order[: self.add_pairwise_top_k]]
                self.pairwise_nonbinary_ = {c for c in self.pairwise_cols_ if c in rank_map}

            centered = [
                (rank_gauss_map[c] if self.use_rank_gauss else rank_map[c] - 0.5)
                if c in rank_gauss_map
                else df[c].to_numpy(dtype=np.float64) - 0.5
                for c in self.pairwise_cols_
            ]
            k_pw = len(self.pairwise_cols_)
            for i in range(k_pw):
                if self.pairwise_cols_[i] in self.pairwise_nonbinary_:
                    nonlin_extra[f"sq_{i}"] = centered[i] * centered[i]
                for j in range(i + 1, k_pw):
                    nonlin_extra[f"pair_{i}_{j}"] = centered[i] * centered[j]

        if self.n_rbf_landmarks > 0:
            kernel_cols, _ = build_rbf_features(self, df, base_df, rank_gauss_map, y_arr, fitting=fitting)
            nonlin_extra.update(kernel_cols)

        if nonlin_extra:
            df = pd.concat([df, pd.DataFrame(nonlin_extra, index=df.index)], axis=1)

        if self.n_pca_components > 0:
            df = pd.concat([df, build_pca_features(self, df, fitting=fitting)], axis=1)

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
        feat_df = self._build_base_features(self._clean_input(df, fitting=False), None, fitting=False)
        return feat_df[self.feature_names_].copy()

    def fit_transform(self, df, y=None):
        return self.fit(df, y=y).transform(df)
