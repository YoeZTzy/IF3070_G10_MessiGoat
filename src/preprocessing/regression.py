# Pipeline preprocessing regresi rating pemain sepak bola.
# Seluruh statistik imputasi, OHE, centering interaksi, scaler, dan PCA di-fit hanya di train.

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .common import (
    DEFAULT_SEED,
    apply_scaler_and_pca,
    drop_meta_columns,
    fit_scaler_and_pca,
    get_train_tune_val_split,
    get_train_val_split,
    load_csv_with_str_id,
    resolve_data_dir,
)

REGRESSION_CATEGORICAL_COLS = ("posisi_utama", "kaki_dominan", "tipe_badan")
REGRESSION_MONETARY_COLS = ("nilai_pasar", "gaji", "klausul_pelepasan")
REGRESSION_ZERO_FLAG_COLS = ("nilai_pasar", "gaji")

GK_ATTR_COLS = (
    "kiper_menyelam",
    "kiper_menangkap",
    "kiper_menendang",
    "kiper_posisi",
    "kiper_refleks",
)
ATTACK_ATTR_COLS = (
    "penyelesaian",
    "posisi_mental",
    "kekuatan_tembakan",
    "tendangan_voli",
    "tembakan_jarak_jauh",
    "akurasi_sundulan",
)
PASSING_ATTR_COLS = (
    "umpan_pendek",
    "umpan_panjang",
    "visi",
    "umpan_silang",
    "lengkung_bola",
)
DRIBBLING_ATTR_COLS = (
    "kontrol_bola",
    "skill_dribel",
    "kelincahan",
    "keseimbangan",
)
DEFENDING_ATTR_COLS = (
    "kesadaran_menjaga",
    "tekel_berdiri",
    "tekel_meluncur",
    "intersepsi",
    "agresivitas",
)
PHYSICAL_ATTR_COLS = (
    "stamina",
    "kekuatan",
    "lompatan",
    "kecepatan_sprint",
    "akselerasi",
)
TECH_TOPK_COLS = (
    ATTACK_ATTR_COLS
    + PASSING_ATTR_COLS
    + DRIBBLING_ATTR_COLS
    + DEFENDING_ATTR_COLS
    + ("reaksi", "ketenangan", "stamina", "kekuatan")
)
POSITION_INTERACTION_ATTRS = (
    "atk_mean",
    "pas_mean",
    "drb_mean",
    "def_mean",
    "phy_mean",
    "gk_mean",
    "reaksi",
    "ketenangan",
    "potensi",
)


class RegressionPreprocessor:
    def __init__(
        self,
        *,
        add_engineered_features: bool = True,
        add_position_interactions: bool = True,
        round_league_level: bool = True,
        use_pca: bool = False,
        pca_variance: float | int = 0.95,
        random_state: int = DEFAULT_SEED,
    ) -> None:
        self.add_engineered_features = add_engineered_features
        self.add_position_interactions = add_position_interactions
        self.round_league_level = round_league_level
        self.use_pca = use_pca
        self.pca_variance = pca_variance
        self.random_state = random_state

        self.is_fitted_: bool = False
        self.raw_feature_names_: list[str] = []
        self.categorical_cols_: list[str] = []
        self.missing_indicator_cols_: list[str] = []
        self.numeric_impute_cols_: list[str] = []
        self.medians_global_: dict[str, float] = {}
        self.medians_gk_: dict[str, float] = {}
        self.medians_outfield_: dict[str, float] = {}
        self.interaction_means_: dict[str, float] = {}
        self.ohe_: OneHotEncoder | None = None
        self.ohe_feature_names_: list[str] = []
        self.selected_features_: list[str] = []
        self.dropped_zero_var_: list[str] = []
        self.feature_names_: list[str] = []
        self.scaler_: StandardScaler | None = None
        self.pca_: PCA | None = None

    def _validate_input_df(self, df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input harus berupa pandas DataFrame.")
        frame = drop_meta_columns(df)
        if self.is_fitted_:
            missing = [c for c in self.raw_feature_names_ if c not in frame.columns]
            if missing:
                raise ValueError(f"Kolom fitur berikut tidak ditemukan: {missing}")
            frame = frame[self.raw_feature_names_].copy()
        return frame

    @staticmethod
    def _infer_is_goalkeeper(df: pd.DataFrame) -> np.ndarray:
        # Inferensi kiper tetap bekerja saat posisi_utama kosong karena statistik kiper bimoda.
        gk_present = [c for c in GK_ATTR_COLS if c in df.columns]
        gk_mean = df[gk_present].mean(axis=1) if gk_present else pd.Series(0.0, index=df.index)
        if "posisi_utama" in df.columns:
            explicit_gk = df["posisi_utama"] == "Kiper"
            inferred_gk = df["posisi_utama"].isna() & (gk_mean >= 40.0)
            return (explicit_gk | inferred_gk).astype(float).to_numpy()
        return (gk_mean >= 40.0).astype(float).to_numpy()

    def _build_feature_frame(self, raw_df: pd.DataFrame, *, fitting: bool) -> pd.DataFrame:
        df = raw_df.copy()
        is_gk = self._infer_is_goalkeeper(df)

        if fitting:
            self.categorical_cols_ = [
                c
                for c in df.columns
                if c in REGRESSION_CATEGORICAL_COLS
                or pd.api.types.is_string_dtype(df[c])
                or pd.api.types.is_object_dtype(df[c])
            ]
            self.missing_indicator_cols_ = [c for c in df.columns if df[c].isna().any()]

        extra_flags: dict[str, pd.Series | np.ndarray] = {}
        if self.add_engineered_features:
            for col in self.missing_indicator_cols_:
                extra_flags[f"{col}__isna"] = df[col].isna().astype(float)

        if self.round_league_level and "level_liga" in df.columns:
            df["level_liga"] = df["level_liga"].round()

        if self.add_engineered_features:
            for col in REGRESSION_ZERO_FLAG_COLS:
                if col in df.columns:
                    extra_flags[f"{col}__is_zero"] = (df[col] == 0).astype(float)
            for col in REGRESSION_MONETARY_COLS:
                if col in df.columns:
                    extra_flags[f"{col}_log"] = np.log1p(df[col].astype(float).clip(lower=0.0))
            drop_raw_money = [c for c in REGRESSION_MONETARY_COLS if c in df.columns]
            if drop_raw_money:
                df = df.drop(columns=drop_raw_money)

        if extra_flags:
            df = pd.concat([df, pd.DataFrame(extra_flags, index=df.index)], axis=1)

        # Imputasi median terpisah untuk kiper dan outfield (dipelajari dari train saja).
        cat_set = set(self.categorical_cols_)
        if fitting:
            self.numeric_impute_cols_ = [c for c in df.columns if c not in cat_set]
            global_med = df[self.numeric_impute_cols_].median(numeric_only=True).fillna(0.0)
            gk_mask = is_gk == 1.0
            gk_med = (
                df.loc[gk_mask, self.numeric_impute_cols_].median(numeric_only=True).fillna(global_med)
                if gk_mask.any()
                else global_med
            )
            out_med = (
                df.loc[~gk_mask, self.numeric_impute_cols_].median(numeric_only=True).fillna(global_med)
                if (~gk_mask).any()
                else global_med
            )
            self.medians_global_ = {c: float(global_med[c]) for c in self.numeric_impute_cols_}
            self.medians_gk_ = {c: float(gk_med[c]) for c in self.numeric_impute_cols_}
            self.medians_outfield_ = {c: float(out_med[c]) for c in self.numeric_impute_cols_}

        gk_mask = is_gk == 1.0
        for col in self.numeric_impute_cols_:
            if df[col].isna().any():
                df[col] = df[col].astype(float)
                df.loc[gk_mask & df[col].isna(), col] = self.medians_gk_[col]
                df.loc[(~gk_mask) & df[col].isna(), col] = self.medians_outfield_[col]

        if "posisi_utama" in df.columns:
            df.loc[df["posisi_utama"].isna() & gk_mask, "posisi_utama"] = "Kiper"
        for col in self.categorical_cols_:
            df[col] = df[col].fillna("Tidak Diketahui").astype(str)

        if self.add_engineered_features:
            eng: dict[str, pd.Series | np.ndarray] = {"is_kiper": is_gk}
            if all(c in df.columns for c in GK_ATTR_COLS):
                eng["gk_mean"] = df[list(GK_ATTR_COLS)].mean(axis=1)
            if all(c in df.columns for c in ATTACK_ATTR_COLS):
                eng["atk_mean"] = df[list(ATTACK_ATTR_COLS)].mean(axis=1)
            if all(c in df.columns for c in PASSING_ATTR_COLS):
                eng["pas_mean"] = df[list(PASSING_ATTR_COLS)].mean(axis=1)
            if all(c in df.columns for c in DRIBBLING_ATTR_COLS):
                eng["drb_mean"] = df[list(DRIBBLING_ATTR_COLS)].mean(axis=1)
            if all(c in df.columns for c in DEFENDING_ATTR_COLS):
                eng["def_mean"] = df[list(DEFENDING_ATTR_COLS)].mean(axis=1)
            if all(c in df.columns for c in PHYSICAL_ATTR_COLS):
                eng["phy_mean"] = df[list(PHYSICAL_ATTR_COLS)].mean(axis=1)

            if "usia" in df.columns:
                eng["usia_minus_27_sq"] = (df["usia"] - 27.0) ** 2
            if {"berat_kg", "tinggi_cm"}.issubset(df.columns):
                eng["bmi"] = df["berat_kg"] / ((df["tinggi_cm"] / 100.0) ** 2)
            if all(c in df.columns for c in TECH_TOPK_COLS):
                sorted_tech = np.sort(df[list(TECH_TOPK_COLS)].to_numpy(dtype=float), axis=1)
                eng["top5_skill_mean"] = sorted_tech[:, -5:].mean(axis=1)
                eng["top10_skill_mean"] = sorted_tech[:, -10:].mean(axis=1)

            df = pd.concat([df, pd.DataFrame(eng, index=df.index)], axis=1)

            # Mean centering dari train menjaga interaksi tetap stabil untuk gradient descent.
            center_candidates = [c for c in (*POSITION_INTERACTION_ATTRS, "usia") if c in df.columns]
            if fitting:
                self.interaction_means_ = {c: float(df[c].mean()) for c in center_candidates}

            pair_eng: dict[str, pd.Series] = {}
            if {"potensi", "usia"}.issubset(self.interaction_means_):
                pair_eng["potensi_x_usia_c"] = (
                    (df["potensi"] - self.interaction_means_["potensi"])
                    * (df["usia"] - self.interaction_means_["usia"])
                )
            if {"reaksi", "potensi"}.issubset(self.interaction_means_):
                pair_eng["reaksi_x_potensi_c"] = (
                    (df["reaksi"] - self.interaction_means_["reaksi"])
                    * (df["potensi"] - self.interaction_means_["potensi"])
                )
            if pair_eng:
                df = pd.concat([df, pd.DataFrame(pair_eng, index=df.index)], axis=1)

        num_cols = [c for c in df.columns if c not in cat_set]
        if self.categorical_cols_:
            if fitting:
                self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                cat_mat = self.ohe_.fit_transform(df[self.categorical_cols_])
                self.ohe_feature_names_ = list(
                    self.ohe_.get_feature_names_out(self.categorical_cols_)
                )
            else:
                cat_mat = self.ohe_.transform(df[self.categorical_cols_])
            cat_df = pd.DataFrame(cat_mat, columns=self.ohe_feature_names_, index=df.index)
            full_df = pd.concat([df[num_cols], cat_df], axis=1)
        else:
            self.ohe_ = None
            self.ohe_feature_names_ = []
            full_df = df[num_cols].copy()

        # Interaksi posisi x atribut terpusat menangkap bobot rating per posisi secara linear.
        if self.add_engineered_features and self.add_position_interactions:
            pos_cols = [c for c in self.ohe_feature_names_ if c.startswith("posisi_utama_")]
            avail_attrs = [c for c in POSITION_INTERACTION_ATTRS if c in full_df.columns]
            inter_cols: dict[str, pd.Series] = {}
            for p_col in pos_cols:
                for attr in avail_attrs:
                    mean_val = self.interaction_means_.get(attr, 0.0)
                    inter_cols[f"{p_col}__x__{attr}"] = full_df[p_col] * (full_df[attr] - mean_val)
            if inter_cols:
                full_df = pd.concat([full_df, pd.DataFrame(inter_cols, index=full_df.index)], axis=1)

        if fitting:
            self.dropped_zero_var_ = [
                c for c in full_df.columns if float(full_df[c].std(ddof=0)) <= 1e-12
            ]
            drop_set = set(self.dropped_zero_var_)
            self.selected_features_ = [c for c in full_df.columns if c not in drop_set]

        return full_df[self.selected_features_].astype(float)

    def fit(self, df: pd.DataFrame) -> RegressionPreprocessor:
        self.is_fitted_ = False
        raw_df = self._validate_input_df(df)
        self.raw_feature_names_ = list(raw_df.columns)

        feat_df = self._build_feature_frame(raw_df, fitting=True)
        matrix = feat_df.to_numpy(dtype=float)
        self.scaler_, self.pca_ = fit_scaler_and_pca(
            matrix,
            use_pca=self.use_pca,
            pca_variance=self.pca_variance,
            random_state=self.random_state,
        )

        if self.pca_ is not None:
            self.feature_names_ = [f"PC{i + 1}" for i in range(self.pca_.n_components_)]
        else:
            self.feature_names_ = list(self.selected_features_)

        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("Jalankan fit() sebelum memanggil transform().")
        raw_df = self._validate_input_df(df)
        feat_df = self._build_feature_frame(raw_df, fitting=False)
        return apply_scaler_and_pca(
            feat_df.to_numpy(dtype=float),
            self.scaler_,
            self.pca_,
            label="regresi",
        )

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)


def prepare_regression(
    data_dir: str | Path,
    *,
    seed: int = DEFAULT_SEED,
    tune_size: float = 0.2,
    val_size: float = 0.2,
    use_pca: bool = False,
    **preprocessor_kwargs: Any,
) -> dict[str, Any]:
    # Default split 60/20/20; set tune_size=0.0 untuk split 80/20.
    resolved_dir = resolve_data_dir(data_dir)
    train_df = load_csv_with_str_id(resolved_dir / "train.csv")
    preprocessor = RegressionPreprocessor(
        use_pca=use_pca,
        random_state=seed,
        **preprocessor_kwargs,
    )

    if tune_size == 0.0:
        tr_df, va_df, tr_idx, va_idx = get_train_val_split(
            train_df,
            target_col="target",
            val_size=val_size,
            stratify=False,
            seed=seed,
        )
        X_train = preprocessor.fit_transform(tr_df)
        X_val = preprocessor.transform(va_df)
        return {
            "X_train": X_train,
            "X_val": X_val,
            "y_train": tr_df["target"].to_numpy(dtype=float),
            "y_val": va_df["target"].to_numpy(dtype=float),
            "train_ids": tr_df["id"].to_numpy(dtype=str),
            "val_ids": va_df["id"].to_numpy(dtype=str),
            "split_indices": {"train": tr_idx, "val": va_idx},
            "feature_names": list(preprocessor.feature_names_),
            "preprocessor": preprocessor,
        }

    tr_df, tu_df, va_df, tr_idx, tu_idx, va_idx = get_train_tune_val_split(
        train_df,
        target_col="target",
        tune_size=tune_size,
        val_size=val_size,
        stratify=False,
        seed=seed,
    )
    X_train = preprocessor.fit_transform(tr_df)
    X_tune = preprocessor.transform(tu_df)
    X_val = preprocessor.transform(va_df)

    return {
        "X_train": X_train,
        "X_tune": X_tune,
        "X_val": X_val,
        "y_train": tr_df["target"].to_numpy(dtype=float),
        "y_tune": tu_df["target"].to_numpy(dtype=float),
        "y_val": va_df["target"].to_numpy(dtype=float),
        "train_ids": tr_df["id"].to_numpy(dtype=str),
        "tune_ids": tu_df["id"].to_numpy(dtype=str),
        "val_ids": va_df["id"].to_numpy(dtype=str),
        "split_indices": {"train": tr_idx, "tune": tu_idx, "val": va_idx},
        "feature_names": list(preprocessor.feature_names_),
        "preprocessor": preprocessor,
    }


def prepare_regression_submission(
    data_dir: str | Path,
    *,
    seed: int = DEFAULT_SEED,
    use_pca: bool = False,
    **preprocessor_kwargs: Any,
) -> dict[str, Any]:
    data_path = resolve_data_dir(data_dir)
    train_df = load_csv_with_str_id(data_path / "train.csv")
    test_df = load_csv_with_str_id(data_path / "test.csv")

    preprocessor = RegressionPreprocessor(
        use_pca=use_pca,
        random_state=seed,
        **preprocessor_kwargs,
    )
    X_train_full = preprocessor.fit_transform(train_df)
    X_test = preprocessor.transform(test_df)

    return {
        "X_train_full": X_train_full,
        "y_train_full": train_df["target"].to_numpy(dtype=float),
        "X_test": X_test,
        "test_ids": test_df["id"].to_numpy(dtype=str),
        "feature_names": list(preprocessor.feature_names_),
        "preprocessor": preprocessor,
    }