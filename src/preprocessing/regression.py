# Pipeline preprocessing regresi rating pemain sepak bola.
# Seluruh statistik imputasi, OHE, centering interaksi, EM Bayes diskrit valuasi, scaler, dan PCA di-fit hanya di train.

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, SplineTransformer, StandardScaler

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
OUTFIELD_SKILL_COLS = (
    ATTACK_ATTR_COLS
    + PASSING_ATTR_COLS
    + DRIBBLING_ATTR_COLS
    + DEFENDING_ATTR_COLS
    + PHYSICAL_ATTR_COLS
    + ("reaksi", "ketenangan", "penalti", "akurasi_tendangan_bebas")
)
GK_INTERACTION_SKILL_COLS = (
    GK_ATTR_COLS
    + ("reaksi", "ketenangan", "kekuatan_tembakan", "lompatan", "kekuatan", "umpan_panjang", "umpan_pendek")
)
ALL_SKILL_COLS = tuple(dict.fromkeys(OUTFIELD_SKILL_COLS + GK_ATTR_COLS))

SYMMETRIC_POSITION_MAP = {
    "Bek Kiri": "Bek Sayap",
    "Bek Kanan": "Bek Sayap",
    "Gelandang Kiri": "Gelandang Sayap",
    "Gelandang Kanan": "Gelandang Sayap",
    "Penyerang Sayap Kiri": "Penyerang Sayap",
    "Penyerang Sayap Kanan": "Penyerang Sayap",
}
SMART_IMPUTE_SPECS = (
    ("kiper_refleks", ("kiper_menyelam", "kiper_menangkap", "kiper_menendang", "reaksi")),
    ("kiper_posisi", ("kiper_menyelam", "kiper_menangkap", "kiper_menendang", "reaksi")),
    ("akselerasi", ("kecepatan_sprint", "kelincahan", "keseimbangan", "stamina")),
    ("tinggi_cm", ("berat_kg", "kekuatan", "lompatan", "keseimbangan")),
    ("berat_kg", ("tinggi_cm", "kekuatan", "stamina")),
)
# Bobot & offset domain posisi sepak bola untuk skor rating berbasis posisi tanpa memakai target y.
FIFA_POSITION_WEIGHTS: dict[str, dict[str, float]] = {
    "Kiper": {
        "kiper_menyelam": 0.21, "kiper_menangkap": 0.21, "kiper_menendang": 0.05,
        "kiper_posisi": 0.21, "kiper_refleks": 0.21, "reaksi": 0.11,
    },
    "Bek Tengah": {
        "kesadaran_menjaga": 0.14, "tekel_berdiri": 0.17, "tekel_meluncur": 0.10,
        "akurasi_sundulan": 0.10, "kekuatan": 0.10, "agresivitas": 0.07,
        "intersepsi": 0.13, "umpan_pendek": 0.05, "kontrol_bola": 0.04,
        "reaksi": 0.05, "lompatan": 0.03, "kecepatan_sprint": 0.02,
    },
    "Bek Sayap": {
        "tekel_meluncur": 0.14, "tekel_berdiri": 0.11, "intersepsi": 0.12,
        "kesadaran_menjaga": 0.08, "stamina": 0.08, "reaksi": 0.08,
        "umpan_silang": 0.09, "akurasi_sundulan": 0.04, "kontrol_bola": 0.07,
        "umpan_pendek": 0.07, "kecepatan_sprint": 0.07, "akselerasi": 0.05,
    },
    "Gelandang Bertahan": {
        "umpan_pendek": 0.14, "umpan_panjang": 0.10, "intersepsi": 0.14,
        "kesadaran_menjaga": 0.09, "tekel_berdiri": 0.12, "tekel_meluncur": 0.05,
        "kontrol_bola": 0.10, "reaksi": 0.07, "agresivitas": 0.05,
        "stamina": 0.06, "kekuatan": 0.04, "visi": 0.04,
    },
    "Gelandang Tengah": {
        "umpan_pendek": 0.17, "umpan_panjang": 0.13, "visi": 0.13,
        "kontrol_bola": 0.14, "skill_dribel": 0.07, "reaksi": 0.08,
        "stamina": 0.06, "posisi_mental": 0.06, "intersepsi": 0.05,
        "tekel_berdiri": 0.05, "tembakan_jarak_jauh": 0.04, "penyelesaian": 0.02,
    },
    "Gelandang Serang": {
        "umpan_pendek": 0.16, "visi": 0.14, "kontrol_bola": 0.15,
        "posisi_mental": 0.09, "skill_dribel": 0.13, "reaksi": 0.07,
        "penyelesaian": 0.07, "tembakan_jarak_jauh": 0.05, "umpan_panjang": 0.04,
        "akselerasi": 0.04, "kecepatan_sprint": 0.03, "kelincahan": 0.03,
    },
    "Gelandang Sayap": {
        "umpan_silang": 0.10, "skill_dribel": 0.15, "kontrol_bola": 0.13,
        "umpan_pendek": 0.11, "posisi_mental": 0.08, "visi": 0.07,
        "akselerasi": 0.07, "kecepatan_sprint": 0.06, "stamina": 0.05,
        "reaksi": 0.07, "penyelesaian": 0.06, "umpan_panjang": 0.05,
    },
    "Penyerang Sayap": {
        "posisi_mental": 0.09, "kontrol_bola": 0.14, "skill_dribel": 0.16,
        "penyelesaian": 0.10, "umpan_pendek": 0.09, "umpan_silang": 0.09,
        "akselerasi": 0.07, "kecepatan_sprint": 0.06, "reaksi": 0.07,
        "visi": 0.06, "tembakan_jarak_jauh": 0.04, "kelincahan": 0.03,
    },
    "Penyerang Tengah": {
        "posisi_mental": 0.13, "penyelesaian": 0.18, "kekuatan_tembakan": 0.10,
        "akurasi_sundulan": 0.10, "kontrol_bola": 0.10, "skill_dribel": 0.07,
        "reaksi": 0.08, "umpan_pendek": 0.05, "kecepatan_sprint": 0.05,
        "akselerasi": 0.04, "kekuatan": 0.05, "tembakan_jarak_jauh": 0.03, "tendangan_voli": 0.02,
    },
}
FIFA_POSITION_OFFSETS: dict[str, float] = {
    "Kiper": 1.0,
    "Bek Tengah": 0.0,
    "Bek Sayap": 2.0,
    "Gelandang Bertahan": 1.0,
    "Gelandang Tengah": 0.0,
    "Gelandang Serang": 0.0,
    "Gelandang Sayap": 1.0,
    "Penyerang Sayap": 0.0,
    "Penyerang Tengah": 0.0,
}


def _student_t_ll(err: np.ndarray, sigma: np.ndarray | float, df_t: float = 4.5) -> np.ndarray:
    return -0.5 * (df_t + 1.0) * np.log1p((err / sigma) ** 2 / df_t)


def _build_fwd_v_matrix(
    st: dict[str, Any],
    rv: np.ndarray,
    pv: np.ndarray,
    us: np.ndarray,
    pm: np.ndarray,
) -> np.ndarray:
    pg = np.where(us >= st["age_mat"], 0.0, np.maximum(0.0, pv - rv))
    uc = np.clip(us, 16, 38).astype(int).reshape(-1, 1)
    br = st["sp_r"].transform(rv[:, None])
    br2 = st["sp_r2"].transform(rv[:, None])
    bg = st["sp_g"].transform(pg[:, None])
    bu = st["sp_u"].transform(us[:, None])
    br3 = st["sp_r3"].transform(rv[:, None])
    bg3 = st["sp_g3"].transform(pg[:, None])
    bu3 = st["sp_u3"].transform(us[:, None])
    aoh = st["aoh"].transform(uc)
    n = len(rv)
    t_ru = (br2[:, :, None] * bu[:, None, :]).reshape(n, -1)
    t_rg = (br2[:, :, None] * bg[:, None, :]).reshape(n, -1)
    t_gu = (bg[:, :, None] * bu[:, None, :]).reshape(n, -1)
    t3 = (br3[:, :, None, None] * bg3[:, None, :, None] * bu3[:, None, None, :]).reshape(n, -1)
    rc = np.clip((rv - 66.0) / 7.0, -3.0, 4.0)
    gc = np.clip(pg / 5.0, 0.0, 5.0)
    cols = [br, bg, bu, aoh, t_ru, t_rg, t_gu, t3, aoh * rc[:, None], aoh * gc[:, None]]
    if st["use_roh"]:
        cols.append(st["roh_i"].transform(np.clip(np.round(rv), 47, 91).astype(int).reshape(-1, 1)))
    if not st["gk_mode"]:
        cols += [
            pm,
            (pm[:, :, None] * br2[:, None, :]).reshape(n, -1),
            (pm[:, :, None] * bu[:, None, :]).reshape(n, -1),
            (pm[:, :, None] * bg[:, None, :]).reshape(n, -1),
        ]
    return np.hstack(cols)


def _fit_fwd_v_state(
    r_vec: np.ndarray,
    pot_vec: np.ndarray,
    usia: np.ndarray,
    pos_mat: np.ndarray,
    y_log: np.ndarray,
    mask: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    gk_mode: bool = False,
    use_roh: bool = False,
) -> dict[str, Any]:
    age_mat = 31.0 if gk_mode else 29.0
    pgap = np.where(usia >= age_mat, 0.0, np.maximum(0.0, pot_vec - r_vec))
    u_clip = np.clip(usia, 16, 38).astype(int).reshape(-1, 1)
    r_clip = np.clip(np.round(r_vec), 47, 91).astype(int).reshape(-1, 1)
    st: dict[str, Any] = {
        "gk_mode": gk_mode,
        "age_mat": age_mat,
        "use_roh": use_roh,
        "sp_r": SplineTransformer(n_knots=25 if not gk_mode else 10, degree=3, extrapolation="linear", include_bias=False).fit(r_vec[mask, None]),
        "sp_r2": SplineTransformer(n_knots=8 if not gk_mode else 5, degree=2, extrapolation="constant", include_bias=False).fit(r_vec[mask, None]),
        "sp_g": SplineTransformer(n_knots=7 if not gk_mode else 4, degree=2, extrapolation="constant", include_bias=False).fit(pgap[mask, None]),
        "sp_u": SplineTransformer(n_knots=9 if not gk_mode else 5, degree=2, extrapolation="constant", include_bias=False).fit(usia[mask, None]),
        "sp_r3": SplineTransformer(n_knots=5 if not gk_mode else 3, degree=2, extrapolation="constant", include_bias=False).fit(r_vec[mask, None]),
        "sp_g3": SplineTransformer(n_knots=4 if not gk_mode else 3, degree=2, extrapolation="constant", include_bias=False).fit(pgap[mask, None]),
        "sp_u3": SplineTransformer(n_knots=5 if not gk_mode else 3, degree=2, extrapolation="constant", include_bias=False).fit(usia[mask, None]),
        "aoh": OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(u_clip[mask]),
        "roh_i": OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(r_clip[mask]),
    }
    X_m = _build_fwd_v_matrix(st, r_vec[mask], pot_vec[mask], usia[mask], pos_mat[mask])
    st["sc"] = StandardScaler().fit(X_m)
    alpha = 20.0 if not gk_mode else 25.0
    sw = sample_weight[mask] if sample_weight is not None else None
    st["mdl"] = Ridge(alpha=alpha).fit(st["sc"].transform(X_m), y_log[mask], sample_weight=sw)
    return st


def _predict_fwd_v(st: dict[str, Any], rv: np.ndarray, pv: np.ndarray, us: np.ndarray, pm: np.ndarray) -> np.ndarray:
    X = _build_fwd_v_matrix(st, rv, pv, us, pm)
    return st["mdl"].predict(st["sc"].transform(X))


def _build_kv_matrix(
    st: dict[str, Any],
    rv: np.ndarray,
    pv: np.ndarray,
    us: np.ndarray,
    pm: np.ndarray,
    lg: np.ndarray,
    rp: np.ndarray,
    lgg: np.ndarray,
    hgg: np.ndarray,
    gk: np.ndarray,
) -> np.ndarray:
    g_use = np.where(hgg, lgg, st["g_med"])
    pg = np.maximum(0.0, pv - rv)
    bu = st["sp_u"].transform(us[:, None])
    bg = st["sp_g"].transform(g_use[:, None])
    br = st["sp_r"].transform(rv[:, None])
    loh = st["loh"].transform(lg.astype(int)[:, None])
    roh = st["roh"].transform(rp.astype(int)[:, None])
    n = len(rv)
    return np.hstack([
        bu, bg, br, loh, roh, pm, gk[:, None].astype(float), pg[:, None],
        (loh[:, :, None] * bg[:, None, :]).reshape(n, -1),
        (loh[:, :, None] * bu[:, None, :]).reshape(n, -1),
        (bu[:, :, None] * bg[:, None, :]).reshape(n, -1),
        (loh[:, :, None] * br[:, None, :]).reshape(n, -1),
    ])


def _fit_kv_state(
    r_vec: np.ndarray,
    pot: np.ndarray,
    usia: np.ndarray,
    pos_mat: np.ndarray,
    liga: np.ndarray,
    rep: np.ndarray,
    log_g: np.ndarray,
    has_g: np.ndarray,
    is_gk: np.ndarray,
    log_v: np.ndarray,
    log_k: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    y_kv = log_k[mask] - log_v[mask]
    g_med = float(np.median(log_g[mask & has_g])) if (mask & has_g).any() else 7.5
    st: dict[str, Any] = {
        "g_med": g_med,
        "sp_u": SplineTransformer(n_knots=6, degree=2, extrapolation="constant", include_bias=False).fit(usia[mask, None]),
        "sp_g": SplineTransformer(n_knots=6, degree=2, extrapolation="constant", include_bias=False).fit(np.where(has_g[mask], log_g[mask], g_med)[:, None]),
        "sp_r": SplineTransformer(n_knots=6, degree=2, extrapolation="constant", include_bias=False).fit(r_vec[mask, None]),
        "loh": OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(liga[mask].astype(int)[:, None]),
        "roh": OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(rep[mask].astype(int)[:, None]),
    }
    X_m = _build_kv_matrix(
        st, r_vec[mask], pot[mask], usia[mask], pos_mat[mask],
        liga[mask], rep[mask], log_g[mask], has_g[mask], is_gk[mask],
    )
    st["sc"] = StandardScaler().fit(X_m)
    st["mdl"] = Ridge(alpha=30.0).fit(st["sc"].transform(X_m), y_kv)
    return st


def _predict_kv(
    st: dict[str, Any],
    rv: np.ndarray,
    pv: np.ndarray,
    us: np.ndarray,
    pm: np.ndarray,
    lg: np.ndarray,
    rp: np.ndarray,
    lgg: np.ndarray,
    hgg: np.ndarray,
    gk: np.ndarray,
) -> np.ndarray:
    X = _build_kv_matrix(st, rv, pv, us, pm, lg, rp, lgg, hgg, gk)
    return st["mdl"].predict(st["sc"].transform(X))


def _build_fwd_g_matrix(
    st: dict[str, Any],
    rv: np.ndarray,
    us: np.ndarray,
    pm: np.ndarray,
    lg: np.ndarray,
    rp: np.ndarray,
) -> np.ndarray:
    br = st["sp_r"].transform(rv[:, None])
    bu = st["sp_u"].transform(us[:, None])
    loh = st["loh"].transform(lg.astype(int)[:, None])
    roh = st["roh"].transform(rp.astype(int)[:, None])
    rc = np.clip((rv - 66.0) / 7.0, -3.0, 4.0)[:, None]
    return np.hstack([br, bu, loh, roh, pm, loh * rc, roh * rc])


def _fit_fwd_g_state(
    r_vec: np.ndarray,
    usia: np.ndarray,
    pos_mat: np.ndarray,
    liga: np.ndarray,
    rep: np.ndarray,
    log_g: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    st: dict[str, Any] = {
        "sp_r": SplineTransformer(n_knots=8, degree=2, extrapolation="linear", include_bias=False).fit(r_vec[mask, None]),
        "sp_u": SplineTransformer(n_knots=6, degree=2, extrapolation="constant", include_bias=False).fit(usia[mask, None]),
        "loh": OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(liga[mask].astype(int)[:, None]),
        "roh": OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(rep[mask].astype(int)[:, None]),
    }
    X_m = _build_fwd_g_matrix(st, r_vec[mask], usia[mask], pos_mat[mask], liga[mask], rep[mask])
    st["sc"] = StandardScaler().fit(X_m)
    st["mdl"] = Ridge(alpha=25.0).fit(st["sc"].transform(X_m), log_g[mask])
    return st


def _predict_fwd_g(
    st: dict[str, Any],
    rv: np.ndarray,
    us: np.ndarray,
    pm: np.ndarray,
    lg: np.ndarray,
    rp: np.ndarray,
) -> np.ndarray:
    X = _build_fwd_g_matrix(st, rv, us, pm, lg, rp)
    return st["mdl"].predict(st["sc"].transform(X))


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
        self.smart_imputers_: dict[str, tuple[list[str], Ridge, dict[str, float]]] = {}
        self.bayes_state_: dict[str, Any] = {}
        self.gaji_imputer_: Ridge | None = None
        self.kl_to_val_imputer_: Ridge | None = None
        self.val_to_kl_imputer_: Ridge | None = None
        self.money_val_imputer_: Ridge | None = None
        self.money_kl_imputer_: Ridge | None = None
        self.pos_imputer_scaler_: StandardScaler | None = None
        self.pos_imputer_clf_: LogisticRegression | None = None
        self.ohe_: OneHotEncoder | None = None
        self.ohe_feature_names_: list[str] = []
        self.age_ohe_: OneHotEncoder | None = None
        self.liga_ohe_: OneHotEncoder | None = None
        self.val5_scaler_: StandardScaler | None = None
        self.poly3_: PolynomialFeatures | None = None
        self.sp1d_: SplineTransformer | None = None
        self.sp_val_: SplineTransformer | None = None
        self.sp_age_: SplineTransformer | None = None
        self.sp_pot_: SplineTransformer | None = None
        self.sp_act_: SplineTransformer | None = None
        self.interaction_means_: dict[str, float] = {}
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
        gk_present = [c for c in GK_ATTR_COLS if c in df.columns]
        gk_mean = df[gk_present].mean(axis=1) if gk_present else pd.Series(0.0, index=df.index)
        if "posisi_utama" in df.columns:
            explicit_gk = df["posisi_utama"] == "Kiper"
            inferred_gk = df["posisi_utama"].isna() & (gk_mean >= 40.0)
            return (explicit_gk | inferred_gk).astype(float).to_numpy()
        return (gk_mean >= 40.0).astype(float).to_numpy()

    def _build_baseline_frame(self, raw_df: pd.DataFrame, *, fitting: bool) -> pd.DataFrame:
        # Mode baseline (add_engineered_features=False) untuk ablasi preprocessing.
        df = raw_df.copy()
        is_gk = self._infer_is_goalkeeper(df)
        gk_mask = is_gk == 1.0

        if fitting:
            self.categorical_cols_ = [
                c
                for c in df.columns
                if c in REGRESSION_CATEGORICAL_COLS
                or pd.api.types.is_string_dtype(df[c])
                or pd.api.types.is_object_dtype(df[c])
            ]
        if self.round_league_level and "level_liga" in df.columns:
            df["level_liga"] = df["level_liga"].round()

        cat_set = set(self.categorical_cols_)
        if fitting:
            self.numeric_impute_cols_ = [c for c in df.columns if c not in cat_set]
            global_med = df[self.numeric_impute_cols_].median(numeric_only=True).fillna(0.0)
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

        for col in self.numeric_impute_cols_:
            if df[col].isna().any():
                df[col] = df[col].astype(float)
                df.loc[gk_mask & df[col].isna(), col] = self.medians_gk_[col]
                df.loc[(~gk_mask) & df[col].isna(), col] = self.medians_outfield_[col]

        if "posisi_utama" in df.columns:
            df.loc[df["posisi_utama"].isna() & gk_mask, "posisi_utama"] = "Kiper"
        for col in self.categorical_cols_:
            df[col] = df[col].fillna("Tidak Diketahui").astype(str)

        num_cols = [c for c in df.columns if c not in cat_set]
        if self.categorical_cols_:
            if fitting:
                self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                cat_mat = self.ohe_.fit_transform(df[self.categorical_cols_])
                self.ohe_feature_names_ = list(self.ohe_.get_feature_names_out(self.categorical_cols_))
            else:
                cat_mat = self.ohe_.transform(df[self.categorical_cols_])
            cat_df = pd.DataFrame(cat_mat, columns=self.ohe_feature_names_, index=df.index)
            full_df = pd.concat([df[num_cols], cat_df], axis=1)
        else:
            full_df = df[num_cols].copy()

        if fitting:
            self.dropped_zero_var_ = [c for c in full_df.columns if float(full_df[c].std(ddof=0)) <= 1e-12]
            drop_set = set(self.dropped_zero_var_)
            self.selected_features_ = [c for c in full_df.columns if c not in drop_set]
        return full_df[self.selected_features_].astype(float)

    @staticmethod
    def _compute_joint_discrete_bayes(
        active: np.ndarray,
        smat: np.ndarray,
        pos_mat: np.ndarray,
        probs: np.ndarray,
        classes: list[str],
        known: np.ndarray,
        is_gk: np.ndarray,
        na_gk_skill: np.ndarray,
        usia: np.ndarray,
        pot: np.ndarray,
        rep: np.ndarray,
        liga: np.ndarray,
        log_v: np.ndarray,
        has_v: np.ndarray,
        log_k: np.ndarray,
        has_k: np.ndarray,
        log_g: np.ndarray,
        has_g: np.ndarray,
        models: dict[str, Any],
        pos_bias: np.ndarray,
    ) -> dict[str, np.ndarray]:
        # Posterior Bayes diskrit gabungan (rating integer k, posisi p) tanpa memakai target y.
        n = len(active)
        deltas = np.arange(-4, 5, dtype=float)
        K = len(deltas)
        C = len(classes)
        gk_idx = classes.index("Kiper")
        out_pos_idxs = [ci for ci in range(C) if ci != gk_idx]
        gk_bool = is_gk == 1.0

        def score_candidates(idx: np.ndarray, s_vec: np.ndarray, pm_mat: np.ndarray) -> tuple[np.ndarray, ...]:
            m = len(idx)
            s_adj = s_vec + (pm_mat @ pos_bias)
            r0 = np.round(s_adj)
            k_grid = np.clip(r0[:, None] + deltas[None, :], 47.0, 92.0)
            gk_sub = gk_bool[idx]
            sig_sk = np.where(na_gk_skill[idx], 0.85, np.where(gk_sub, 0.45, 0.41))[:, None]
            ll_sk = -0.5 * ((s_adj[:, None] - k_grid) / sig_sk) ** 2

            u_sub = usia[idx][:, None]
            p_sub = pot[idx][:, None]
            diff_pk = p_sub - k_grid
            mature = ((~gk_sub[:, None]) & (u_sub >= 29.0)) | (gk_sub[:, None] & (u_sub >= 31.0))
            near_mat = ((~gk_sub[:, None]) & (u_sub == 28.0)) | (gk_sub[:, None] & (u_sub == 30.0))
            ll_pot = np.zeros_like(k_grid)
            ll_pot = np.where(diff_pk < -1.5, -6.5, ll_pot)
            ll_pot = np.where(mature & (diff_pk > 1.5), -4.5 - 0.8 * np.maximum(0.0, diff_pk - 2.0), ll_pot)
            ll_pot = np.where(near_mat & (diff_pk > 2.5), -2.0 * (diff_pk - 2.0), ll_pot)
            ll_pot = np.where((~mature) & (diff_pk == -1.0), -1.0, ll_pot)

            ll_v = np.zeros((m, K), dtype=float)
            ll_k = np.zeros((m, K), dtype=float)
            ll_g = np.zeros((m, K), dtype=float)

            for gkf, v_st, g_st in [(False, models["v_out"], models["g_out"]), (True, models["v_gk"], models["g_gk"])]:
                age_mat = 31.0 if gkf else 29.0
                loc_v = np.where(has_v[idx] & (gk_sub == gkf))[0]
                if len(loc_v) > 0:
                    gidx = idx[loc_v]
                    kf = k_grid[loc_v].reshape(-1)
                    ur = np.repeat(usia[gidx], K)
                    pmr = np.repeat(pm_mat[loc_v], K, axis=0)
                    pbr = np.repeat(pot[gidx], K)
                    obsr = np.repeat(log_v[gidx], K)
                    sigr = np.where(
                        gkf,
                        np.where(ur >= 32.0, 0.17, 0.068),
                        np.where(ur >= 33.0, 0.16, np.where(ur >= 29.0, 0.036, 0.050)),
                    )
                    mat_r = ur >= age_mat
                    lls, wts = [], []
                    for dp in (-1.0, 0.0, 1.0):
                        pr = pbr + dp
                        pred = _predict_fwd_v(v_st, kf, np.maximum(kf, pr), ur, pmr)
                        lls.append(_student_t_ll(obsr - pred, sigr, df_t=4.5))
                        wts.append(np.where(mat_r | (pr >= kf - 0.5), 1.0, 0.05))
                    wts_arr = np.stack(wts, axis=0)
                    wts_arr /= wts_arr.sum(axis=0, keepdims=True)
                    ll_v[loc_v] = logsumexp(np.stack(lls, axis=0) + np.log(wts_arr), axis=0).reshape(len(loc_v), K)

                loc_k = np.where(has_k[idx] & (gk_sub == gkf))[0]
                if len(loc_k) > 0:
                    gidx = idx[loc_k]
                    kf = k_grid[loc_k].reshape(-1)
                    ur = np.repeat(usia[gidx], K)
                    pmr = np.repeat(pm_mat[loc_k], K, axis=0)
                    lgr = np.repeat(liga[gidx], K)
                    rpr = np.repeat(rep[gidx], K)
                    lgg = np.repeat(log_g[gidx], K)
                    hgg = np.repeat(has_g[gidx], K)
                    gkr = np.full_like(kf, gkf, dtype=bool)
                    pbr = np.repeat(pot[gidx], K)
                    obsr = np.repeat(log_k[gidx], K)
                    sigr = np.where(gkf, 0.18, np.where(lgr >= 4, 0.08, np.where(lgr >= 2, 0.125, 0.16)))
                    kv_off = _predict_kv(models["kv"], kf, np.maximum(kf, pbr), ur, pmr, lgr, rpr, lgg, hgg, gkr)
                    mat_r = ur >= age_mat
                    lls, wts = [], []
                    for dp in (-1.0, 0.0, 1.0):
                        pr = pbr + dp
                        pred = _predict_fwd_v(v_st, kf, np.maximum(kf, pr), ur, pmr) + kv_off
                        lls.append(_student_t_ll(obsr - pred, sigr, df_t=4.5))
                        wts.append(np.where(mat_r | (pr >= kf - 0.5), 1.0, 0.05))
                    wts_arr = np.stack(wts, axis=0)
                    wts_arr /= wts_arr.sum(axis=0, keepdims=True)
                    ll_k[loc_k] = logsumexp(np.stack(lls, axis=0) + np.log(wts_arr), axis=0).reshape(len(loc_k), K)

                loc_g = np.where(has_g[idx] & (gk_sub == gkf))[0]
                if len(loc_g) > 0:
                    gidx = idx[loc_g]
                    kf = k_grid[loc_g].reshape(-1)
                    ur = np.repeat(usia[gidx], K)
                    pmr = np.repeat(pm_mat[loc_g], K, axis=0)
                    lgr = np.repeat(liga[gidx], K)
                    rpr = np.repeat(rep[gidx], K)
                    obsr = np.repeat(log_g[gidx], K)
                    pred = _predict_fwd_g(g_st, kf, ur, pmr, lgr, rpr)
                    ll_g[loc_g] = _student_t_ll(obsr - pred, 0.50, df_t=4.5).reshape(len(loc_g), K)

            ll_k_eff = np.where(has_v[idx][:, None], 0.15 * ll_k, ll_k)
            return k_grid, ll_sk, ll_pot, ll_v, ll_k_eff, ll_g

        def summarize(kg: np.ndarray, lp: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            lp_n = lp - logsumexp(lp, axis=1, keepdims=True)
            p = np.exp(lp_n)
            mu_ = np.sum(p * kg, axis=1)
            sd_ = np.sqrt(np.maximum(0.0, np.sum(p * (kg - mu_[:, None]) ** 2, axis=1)))
            km_ = kg[np.arange(len(kg)), np.argmax(p, axis=1)]
            pm_ = np.max(p, axis=1)
            return mu_, sd_, km_, pm_

        out = {
            k: np.zeros(n, dtype=float)
            for k in ("mu", "sd", "k_map", "p_max", "mu_sk_pot", "mu_v_only", "mu_k_only", "mu_no_snap")
        }
        pos_post = pos_mat.copy()

        k_idx = np.where(known)[0]
        if len(k_idx) > 0:
            kg, lsk, lpot, lv, lk, lg = score_candidates(k_idx, active[k_idx], pos_mat[k_idx])
            lp = lsk + lpot + lv + lk + 0.35 * lg
            out["mu"][k_idx], out["sd"][k_idx], out["k_map"][k_idx], out["p_max"][k_idx] = summarize(kg, lp)
            out["mu_sk_pot"][k_idx], *_ = summarize(kg, lsk + lpot)
            out["mu_v_only"][k_idx], *_ = summarize(kg, 0.25 * lsk + lpot + lv)
            out["mu_k_only"][k_idx], *_ = summarize(kg, lsk + lpot + lk + 0.35 * lg)
            out["mu_no_snap"][k_idx], *_ = summarize(kg, 0.5 * lp)

        m_idx = np.where(~known)[0]
        if len(m_idx) > 0:
            m = len(m_idx)
            P_out = len(out_pos_idxs)
            all_kg = np.zeros((m, P_out, K), dtype=float)
            all_lp = np.full((m, P_out, K), -1e9, dtype=float)
            all_lsk = np.full((m, P_out, K), -1e9, dtype=float)
            all_lv = np.full((m, P_out, K), -1e9, dtype=float)
            all_lk = np.full((m, P_out, K), -1e9, dtype=float)
            for pi, ci in enumerate(out_pos_idxs):
                pm_one = np.zeros((m, C), dtype=float)
                pm_one[:, ci] = 1.0
                s_p = smat[m_idx, ci]
                kg, lsk, lpot, lv, lk, lg = score_candidates(m_idx, s_p, pm_one)
                prior_p = np.log(np.clip(probs[m_idx, ci], 1e-6, 1.0))[:, None]
                all_kg[:, pi, :] = kg
                all_lp[:, pi, :] = prior_p + lsk + lpot + lv + lk + 0.35 * lg
                all_lsk[:, pi, :] = prior_p + lsk + lpot
                all_lv[:, pi, :] = prior_p + 0.25 * lsk + lpot + lv
                all_lk[:, pi, :] = prior_p + lsk + lpot + lk + 0.35 * lg
            flat_kg = all_kg.reshape(m, -1)
            flat_lp = all_lp.reshape(m, -1)
            out["mu"][m_idx], out["sd"][m_idx], _, out["p_max"][m_idx] = summarize(flat_kg, flat_lp)
            out["k_map"][m_idx] = np.round(out["mu"][m_idx])
            out["mu_sk_pot"][m_idx], *_ = summarize(flat_kg, all_lsk.reshape(m, -1))
            out["mu_v_only"][m_idx], *_ = summarize(flat_kg, all_lv.reshape(m, -1))
            out["mu_k_only"][m_idx], *_ = summarize(flat_kg, all_lk.reshape(m, -1))
            out["mu_no_snap"][m_idx], *_ = summarize(flat_kg, 0.5 * flat_lp)
            jp = np.exp(flat_lp - logsumexp(flat_lp, axis=1, keepdims=True)).reshape(m, P_out, K)
            p_marg = jp.sum(axis=2)
            pos_post[m_idx] = 0.0
            for pi, ci in enumerate(out_pos_idxs):
                pos_post[m_idx, ci] = p_marg[:, pi]

        out["pos_post"] = pos_post
        return out

    def _build_feature_frame(self, raw_df: pd.DataFrame, *, fitting: bool) -> pd.DataFrame:
        if not self.add_engineered_features:
            return self._build_baseline_frame(raw_df, fitting=fitting)

        d = raw_df.copy()
        is_gk = self._infer_is_goalkeeper(d)
        gk_mask = is_gk == 1.0
        na_kp = d["kiper_posisi"].isna().to_numpy(bool) if "kiper_posisi" in d.columns else np.zeros(len(d), dtype=bool)
        na_kr = d["kiper_refleks"].isna().to_numpy(bool) if "kiper_refleks" in d.columns else np.zeros(len(d), dtype=bool)
        na_gk_skill = gk_mask & (na_kp | na_kr)

        if fitting:
            self.bayes_state_ = {}
            self.categorical_cols_ = [
                c
                for c in d.columns
                if c in REGRESSION_CATEGORICAL_COLS
                or pd.api.types.is_string_dtype(d[c])
                or pd.api.types.is_object_dtype(d[c])
            ]
            self.missing_indicator_cols_ = [c for c in d.columns if d[c].isna().any()]
            self.smart_imputers_ = {}
            for target_col, pred_cols in SMART_IMPUTE_SPECS:
                if target_col in d.columns and all(c in d.columns for c in pred_cols):
                    ok = d[target_col].notna()
                    if ok.sum() >= 20:
                        med_map = {c: float(d[c].median()) for c in pred_cols}
                        X_imp = d.loc[ok, list(pred_cols)].fillna(med_map).to_numpy(dtype=float)
                        y_imp = d.loc[ok, target_col].to_numpy(dtype=float)
                        self.smart_imputers_[target_col] = (
                            list(pred_cols),
                            Ridge(alpha=1.0).fit(X_imp, y_imp),
                            med_map,
                        )

        for target_col, (pred_cols, imp_mdl, med_map) in self.smart_imputers_.items():
            if target_col in d.columns and d[target_col].isna().any():
                na_mask = d[target_col].isna()
                d[target_col] = d[target_col].astype(float)
                X_na = d.loc[na_mask, pred_cols].fillna(med_map).to_numpy(dtype=float)
                d.loc[na_mask, target_col] = imp_mdl.predict(X_na)

        if self.round_league_level and "level_liga" in d.columns:
            d["level_liga"] = d["level_liga"].round()

        cat_set = set(self.categorical_cols_)
        non_money_num = [c for c in d.columns if c not in cat_set and c not in REGRESSION_MONETARY_COLS]
        if fitting:
            self.numeric_impute_cols_ = non_money_num
            global_med = d[non_money_num].median(numeric_only=True).fillna(0.0)
            gk_med = d.loc[gk_mask, non_money_num].median(numeric_only=True).fillna(global_med) if gk_mask.any() else global_med
            out_med = d.loc[~gk_mask, non_money_num].median(numeric_only=True).fillna(global_med) if (~gk_mask).any() else global_med
            self.medians_global_ = {c: float(global_med[c]) for c in non_money_num}
            self.medians_gk_ = {c: float(gk_med[c]) for c in non_money_num}
            self.medians_outfield_ = {c: float(out_med[c]) for c in non_money_num}

        for col in self.numeric_impute_cols_:
            if d[col].isna().any():
                d[col] = d[col].astype(float)
                d.loc[gk_mask & d[col].isna(), col] = self.medians_gk_[col]
                d.loc[(~gk_mask) & d[col].isna(), col] = self.medians_outfield_[col]

        # Skor rating domain per posisi lengkap dengan offset resmi (+2 Bek Sayap, +1 Kiper/CDM/Gelandang Sayap).
        pos_scores: dict[str, np.ndarray] = {}
        for pname, weights in FIFA_POSITION_WEIGHTS.items():
            s = np.full(len(d), FIFA_POSITION_OFFSETS[pname], dtype=float)
            for col, w in weights.items():
                if pname == "Kiper" and col == "kiper_menendang":
                    # Denoising kiper_menendang memakai kekuatan_tembakan (~0.75 * kiper_menendang).
                    s += 0.025 * d["kiper_menendang"].to_numpy(dtype=float) + 0.03333 * d["kekuatan_tembakan"].to_numpy(dtype=float)
                else:
                    s += w * d[col].to_numpy(dtype=float)
            pos_scores[pname] = s
        score_names = list(FIFA_POSITION_WEIGHTS.keys())
        score_mat = np.column_stack([pos_scores[p] for p in score_names])
        sorted_s = np.sort(score_mat, axis=1)
        fifa_max = sorted_s[:, -1]
        fifa_2nd = sorted_s[:, -2]

        raw_pos = d["posisi_utama"].where(~(d["posisi_utama"].isna() & gk_mask), "Kiper")
        pos_sym = raw_pos.map(lambda x: SYMMETRIC_POSITION_MAP.get(x, x) if pd.notna(x) else np.nan)
        pos_na = pos_sym.isna().astype(float).to_numpy()
        known_pos = pos_na == 0.0

        sk_out = d[list(OUTFIELD_SKILL_COLS)].to_numpy(dtype=float)
        kaki_r = (d["kaki_dominan"] == "Kanan").to_numpy(dtype=float)[:, None]
        pos_clf_X = np.hstack([
            d[list(ALL_SKILL_COLS) + ["tinggi_cm", "berat_kg", "usia", "gerakan_skill", "kaki_lemah"]].to_numpy(dtype=float),
            kaki_r,
            sk_out - sk_out.mean(axis=1, keepdims=True),
            score_mat,
            score_mat - fifa_max[:, None],
        ])
        if fitting:
            self.pos_imputer_scaler_ = StandardScaler().fit(pos_clf_X[known_pos])
            self.pos_imputer_clf_ = LogisticRegression(
                C=1.0, max_iter=2000, random_state=self.random_state
            ).fit(
                self.pos_imputer_scaler_.transform(pos_clf_X[known_pos]),
                pos_sym.loc[known_pos].astype(str),
            )
        classes = list(self.pos_imputer_clf_.classes_)
        probs = self.pos_imputer_clf_.predict_proba(self.pos_imputer_scaler_.transform(pos_clf_X))
        smat_c = np.column_stack([pos_scores[c] for c in classes])
        pos_mat = np.zeros((len(d), len(classes)), dtype=float)
        active = np.zeros(len(d), dtype=float)
        for row_i, p_val in enumerate(pos_sym.to_numpy()):
            if pd.notna(p_val) and str(p_val) in classes:
                ci = classes.index(str(p_val))
                pos_mat[row_i, ci] = 1.0
                active[row_i] = smat_c[row_i, ci]
            else:
                pos_mat[row_i] = probs[row_i]
                active[row_i] = float(np.dot(probs[row_i], smat_c[row_i]))

        usia = d["usia"].to_numpy(dtype=float)
        pot = d["potensi"].to_numpy(dtype=float)
        rep = d["reputasi_internasional"].to_numpy(dtype=float)
        liga_round = d["level_liga"].to_numpy(dtype=float)
        u_clip = np.clip(usia, 17, 38).astype(int).reshape(-1, 1)

        val_raw = d["nilai_pasar"].to_numpy(dtype=float)
        kl_raw = d["klausul_pelepasan"].to_numpy(dtype=float)
        gaji_raw = d["gaji"].to_numpy(dtype=float)
        has_v = (~np.isnan(val_raw)) & (val_raw > 0.0)
        has_k = (~np.isnan(kl_raw)) & (kl_raw > 0.0)
        has_g = (~np.isnan(gaji_raw)) & (gaji_raw > 0.0)
        log_v = np.where(has_v, np.log(np.clip(val_raw, 1.0, None)), 0.0)
        log_k = np.where(has_k, np.log(np.clip(kl_raw, 1.0, None)), 0.0)
        log_g = np.where(has_g, np.log(np.clip(gaji_raw, 1.0, None)), 0.0)

        # EM 2-pass unsupervised untuk posterior Bayes diskrit gabungan (k, posisi) tanpa target y.
        if fitting:
            r_curr = active.copy()
            sw_curr: np.ndarray | None = None
            pos_bias = np.zeros(len(classes), dtype=float)
            for it in range(2):
                models_it = {
                    "v_out": _fit_fwd_v_state(
                        r_curr, pot, usia, pos_mat, log_v, known_pos & has_v & (~gk_mask),
                        sample_weight=sw_curr, gk_mode=False, use_roh=(it >= 1),
                    ),
                    "v_gk": _fit_fwd_v_state(
                        r_curr, pot, usia, pos_mat, log_v, known_pos & has_v & gk_mask,
                        sample_weight=sw_curr, gk_mode=True, use_roh=(it >= 1),
                    ),
                    "kv": _fit_kv_state(
                        r_curr, pot, usia, pos_mat, liga_round, rep, log_g, has_g, gk_mask,
                        log_v, log_k, known_pos & has_v & has_k,
                    ),
                    "g_out": _fit_fwd_g_state(
                        r_curr, usia, pos_mat, liga_round, rep, log_g, known_pos & has_g & (~gk_mask),
                    ),
                    "g_gk": _fit_fwd_g_state(
                        r_curr, usia, pos_mat, liga_round, rep, log_g, known_pos & has_g & gk_mask,
                    ),
                }
                b_out = self._compute_joint_discrete_bayes(
                    active, smat_c, pos_mat, probs, classes, known_pos, is_gk, na_gk_skill,
                    usia, pot, rep, liga_round, log_v, has_v, log_k, has_k, log_g, has_g,
                    models_it, pos_bias,
                )
                if it == 0:
                    r_curr = b_out["k_map"]
                    sw_curr = np.clip(b_out["p_max"] ** 2, 0.15, 1.0)
                    for ci in range(len(classes)):
                        mk_c = known_pos & (pos_mat[:, ci] > 0.5) & has_v
                        if mk_c.sum() > 20:
                            pos_bias[ci] = float(np.clip(np.mean(b_out["mu"][mk_c] - active[mk_c]), -0.15, 0.15))
                else:
                    self.bayes_state_ = {"models": models_it, "pos_bias": pos_bias.copy()}
        else:
            b_out = self._compute_joint_discrete_bayes(
                active, smat_c, pos_mat, probs, classes, known_pos, is_gk, na_gk_skill,
                usia, pot, rep, liga_round, log_v, has_v, log_k, has_k, log_g, has_g,
                self.bayes_state_["models"], self.bayes_state_["pos_bias"],
            )

        pos_post = b_out["pos_post"]
        act_post = np.sum(pos_post * smat_c, axis=1)
        b_mu = b_out["mu"]
        b_sd = b_out["sd"]
        b_kmap = b_out["k_map"]
        b_pmax = b_out["p_max"]
        b_mu_sk_pot = b_out["mu_sk_pot"]
        b_mu_v = b_out["mu_v_only"]
        b_mu_k = b_out["mu_k_only"]
        b_mu_soft = b_out["mu_no_snap"]
        b_d = b_mu - act_post
        b_d_v = b_mu_v - act_post
        b_d_k = b_mu_k - act_post

        # Imputasi finansial bersih (nilai <= 0 & NaN diimputasi agar tidak memicu outlier 30+ sigma).
        gaji_log_raw = np.where(has_g, np.log1p(np.clip(gaji_raw, 0.0, None)), np.nan)
        gaji_ctx = np.column_stack([act_post, fifa_max, pot, usia, rep, liga_round, is_gk])
        if fitting:
            self.gaji_imputer_ = Ridge(alpha=1.0).fit(gaji_ctx[has_g], gaji_log_raw[has_g])
        gaji_log = np.where(has_g, gaji_log_raw, self.gaji_imputer_.predict(gaji_ctx))

        val_log_raw = np.where(has_v, np.log1p(np.clip(val_raw, 0.0, None)), np.nan)
        kl_log_raw = np.where(has_k, np.log1p(np.clip(kl_raw, 0.0, None)), np.nan)
        cross_ctx = np.hstack([usia[:, None], pot[:, None], gaji_log[:, None], liga_round[:, None], act_post[:, None], pos_post])
        if fitting:
            both = has_v & has_k
            self.kl_to_val_imputer_ = Ridge(alpha=1.0).fit(np.hstack([kl_log_raw[both, None], cross_ctx[both]]), val_log_raw[both])
            self.val_to_kl_imputer_ = Ridge(alpha=1.0).fit(np.hstack([val_log_raw[both, None], cross_ctx[both]]), kl_log_raw[both])
        val_c = val_log_raw.copy()
        need_v = (~has_v) & has_k
        if need_v.any():
            val_c[need_v] = self.kl_to_val_imputer_.predict(np.hstack([kl_log_raw[need_v, None], cross_ctx[need_v]]))
        kl_c = kl_log_raw.copy()
        need_k = (~has_k) & has_v
        if need_k.any():
            kl_c[need_k] = self.val_to_kl_imputer_.predict(np.hstack([val_log_raw[need_k, None], cross_ctx[need_k]]))

        imp_ctx = np.hstack([
            act_post[:, None], fifa_max[:, None], pot[:, None], usia[:, None],
            np.maximum(0.0, 28.0 - usia)[:, None], np.maximum(0.0, usia - 28.0)[:, None],
            gaji_log[:, None], rep[:, None], liga_round[:, None], pos_post,
        ])
        if fitting:
            self.money_val_imputer_ = Ridge(alpha=1.0).fit(imp_ctx[~np.isnan(val_c)], val_c[~np.isnan(val_c)])
            self.money_kl_imputer_ = Ridge(alpha=1.0).fit(imp_ctx[~np.isnan(kl_c)], kl_c[~np.isnan(kl_c)])
        val_log = np.where(np.isnan(val_c), self.money_val_imputer_.predict(imp_ctx), val_c)
        kl_log = np.where(np.isnan(kl_c), self.money_kl_imputer_.predict(imp_ctx), kl_c)

        sorted_tech = np.sort(d[list(TECH_TOPK_COLS)].to_numpy(dtype=float), axis=1)
        pot_diff = pot - act_post
        u_u28 = np.maximum(0.0, 28.0 - usia)
        u_o28 = np.maximum(0.0, usia - 28.0)
        u_o32 = np.maximum(0.0, usia - 32.0)
        u_ge28 = (usia >= 28.0).astype(float)

        feats: dict[str, np.ndarray] = {c: d[c].to_numpy(dtype=float) for c in ALL_SKILL_COLS}
        feats.update({
            "potensi": pot,
            "usia": usia,
            "reputasi_internasional": rep,
            "tinggi_cm": d["tinggi_cm"].to_numpy(dtype=float),
            "berat_kg": d["berat_kg"].to_numpy(dtype=float),
            "bmi": d["berat_kg"].to_numpy(dtype=float) / ((d["tinggi_cm"].to_numpy(dtype=float) / 100.0) ** 2),
            "level_liga": liga_round,
            "kaki_lemah": d["kaki_lemah"].to_numpy(dtype=float),
            "gerakan_skill": d["gerakan_skill"].to_numpy(dtype=float),
            "is_kiper": is_gk,
            "pos_na": pos_na,
            "has_v": has_v.astype(float),
            "has_k": has_k.astype(float),
            "val_zero": (np.nan_to_num(val_raw, nan=-1.0) <= 0.0).astype(float),
            "gaji_zero": (~has_g).astype(float),
            "val_log": val_log,
            "kl_log": kl_log,
            "gaji_log": gaji_log,
            "money_avg": 0.5 * (val_log + kl_log),
            "kl_minus_val": kl_log - val_log,
            "fifa_active": act_post,
            "fifa_active_prior": active,
            "fifa_max": fifa_max,
            "fifa_2nd": fifa_2nd,
            "fifa_gap_1_2": fifa_max - fifa_2nd,
            "fifa_active_minus_max": act_post - fifa_max,
            "pot_diff": pot_diff,
            "pot_diff_pos": np.maximum(0.0, pot_diff),
            "pot_diff_neg": np.maximum(0.0, -pot_diff),
            "top5_skill": sorted_tech[:, -5:].mean(axis=1),
            "top10_skill": sorted_tech[:, -10:].mean(axis=1),
            "u_ge28": u_ge28,
            "u_u28": u_u28,
            "u_o28": u_o28,
            "u_o32": u_o32,
            "usia_sq": (usia - 27.0) ** 2,
            "bayes_mu": b_mu,
            "bayes_k_map": b_kmap,
            "bayes_sd": b_sd,
            "bayes_pmax": b_pmax,
            "bayes_mu_sk_pot": b_mu_sk_pot,
            "bayes_mu_v": b_mu_v,
            "bayes_mu_k": b_mu_k,
            "bayes_mu_soft": b_mu_soft,
            "bayes_d": b_d,
            "bayes_d_v": b_d_v,
            "bayes_d_k": b_d_k,
            "bayes_d_x_pmax": b_d * b_pmax,
            "bayes_d_x_sd": b_d * b_sd,
            "bayes_mu_minus_soft": b_mu - b_mu_soft,
            "bayes_kmap_minus_mu": b_kmap - b_mu,
            "bayes_shift_has_v": (b_mu - b_mu_sk_pot) * has_v.astype(float),
            "bayes_shift_no_v": (b_mu - b_mu_sk_pot) * (~has_v).astype(float),
            "bayes_d_x_u_ge28": b_d * u_ge28,
            "bayes_d_x_u_u28": b_d * u_u28,
            "bayes_d_x_pos_na": b_d * pos_na,
            "bayes_d_x_gk": b_d * is_gk,
            "bayes_d_sq": b_d ** 2,
            "bayes_d_abs": np.abs(b_d),
        })
        for pname in score_names:
            feats[f"fifa_{pname}"] = pos_scores[pname]
        for knot in (23.0, 26.0, 28.0, 30.0, 33.0):
            feats[f"u_under_{int(knot)}"] = np.maximum(0.0, knot - usia)
            feats[f"u_over_{int(knot)}"] = np.maximum(0.0, usia - knot)
            feats[f"pot_x_u_under_{int(knot)}"] = pot * np.maximum(0.0, knot - usia)
            feats[f"pot_x_u_over_{int(knot)}"] = pot * np.maximum(0.0, usia - knot)
        base_df = pd.DataFrame(feats, index=d.index)

        cat_in = pd.DataFrame({
            "pos12": raw_pos.fillna("Tidak Diketahui").astype(str),
            "rep": rep.astype(int).astype(str),
            "liga": liga_round.astype(int).astype(str),
            "kaki": d["kaki_dominan"].fillna("Tidak Diketahui").astype(str),
            "badan": d["tipe_badan"].fillna("Tidak Diketahui").astype(str),
        }, index=d.index)
        val5 = np.column_stack([val_log, kl_log, usia, pot, gaji_log])
        sp1d_in = np.column_stack([val_log, kl_log, usia, pot, act_post, pot_diff, gaji_log, b_d, b_d_v, b_sd])

        if fitting:
            self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(cat_in)
            self.ohe_feature_names_ = list(self.ohe_.get_feature_names_out(cat_in.columns))
            self.age_ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(u_clip)
            self.liga_ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(liga_round.astype(int).reshape(-1, 1))
            self.val5_scaler_ = StandardScaler().fit(val5)
            self.poly3_ = PolynomialFeatures(degree=3, include_bias=False).fit(self.val5_scaler_.transform(val5))
            self.sp1d_ = SplineTransformer(n_knots=7, degree=3, extrapolation="constant", include_bias=False).fit(sp1d_in)
            self.sp_val_ = SplineTransformer(n_knots=5, degree=2, extrapolation="constant", include_bias=False).fit(val_log[:, None])
            self.sp_age_ = SplineTransformer(n_knots=5, degree=2, extrapolation="constant", include_bias=False).fit(usia[:, None])
            self.sp_pot_ = SplineTransformer(n_knots=5, degree=2, extrapolation="constant", include_bias=False).fit(pot[:, None])
            self.sp_act_ = SplineTransformer(n_knots=5, degree=2, extrapolation="constant", include_bias=False).fit(act_post[:, None])
            self.interaction_means_ = {c: float(base_df[c].mean()) for c in base_df.columns}

        cat_mat = self.ohe_.transform(cat_in)
        age_oh = self.age_ohe_.transform(u_clip)
        liga_oh = self.liga_ohe_.transform(liga_round.astype(int).reshape(-1, 1))
        poly3_mat = self.poly3_.transform(self.val5_scaler_.transform(val5))[:, 5:]
        sp1d_mat = self.sp1d_.transform(sp1d_in)
        bv = self.sp_val_.transform(val_log[:, None])
        bu = self.sp_age_.transform(usia[:, None])
        bp = self.sp_pot_.transform(pot[:, None])
        ba = self.sp_act_.transform(act_post[:, None])

        M = self.interaction_means_
        val_c0 = val_log - M["val_log"]
        kl_c0 = kl_log - M["kl_log"]
        pot_c0 = pot - M["potensi"]
        gaji_c0 = gaji_log - M["gaji_log"]
        act_c0 = act_post - M["fifa_active"]
        pdiff_c0 = pot_diff - M["pot_diff"]

        part_dfs: list[pd.DataFrame] = [
            base_df,
            pd.DataFrame(pos_post, columns=[f"pos_prob_{c}" for c in classes], index=d.index),
            pd.DataFrame(cat_mat, columns=self.ohe_feature_names_, index=d.index),
        ]

        if self.add_position_interactions:
            shared_pos_attrs = (
                "val_log", "kl_log", "gaji_log", "potensi", "usia",
                "pot_diff", "u_u28", "u_o28", "u_ge28", "fifa_active", "top5_skill",
                "bayes_mu", "bayes_d", "bayes_d_v", "bayes_sd",
            )
            pos_inter: dict[str, np.ndarray] = {}
            for ci, cname in enumerate(classes):
                pv = pos_post[:, ci]
                skill_subset = GK_INTERACTION_SKILL_COLS if cname == "Kiper" else OUTFIELD_SKILL_COLS
                for attr in dict.fromkeys((*skill_subset, *shared_pos_attrs)):
                    pos_inter[f"pos_{cname}__x__{attr}"] = pv * (base_df[attr].to_numpy(dtype=float) - M[attr])
            part_dfs.append(pd.DataFrame(pos_inter, index=d.index))

            basis_mat = np.hstack([
                age_oh,
                poly3_mat,
                sp1d_mat,
                (bv[:, :, None] * bu[:, None, :]).reshape(len(d), -1),
                (bv[:, :, None] * bp[:, None, :]).reshape(len(d), -1),
                (bu[:, :, None] * bp[:, None, :]).reshape(len(d), -1),
                (ba[:, :, None] * bu[:, None, :]).reshape(len(d), -1),
                bv * is_gk[:, None],
                bu * is_gk[:, None],
                age_oh * val_c0[:, None],
                age_oh * kl_c0[:, None],
                age_oh * pot_c0[:, None],
                age_oh * act_c0[:, None],
                age_oh * is_gk[:, None],
                age_oh * b_d[:, None],
                age_oh * b_d_v[:, None],
                liga_oh * gaji_c0[:, None],
                liga_oh * val_c0[:, None],
            ])
            part_dfs.append(
                pd.DataFrame(
                    basis_mat,
                    columns=[f"basis_{i}" for i in range(basis_mat.shape[1])],
                    index=d.index,
                )
            )

            extra_inter = {
                "pos_na_x_val": pos_na * val_c0,
                "pos_na_x_kl": pos_na * kl_c0,
                "pos_na_x_pot": pos_na * pot_c0,
                "pos_na_x_usia": pos_na * (usia - 27.0),
                "pos_na_x_fifa2nd": pos_na * (fifa_2nd - M["fifa_2nd"]),
                "pos_na_x_gaji": pos_na * gaji_c0,
                "pos_na_x_fifamax": pos_na * (fifa_max - M["fifa_max"]),
                "pdiff_x_u_ge28": pdiff_c0 * u_ge28,
                "pdiff_x_u_u28": pdiff_c0 * u_u28,
                "pdiff_x_u_o28": pdiff_c0 * u_o28,
                "pdiff_x_val": pdiff_c0 * val_c0,
                "gk_x_val_x_usia": is_gk * val_c0 * (usia - 27.0),
                "gk_x_pot_x_u_o28": is_gk * pot_c0 * u_o28,
                "gk_x_u_o32": is_gk * u_o32,
            }
            for rl in (2, 3, 4, 5):
                rm = (rep == rl).astype(float)
                extra_inter[f"rep{rl}_x_act"] = rm * act_c0
                extra_inter[f"rep{rl}_x_val"] = rm * val_c0
                extra_inter[f"rep{rl}_x_pot"] = rm * pot_c0
                extra_inter[f"rep{rl}_x_bmu"] = rm * (b_mu - M["bayes_mu"])
            part_dfs.append(pd.DataFrame(extra_inter, index=d.index))

        full_df = pd.concat(part_dfs, axis=1)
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
