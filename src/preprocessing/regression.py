# Pipeline preprocessing regresi rating pemain sepak bola.
# Seluruh statistik imputasi, OHE, centering interaksi, EM Bayes diskrit valuasi, scaler, dan PCA di-fit hanya di train.
# Ref Student-t IRLS & EM: Lange, Little, & Taylor (1989), JASA 84(408), 881-896.

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logsumexp, ndtr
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
FIFA_SIG_JIT: dict[str, float] = {
    cname: float(
        np.sqrt(
            (2.0 / 3.0)
            * (
                (0.21**2 * 4 + 0.11**2 + 0.025**2 + (0.025 / 0.75) ** 2)
                if cname == "Kiper"
                else sum(v**2 for v in wdict.values())
            )
        )
    )
    for cname, wdict in FIFA_POSITION_WEIGHTS.items()
}
_V11_AGE_BINS = ((0, 20), (20, 23), (23, 26), (26, 29), (29, 31), (31, 33), (33, 36), (36, 99))


def _student_t_ll(err: np.ndarray, sigma: np.ndarray | float, df_t: float = 3.8) -> np.ndarray:
    return -0.5 * (df_t + 1.0) * np.log1p((err / sigma) ** 2 / df_t)


def _robust_mad_sigma(vals: np.ndarray, lo: float, hi: float = 0.22) -> float:
    if len(vals) < 15:
        return 0.08
    mad = float(np.median(np.abs(vals - np.median(vals))))
    return float(np.clip(1.4826 * mad, lo, hi))


def _boxcar_gauss_ll(
    s_obs: np.ndarray,
    k_cand: np.ndarray,
    sig_jit: np.ndarray,
    rep: np.ndarray,
    na_gk: np.ndarray,
    sk_scale: float = 1.10,
) -> np.ndarray:
    sig = np.where(na_gk[:, None], np.maximum(sig_jit * sk_scale, 0.85), sig_jit * sk_scale)
    p0 = np.maximum(ndtr((k_cand + 0.5 - s_obs) / sig) - ndtr((k_cand - 0.5 - s_obs) / sig), 1e-12)
    p1 = np.maximum(ndtr((k_cand - 0.5 - s_obs) / sig) - ndtr((k_cand - 1.5 - s_obs) / sig), 1e-12)
    p2 = np.maximum(ndtr((k_cand - 1.5 - s_obs) / sig) - ndtr((k_cand - 2.5 - s_obs) / sig), 1e-12)
    w1 = np.where((rep[:, None] >= 2) & (s_obs >= 79.0), np.where(s_obs >= 83.5, 0.45, 0.20), 0.0)
    w2 = np.where((rep[:, None] >= 3) & (s_obs >= 82.5), 0.18, 0.0)
    w0 = np.maximum(1.0 - w1 - w2, 0.35)
    return np.log(np.maximum(w0 * p0 + w1 * p1 + w2 * p2, 1e-12))


def _fit_gap_prior_table(usia: np.ndarray, pot: np.ndarray, is_gk: np.ndarray, r_est: np.ndarray) -> np.ndarray:
    # Tabel log P(g = pot_true - k | is_gk, usia) bentuk (2, 25, 28) untuk usia 16..40 dan gap 0..27.
    u_int = np.clip(np.round(usia), 16, 40).astype(int)
    g_raw = np.round(pot - r_est).astype(int)
    tab = np.zeros((2, 25, 28), dtype=float)
    for gk_flag in (0, 1):
        m_gk = is_gk.astype(int) == gk_flag
        for u in range(16, 41):
            w_u = np.exp(-0.5 * ((u_int - u) / (1.2 if gk_flag else 0.7)) ** 2) * m_gk
            if w_u.sum() < 10.0:
                w_u = np.exp(-0.5 * ((u_int - u) / 2.5) ** 2) * m_gk
            p_m1 = float(w_u[g_raw == -1].sum() / max(float(w_u.sum()), 1e-9))
            p_g0 = float(np.clip(p_m1 / 0.31, 0.0, 0.995))
            if u <= 24:
                probs = np.full(28, 1.0 / 27.0, dtype=float)
                probs[0] = 0.002 if u <= 23 else 0.008
                probs[1:] = (1.0 - probs[0]) / 27.0
            else:
                cnts = np.zeros(28, dtype=float)
                cnts[0] = p_g0 * float(w_u.sum()) + 0.5
                for g in range(1, 28):
                    cnts[g] = float(w_u[g_raw == g].sum()) + 0.25
                cnts[1] = max(0.25, cnts[1] - 0.31 * p_g0 * float(w_u.sum()))
                if u >= 30 and gk_flag == 0:
                    cnts[0] = max(cnts[0], 0.97 * float(cnts.sum()))
                probs = cnts / float(cnts.sum())
            tab[gk_flag, u - 16] = np.log(np.maximum(probs, 1e-6))
    return tab


def _build_fwd_v_matrix(
    st: dict[str, Any],
    rv: np.ndarray,
    pv: np.ndarray,
    us: np.ndarray,
    pm: np.ndarray,
) -> np.ndarray:
    pg = np.where(us >= st["age_mat"], 0.0, np.maximum(0.0, pv - rv))
    uc = np.clip(us, 16, 38).astype(int).reshape(-1, 1)
    gc_i = np.clip(np.round(pg), 0, 16).astype(int).reshape(-1, 1)
    br = st["sp_r"].transform(rv[:, None])
    br2 = st["sp_r2"].transform(rv[:, None])
    bg = st["sp_g"].transform(pg[:, None])
    bu = st["sp_u"].transform(us[:, None])
    br3 = st["sp_r3"].transform(rv[:, None])
    bg3 = st["sp_g3"].transform(pg[:, None])
    bu3 = st["sp_u3"].transform(us[:, None])
    aoh = st["aoh"].transform(uc)
    goh = st["goh"].transform(gc_i)
    n = len(rv)
    t_ru = (br2[:, :, None] * bu[:, None, :]).reshape(n, -1)
    t_rg = (br2[:, :, None] * bg[:, None, :]).reshape(n, -1)
    t_gu = (bg[:, :, None] * bu[:, None, :]).reshape(n, -1)
    t3 = (br3[:, :, None, None] * bg3[:, None, :, None] * bu3[:, None, None, :]).reshape(n, -1)
    rc = np.clip((rv - 66.0) / 7.0, -3.0, 4.0)
    gc = np.clip(pg / 5.0, 0.0, 5.0)
    # Indikator step function diskrit pada batas pot_gap = 6, 7, 8 (lonjakan valuasi FIFA usia 22..25).
    c6 = (pg >= 5.5).astype(float)[:, None]
    c7 = (pg >= 6.5).astype(float)[:, None]
    c8 = (pg >= 7.5).astype(float)[:, None]
    cols = [
        br, bg, bu, aoh, goh,
        t_ru, t_rg, t_gu, t3,
        aoh * rc[:, None], aoh * gc[:, None], goh * rc[:, None],
        c6 * aoh, c7 * aoh, c8 * aoh,
        c6 * br2, c7 * br2, c8 * br2,
    ]
    if st["use_roh"]:
        cols.append(st["roh_i"].transform(np.clip(np.round(rv), 47, 91).astype(int).reshape(-1, 1)))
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
    use_roh: bool = False,
    delta: float = 0.035,
    n_iter: int = 4,
    alpha: float = 15.0,
) -> dict[str, Any]:
    age_mat = 29.0
    pgap = np.where(usia >= age_mat, 0.0, np.maximum(0.0, pot_vec - r_vec))
    u_clip = np.clip(usia, 16, 38).astype(int).reshape(-1, 1)
    g_clip = np.clip(np.round(pgap), 0, 16).astype(int).reshape(-1, 1)
    r_clip = np.clip(np.round(r_vec), 47, 91).astype(int).reshape(-1, 1)
    st: dict[str, Any] = {
        "age_mat": age_mat,
        "use_roh": use_roh,
        "sp_r": SplineTransformer(n_knots=25, degree=3, extrapolation="linear", include_bias=False).fit(r_vec[mask, None]),
        "sp_r2": SplineTransformer(n_knots=8, degree=2, extrapolation="constant", include_bias=False).fit(r_vec[mask, None]),
        "sp_g": SplineTransformer(n_knots=7, degree=2, extrapolation="constant", include_bias=False).fit(pgap[mask, None]),
        "sp_u": SplineTransformer(n_knots=9, degree=2, extrapolation="constant", include_bias=False).fit(usia[mask, None]),
        "sp_r3": SplineTransformer(n_knots=5, degree=2, extrapolation="constant", include_bias=False).fit(r_vec[mask, None]),
        "sp_g3": SplineTransformer(n_knots=4, degree=2, extrapolation="constant", include_bias=False).fit(pgap[mask, None]),
        "sp_u3": SplineTransformer(n_knots=5, degree=2, extrapolation="constant", include_bias=False).fit(usia[mask, None]),
        "aoh": OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(u_clip[mask]),
        "goh": OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(g_clip[mask]),
        "roh_i": OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(r_clip[mask]),
    }
    X_m = _build_fwd_v_matrix(st, r_vec[mask], pot_vec[mask], usia[mask], pos_mat[mask])
    st["sc"] = StandardScaler().fit(X_m)
    Xs = st["sc"].transform(X_m)
    y_m = y_log[mask]
    base_w = sample_weight[mask] if sample_weight is not None else np.ones(len(y_m), dtype=float)
    sw = base_w.copy()
    mdl = Ridge(alpha=alpha)
    for _ in range(n_iter):
        mdl = Ridge(alpha=alpha).fit(Xs, y_m, sample_weight=sw)
        sw = base_w / (1.0 + ((y_m - mdl.predict(Xs)) / delta) ** 2)
    st["mdl"] = mdl
    return st


def _predict_fwd_v(st: dict[str, Any], rv: np.ndarray, pv: np.ndarray, us: np.ndarray, pm: np.ndarray) -> np.ndarray:
    X = _build_fwd_v_matrix(st, rv, pv, us, pm)
    return st["mdl"].predict(st["sc"].transform(X))


def _build_gk_delta_matrix(st: dict[str, Any], rv: np.ndarray, pv: np.ndarray, us: np.ndarray) -> np.ndarray:
    pgg = np.where(us >= 32.0, 0.0, np.maximum(0.0, pv - rv))
    br = st["sp_r"].transform(rv[:, None])
    bu = st["sp_u"].transform(us[:, None])
    bg = st["sp_g"].transform(pgg[:, None])
    ao = st["aoh"].transform(np.clip(us, 16, 40).astype(int).reshape(-1, 1))
    c7 = (pgg >= 6.5).astype(float)[:, None]
    c8 = (pgg >= 7.5).astype(float)[:, None]
    n = len(rv)
    return np.hstack([
        br, bu, bg, ao, c7, c8,
        (br[:, :, None] * bu[:, None, :]).reshape(n, -1),
        (bg[:, :, None] * bu[:, None, :]).reshape(n, -1),
    ])


def _fit_gk_delta_state(
    st_out: dict[str, Any],
    gk_idx: int,
    n_pos: int,
    r_vec: np.ndarray,
    pot_vec: np.ndarray,
    usia: np.ndarray,
    y_log: np.ndarray,
    mask_gk: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    delta: float = 0.045,
    n_iter: int = 4,
) -> dict[str, Any]:
    avg_pm = np.full((int(mask_gk.sum()), n_pos), 1.0 / max(n_pos - 1, 1), dtype=float)
    avg_pm[:, gk_idx] = 0.0
    base_v = _predict_fwd_v(st_out, r_vec[mask_gk], pot_vec[mask_gk], usia[mask_gk], avg_pm)
    y_res = y_log[mask_gk] - base_v
    pg = np.where(usia[mask_gk] >= 32.0, 0.0, np.maximum(0.0, pot_vec[mask_gk] - r_vec[mask_gk]))
    uc = np.clip(usia[mask_gk], 16, 40).astype(int).reshape(-1, 1)
    st: dict[str, Any] = {
        "gk_idx": gk_idx,
        "n_pos": n_pos,
        "sp_r": SplineTransformer(n_knots=6, degree=2, extrapolation="linear", include_bias=False).fit(r_vec[mask_gk, None]),
        "sp_u": SplineTransformer(n_knots=7, degree=2, extrapolation="constant", include_bias=False).fit(usia[mask_gk, None]),
        "sp_g": SplineTransformer(n_knots=5, degree=2, extrapolation="constant", include_bias=False).fit(pg[:, None]),
        "aoh": OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(uc),
    }
    X_m = _build_gk_delta_matrix(st, r_vec[mask_gk], pot_vec[mask_gk], usia[mask_gk])
    st["sc"] = StandardScaler().fit(X_m)
    Xs = st["sc"].transform(X_m)
    base_w = sample_weight[mask_gk] if sample_weight is not None else np.ones(len(y_res), dtype=float)
    sw = base_w.copy()
    mdl = Ridge(alpha=20.0)
    for _ in range(n_iter):
        mdl = Ridge(alpha=20.0).fit(Xs, y_res, sample_weight=sw)
        sw = base_w / (1.0 + ((y_res - mdl.predict(Xs)) / delta) ** 2)
    st["mdl"] = mdl
    return st


def _predict_gk_delta(
    st_out: dict[str, Any],
    st_gk: dict[str, Any],
    rv: np.ndarray,
    pv: np.ndarray,
    us: np.ndarray,
) -> np.ndarray:
    avg_pm = np.full((len(rv), st_gk["n_pos"]), 1.0 / max(st_gk["n_pos"] - 1, 1), dtype=float)
    avg_pm[:, st_gk["gk_idx"]] = 0.0
    base_v = _predict_fwd_v(st_out, rv, pv, us, avg_pm)
    X = _build_gk_delta_matrix(st_gk, rv, pv, us)
    return base_v + st_gk["mdl"].predict(st_gk["sc"].transform(X))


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
    ekv: np.ndarray,
    st_g: dict[str, Any],
) -> np.ndarray:
    g_use = np.where(hgg, lgg, st["g_med"])
    g_pred = _predict_fwd_g(st_g, rv, us, pm, lg, rp)
    g_res = np.where(hgg, lgg - g_pred, 0.0)
    pg = np.maximum(0.0, pv - rv)
    bu = st["sp_u"].transform(us[:, None])
    bg = st["sp_g"].transform(g_use[:, None])
    bgr = st["sp_gr"].transform(g_res[:, None])
    br = st["sp_r"].transform(rv[:, None])
    bpg = st["sp_pg"].transform(pg[:, None])
    loh = st["loh"].transform(lg.astype(int)[:, None])
    roh = st["roh"].transform(rp.astype(int)[:, None])
    n = len(rv)
    return np.hstack([
        bu, bg, bgr, br, bpg, loh, roh, pm, gk[:, None].astype(float), ekv,
        (loh[:, :, None] * bg[:, None, :]).reshape(n, -1),
        (loh[:, :, None] * bgr[:, None, :]).reshape(n, -1),
        (loh[:, :, None] * bu[:, None, :]).reshape(n, -1),
        (loh[:, :, None] * br[:, None, :]).reshape(n, -1),
        (loh[:, :, None] * bpg[:, None, :]).reshape(n, -1),
        (loh[:, :, None] * pm[:, None, :]).reshape(n, -1),
        (bu[:, :, None] * bg[:, None, :]).reshape(n, -1),
        (bu[:, :, None] * bgr[:, None, :]).reshape(n, -1),
        (br[:, :, None] * bgr[:, None, :]).reshape(n, -1),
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
    extra_kv: np.ndarray,
    st_g: dict[str, Any],
    mask: np.ndarray,
    n_iter: int = 4,
) -> dict[str, Any]:
    y_kv = log_k[mask] - log_v[mask]
    g_med = float(np.median(log_g[mask & has_g])) if (mask & has_g).any() else 7.5
    g_pred = _predict_fwd_g(st_g, r_vec[mask], usia[mask], pos_mat[mask], liga[mask], rep[mask])
    g_res = np.where(has_g[mask], log_g[mask] - g_pred, 0.0)
    pg = np.maximum(0.0, pot[mask] - r_vec[mask])
    st: dict[str, Any] = {
        "g_med": g_med,
        "sp_u": SplineTransformer(n_knots=6, degree=2, extrapolation="constant", include_bias=False).fit(usia[mask, None]),
        "sp_g": SplineTransformer(n_knots=6, degree=2, extrapolation="constant", include_bias=False).fit(np.where(has_g[mask], log_g[mask], g_med)[:, None]),
        "sp_gr": SplineTransformer(n_knots=6, degree=2, extrapolation="constant", include_bias=False).fit(g_res[:, None]),
        "sp_r": SplineTransformer(n_knots=6, degree=2, extrapolation="constant", include_bias=False).fit(r_vec[mask, None]),
        "sp_pg": SplineTransformer(n_knots=5, degree=2, extrapolation="constant", include_bias=False).fit(pg[:, None]),
        "loh": OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(liga[mask].astype(int)[:, None]),
        "roh": OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(rep[mask].astype(int)[:, None]),
    }
    X_m = _build_kv_matrix(
        st, r_vec[mask], pot[mask], usia[mask], pos_mat[mask],
        liga[mask], rep[mask], log_g[mask], has_g[mask], is_gk[mask], extra_kv[mask], st_g,
    )
    st["sc"] = StandardScaler().fit(X_m)
    Xs = st["sc"].transform(X_m)
    sw = np.ones(len(y_kv), dtype=float)
    mdl = Ridge(alpha=40.0)
    for _ in range(n_iter):
        mdl = Ridge(alpha=40.0).fit(Xs, y_kv, sample_weight=sw)
        sw = 1.0 / (1.0 + ((y_kv - mdl.predict(Xs)) / 0.08) ** 2)
    st["mdl"] = mdl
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
    ekv: np.ndarray,
    st_g: dict[str, Any],
) -> np.ndarray:
    X = _build_kv_matrix(st, rv, pv, us, pm, lg, rp, lgg, hgg, gk, ekv, st_g)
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
        self.pos_imputer_poly_: PolynomialFeatures | None = None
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
        extra_kv: np.ndarray,
        state: dict[str, Any],
        *,
        do_unk: bool = True,
    ) -> dict[str, np.ndarray]:
        # Posterior Bayes diskrit gabungan (k, dp, du) dan (k, posisi) tanpa memakai target y.
        n = len(active)
        deltas = np.arange(-4, 5, dtype=float)
        K = len(deltas)
        C = len(classes)
        gk_idx = classes.index("Kiper")
        out_pos_idxs = [ci for ci in range(C) if ci != gk_idx]
        gk_bool = is_gk == 1.0
        gk_int = gk_bool.astype(int)
        dp_vals = (-1, 0, 1)
        du_vals = (-1, 0, 1)
        dp_lp = np.log(np.array([0.31, 0.38, 0.31], dtype=float))
        df_t = 3.8

        k_grid = np.clip(np.round(active)[:, None] + deltas[None, :], 47.0, 92.0)

        sv = np.full(n, 0.06, dtype=float)
        for (gkf, lo, hi), sval in state["sig_v_bins"].items():
            sv[(gk_int == gkf) & (usia >= lo) & (usia < hi)] = sval
        sig_kv_map = state["sig_kv_liga"]
        skv = np.array([sig_kv_map.get(int(lg), sig_kv_map[1]) for lg in liga], dtype=float)
        sk_tot = np.sqrt(sv**2 + skv**2)

        sig_j_arr = np.array([FIFA_SIG_JIT[c] for c in classes], dtype=float)
        sig_j_row = (probs * sig_j_arr[None, :]).sum(axis=1)[:, None]
        ll_sk = _boxcar_gauss_ll(active[:, None], k_grid, sig_j_row, rep, na_gk_skill)

        ll_g = np.zeros((n, K), dtype=float)
        if has_g.any():
            mg_idx = np.where(has_g)[0]
            gp = _predict_fwd_g(
                state["g_all"],
                k_grid[mg_idx].ravel(),
                np.repeat(usia[mg_idx], K),
                np.repeat(probs[mg_idx], K, axis=0),
                np.repeat(liga[mg_idx], K),
                np.repeat(rep[mg_idx], K),
            ).reshape(len(mg_idx), K)
            ll_g[mg_idx] = _student_t_ll(log_g[mg_idx, None] - gp, state["sig_g"], df_t=5.0)

        use_v = has_v
        use_k = (~has_v) & has_k
        out_v_idx = np.where(use_v & (~gk_bool))[0]
        gk_v_idx = np.where(use_v & gk_bool)[0]
        out_k_idx = np.where(use_k & (~gk_bool))[0]
        gk_k_idx = np.where(use_k & gk_bool)[0]

        p_m1 = np.where(usia == 25.0, 0.28, np.where(usia >= 28.0, 0.12, 0.04))
        p_p1 = np.where(usia >= 28.0, 0.12, 0.04)
        p_0 = np.maximum(1.0 - p_m1 - p_p1, 0.30)

        gap_tab = state["gap_tab"]
        st_v_out = state["v_out"]
        st_v_gk = state["v_gk"]
        st_kv = state["kv"]
        st_g = state["g_all"]

        ll_joint = np.full((n, K, 3, 3), -1e9, dtype=float)
        ll_sk_gap_j = np.full((n, K, 3, 3), -1e9, dtype=float)
        ll_v_only_j = np.full((n, K, 3, 3), -1e9, dtype=float)

        for idu, du in enumerate(du_vals):
            lp_du = np.log(p_m1 if du == -1 else (p_p1 if du == 1 else p_0))
            u_cand = np.clip(usia + du, 16.0, 40.0)
            u_idx = np.clip(np.round(u_cand).astype(int) - 16, 0, 24)
            for idp, dp in enumerate(dp_vals):
                p_cand = pot + dp
                g_grid = np.round(p_cand[:, None] - k_grid).astype(int)
                g_clip = np.clip(g_grid, 0, 27)
                ll_gap = np.where(g_grid >= 0, gap_tab[gk_int[:, None], u_idx[:, None], g_clip], -25.0)
                ll_mon = np.zeros((n, K), dtype=float)
                ll_v_only = np.zeros((n, K), dtype=float)

                if len(out_v_idx) > 0:
                    vp = _predict_fwd_v(
                        st_v_out,
                        k_grid[out_v_idx].ravel(),
                        np.repeat(p_cand[out_v_idx], K),
                        np.repeat(u_cand[out_v_idx], K),
                        np.repeat(probs[out_v_idx], K, axis=0),
                    ).reshape(len(out_v_idx), K)
                    lv_now = _student_t_ll(log_v[out_v_idx, None] - vp, sv[out_v_idx, None], df_t=df_t)
                    ll_mon[out_v_idx] = lv_now
                    ll_v_only[out_v_idx] = lv_now
                if len(gk_v_idx) > 0:
                    vp = _predict_gk_delta(
                        st_v_out,
                        st_v_gk,
                        k_grid[gk_v_idx].ravel(),
                        np.repeat(p_cand[gk_v_idx], K),
                        np.repeat(u_cand[gk_v_idx], K),
                    ).reshape(len(gk_v_idx), K)
                    lv_now = _student_t_ll(log_v[gk_v_idx, None] - vp, sv[gk_v_idx, None], df_t=df_t)
                    ll_mon[gk_v_idx] = lv_now
                    ll_v_only[gk_v_idx] = lv_now
                if len(out_k_idx) > 0:
                    kf = k_grid[out_k_idx].ravel()
                    pf = np.repeat(p_cand[out_k_idx], K)
                    uf = np.repeat(u_cand[out_k_idx], K)
                    pmf = np.repeat(probs[out_k_idx], K, axis=0)
                    vp = _predict_fwd_v(st_v_out, kf, pf, uf, pmf)
                    kvp = _predict_kv(
                        st_kv, kf, pf, uf, pmf,
                        np.repeat(liga[out_k_idx], K),
                        np.repeat(rep[out_k_idx], K),
                        np.repeat(log_g[out_k_idx], K),
                        np.repeat(has_g[out_k_idx], K),
                        np.zeros(len(kf), dtype=bool),
                        np.repeat(extra_kv[out_k_idx], K, axis=0),
                        st_g,
                    )
                    ll_mon[out_k_idx] = _student_t_ll(
                        log_k[out_k_idx, None] - (vp + kvp).reshape(len(out_k_idx), K),
                        sk_tot[out_k_idx, None],
                        df_t=df_t,
                    )
                if len(gk_k_idx) > 0:
                    kf = k_grid[gk_k_idx].ravel()
                    pf = np.repeat(p_cand[gk_k_idx], K)
                    uf = np.repeat(u_cand[gk_k_idx], K)
                    pmf = np.repeat(probs[gk_k_idx], K, axis=0)
                    vp = _predict_gk_delta(st_v_out, st_v_gk, kf, pf, uf)
                    kvp = _predict_kv(
                        st_kv, kf, pf, uf, pmf,
                        np.repeat(liga[gk_k_idx], K),
                        np.repeat(rep[gk_k_idx], K),
                        np.repeat(log_g[gk_k_idx], K),
                        np.repeat(has_g[gk_k_idx], K),
                        np.ones(len(kf), dtype=bool),
                        np.repeat(extra_kv[gk_k_idx], K, axis=0),
                        st_g,
                    )
                    ll_mon[gk_k_idx] = _student_t_ll(
                        log_k[gk_k_idx, None] - (vp + kvp).reshape(len(gk_k_idx), K),
                        sk_tot[gk_k_idx, None],
                        df_t=df_t,
                    )

                prior_d = dp_lp[idp] + lp_du[:, None]
                ll_joint[:, :, idp, idu] = ll_sk + ll_g + ll_gap + ll_mon + prior_d
                ll_sk_gap_j[:, :, idp, idu] = ll_sk + ll_gap + prior_d
                ll_v_only_j[:, :, idp, idu] = 0.25 * ll_sk + ll_gap + ll_v_only + prior_d

        z_all = logsumexp(ll_joint.reshape(n, -1), axis=1, keepdims=True)
        post_all = np.exp(ll_joint.reshape(n, K, 3, 3) - z_all[:, None, None])
        post_k = post_all.sum(axis=(2, 3))
        post_dp = post_all.sum(axis=(1, 3))
        post_du = post_all.sum(axis=(1, 2))

        mu = (post_k * k_grid).sum(axis=1)
        sd = np.sqrt(np.maximum(0.0, (post_k * (k_grid - mu[:, None]) ** 2).sum(axis=1)))
        p_max = post_k.max(axis=1)
        dp_mu = (post_dp * np.array(dp_vals, dtype=float)[None, :]).sum(axis=1)
        du_mu = (post_du * np.array(du_vals, dtype=float)[None, :]).sum(axis=1)
        dp_pmax = post_dp.max(axis=1)
        du_pmax = post_du.max(axis=1)

        ll_k = logsumexp(ll_joint.reshape(n, K, -1), axis=2)
        ll_sk_gap = logsumexp(ll_sk_gap_j.reshape(n, K, -1), axis=2)
        ll_v_only_m = logsumexp(ll_v_only_j.reshape(n, K, -1), axis=2)
        p_sk_pot = np.exp(ll_sk_gap - logsumexp(ll_sk_gap, axis=1, keepdims=True))
        p_v_only = np.exp(ll_v_only_m - logsumexp(ll_v_only_m, axis=1, keepdims=True))
        p_soft = np.exp(0.5 * ll_k - logsumexp(0.5 * ll_k, axis=1, keepdims=True))
        mu_sk_pot = (p_sk_pot * k_grid).sum(axis=1)
        mu_v_only = (p_v_only * k_grid).sum(axis=1)
        mu_no_snap = (p_soft * k_grid).sum(axis=1)
        mu_k_only = np.where(use_k, mu, mu_sk_pot)

        fb = np.argmax(ll_joint.reshape(n, -1), axis=1)
        k_idx_best = fb // 9
        k_map = k_grid[np.arange(n), k_idx_best]
        rem = fb % 9
        p_map = pot + np.array(dp_vals, dtype=float)[rem // 3]
        u_map = np.clip(usia + np.array(du_vals, dtype=float)[rem % 3], 16.0, 40.0)
        row_ar = np.arange(n)
        p_up = np.where(k_idx_best + 1 < K, post_k[row_ar, np.minimum(k_idx_best + 1, K - 1)], 0.0)
        p_dn = np.where(k_idx_best - 1 >= 0, post_k[row_ar, np.maximum(k_idx_best - 1, 0)], 0.0)
        skew = p_up - p_dn

        pos_post = pos_mat.copy()
        if do_unk:
            unk_idx = np.where(~known)[0]
            if len(unk_idx) > 0:
                n_u = len(unk_idx)
                P_out = len(out_pos_idxs)
                ll_kp = np.full((n_u, P_out, K), -1e9, dtype=float)
                ll_kp_sk = np.full((n_u, P_out, K), -1e9, dtype=float)
                ll_kp_v = np.full((n_u, P_out, K), -1e9, dtype=float)
                gk_zero_u = np.zeros(n_u, dtype=int)
                for ii, ci in enumerate(out_pos_idxs):
                    prior_c = np.log(np.maximum(probs[unk_idx, ci], 1e-9))[:, None]
                    ll_sc = _boxcar_gauss_ll(
                        smat[unk_idx, ci][:, None],
                        k_grid[unk_idx],
                        np.full((n_u, 1), FIFA_SIG_JIT[classes[ci]], dtype=float),
                        rep[unk_idx],
                        na_gk_skill[unk_idx],
                    )
                    pm_c = np.zeros((n_u, C), dtype=float)
                    pm_c[:, ci] = 1.0
                    ll_c_j = np.full((n_u, K, 3, 3), -1e9, dtype=float)
                    ll_c_sk = np.full((n_u, K, 3, 3), -1e9, dtype=float)
                    ll_c_v = np.full((n_u, K, 3, 3), -1e9, dtype=float)
                    uv = has_v[unk_idx]
                    uk = (~uv) & has_k[unk_idx]
                    sub_v = np.where(uv)[0]
                    sub_k = np.where(uk)[0]
                    for idu, du in enumerate(du_vals):
                        lp_du_u = np.log(p_m1[unk_idx] if du == -1 else (p_p1[unk_idx] if du == 1 else p_0[unk_idx]))
                        uc = np.clip(usia[unk_idx] + du, 16.0, 40.0)
                        ui = np.clip(np.round(uc).astype(int) - 16, 0, 24)
                        for idp, dp in enumerate(dp_vals):
                            pc = pot[unk_idx] + dp
                            gg = np.round(pc[:, None] - k_grid[unk_idx]).astype(int)
                            llg_u = np.where(gg >= 0, gap_tab[gk_zero_u[:, None], ui[:, None], np.clip(gg, 0, 27)], -25.0)
                            llm_u = np.zeros((n_u, K), dtype=float)
                            llv_u = np.zeros((n_u, K), dtype=float)
                            if len(sub_v) > 0:
                                vp = _predict_fwd_v(
                                    st_v_out,
                                    k_grid[unk_idx[sub_v]].ravel(),
                                    np.repeat(pc[sub_v], K),
                                    np.repeat(uc[sub_v], K),
                                    np.repeat(pm_c[sub_v], K, axis=0),
                                ).reshape(len(sub_v), K)
                                lv_now = _student_t_ll(log_v[unk_idx[sub_v], None] - vp, sv[unk_idx[sub_v], None], df_t=df_t)
                                llm_u[sub_v] = lv_now
                                llv_u[sub_v] = lv_now
                            if len(sub_k) > 0:
                                kf = k_grid[unk_idx[sub_k]].ravel()
                                pf = np.repeat(pc[sub_k], K)
                                uf = np.repeat(uc[sub_k], K)
                                pmf = np.repeat(pm_c[sub_k], K, axis=0)
                                vp = _predict_fwd_v(st_v_out, kf, pf, uf, pmf)
                                kvp = _predict_kv(
                                    st_kv, kf, pf, uf, pmf,
                                    np.repeat(liga[unk_idx[sub_k]], K),
                                    np.repeat(rep[unk_idx[sub_k]], K),
                                    np.repeat(log_g[unk_idx[sub_k]], K),
                                    np.repeat(has_g[unk_idx[sub_k]], K),
                                    np.zeros(len(kf), dtype=bool),
                                    np.repeat(extra_kv[unk_idx[sub_k]], K, axis=0),
                                    st_g,
                                )
                                llm_u[sub_k] = _student_t_ll(
                                    log_k[unk_idx[sub_k], None] - (vp + kvp).reshape(len(sub_k), K),
                                    sk_tot[unk_idx[sub_k], None],
                                    df_t=df_t,
                                )
                            pd_u = prior_c + dp_lp[idp] + lp_du_u[:, None]
                            ll_c_j[:, :, idp, idu] = ll_sc + ll_g[unk_idx] + llg_u + llm_u + pd_u
                            ll_c_sk[:, :, idp, idu] = ll_sc + llg_u + pd_u
                            ll_c_v[:, :, idp, idu] = 0.25 * ll_sc + llg_u + llv_u + pd_u
                    ll_kp[:, ii, :] = logsumexp(ll_c_j.reshape(n_u, K, -1), axis=2)
                    ll_kp_sk[:, ii, :] = logsumexp(ll_c_sk.reshape(n_u, K, -1), axis=2)
                    ll_kp_v[:, ii, :] = logsumexp(ll_c_v.reshape(n_u, K, -1), axis=2)

                ll_k_unk = logsumexp(ll_kp, axis=1)
                post_u = np.exp(ll_k_unk - logsumexp(ll_k_unk, axis=1, keepdims=True))
                mu[unk_idx] = (post_u * k_grid[unk_idx]).sum(axis=1)
                sd[unk_idx] = np.sqrt(np.maximum(0.0, (post_u * (k_grid[unk_idx] - mu[unk_idx, None]) ** 2).sum(axis=1)))
                p_max[unk_idx] = post_u.max(axis=1)
                kb_u = np.argmax(post_u, axis=1)
                k_map[unk_idx] = k_grid[unk_idx, kb_u]
                u_ar = np.arange(n_u)
                skew[unk_idx] = (
                    np.where(kb_u + 1 < K, post_u[u_ar, np.minimum(kb_u + 1, K - 1)], 0.0)
                    - np.where(kb_u - 1 >= 0, post_u[u_ar, np.maximum(kb_u - 1, 0)], 0.0)
                )
                ll_sk_u = logsumexp(ll_kp_sk, axis=1)
                ll_v_u = logsumexp(ll_kp_v, axis=1)
                mu_sk_pot[unk_idx] = (np.exp(ll_sk_u - logsumexp(ll_sk_u, axis=1, keepdims=True)) * k_grid[unk_idx]).sum(axis=1)
                mu_v_only[unk_idx] = (np.exp(ll_v_u - logsumexp(ll_v_u, axis=1, keepdims=True)) * k_grid[unk_idx]).sum(axis=1)
                mu_no_snap[unk_idx] = (np.exp(0.5 * ll_k_unk - logsumexp(0.5 * ll_k_unk, axis=1, keepdims=True)) * k_grid[unk_idx]).sum(axis=1)
                mu_k_only[unk_idx] = np.where(use_k[unk_idx], mu[unk_idx], mu_sk_pot[unk_idx])

                ll_p_unk = logsumexp(ll_kp, axis=2)
                post_p = np.exp(ll_p_unk - logsumexp(ll_p_unk, axis=1, keepdims=True))
                pos_post[unk_idx] = 0.0
                for ii, ci in enumerate(out_pos_idxs):
                    pos_post[unk_idx, ci] = post_p[:, ii]

        return {
            "mu": mu,
            "sd": sd,
            "k_map": k_map,
            "p_max": p_max,
            "p_map": p_map,
            "u_map": u_map,
            "dp_mu": dp_mu,
            "du_mu": du_mu,
            "dp_pmax": dp_pmax,
            "du_pmax": du_pmax,
            "skew": skew,
            "mu_sk_pot": mu_sk_pot,
            "mu_v_only": mu_v_only,
            "mu_k_only": mu_k_only,
            "mu_no_snap": mu_no_snap,
            "pos_post": pos_post,
        }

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
                    s += 0.025 * d["kiper_menendang"].to_numpy(dtype=float) + (0.025 / 0.75) * d["kekuatan_tembakan"].to_numpy(dtype=float)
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

        sm_rel = score_mat - fifa_max[:, None]
        all_sk = d[list(ALL_SKILL_COLS)].to_numpy(dtype=float)
        sk_rel = all_sk - all_sk.mean(axis=1, keepdims=True)
        body_pos = np.column_stack([
            d["tinggi_cm"].to_numpy(dtype=float),
            d["berat_kg"].to_numpy(dtype=float),
            d["kaki_lemah"].to_numpy(dtype=float),
            d["gerakan_skill"].to_numpy(dtype=float),
            (d["kaki_dominan"] == "Kiri").to_numpy(dtype=float),
        ])
        if fitting:
            self.pos_imputer_poly_ = PolynomialFeatures(degree=2, include_bias=False).fit(sm_rel[known_pos])
        pos_clf_X = np.hstack([self.pos_imputer_poly_.transform(sm_rel), all_sk, sk_rel, body_pos])
        if fitting:
            self.pos_imputer_scaler_ = StandardScaler().fit(pos_clf_X[known_pos])
            self.pos_imputer_clf_ = LogisticRegression(
                C=0.15, max_iter=600, random_state=self.random_state
            ).fit(
                self.pos_imputer_scaler_.transform(pos_clf_X[known_pos]),
                pos_sym.loc[known_pos].astype(str),
            )
        classes = list(self.pos_imputer_clf_.classes_)
        probs_raw = self.pos_imputer_clf_.predict_proba(self.pos_imputer_scaler_.transform(pos_clf_X))
        smat_c = np.column_stack([pos_scores[c] for c in classes])
        pos_mat = np.zeros((len(d), len(classes)), dtype=float)
        active = np.zeros(len(d), dtype=float)
        for row_i, p_val in enumerate(pos_sym.to_numpy()):
            if pd.notna(p_val) and str(p_val) in classes:
                ci = classes.index(str(p_val))
                pos_mat[row_i, ci] = 1.0
                active[row_i] = smat_c[row_i, ci]
            else:
                pos_mat[row_i] = probs_raw[row_i]
                active[row_i] = float(np.dot(probs_raw[row_i], smat_c[row_i]))
        probs_eff = np.where(known_pos[:, None], pos_mat, probs_raw)

        usia = d["usia"].to_numpy(dtype=float)
        pot = d["potensi"].to_numpy(dtype=float)
        rep = d["reputasi_internasional"].to_numpy(dtype=float)
        liga_round = d["level_liga"].to_numpy(dtype=float)
        u_clip = np.clip(usia, 17, 38).astype(int).reshape(-1, 1)
        extra_kv = np.column_stack([
            d["kaki_lemah"].to_numpy(dtype=float),
            d["gerakan_skill"].to_numpy(dtype=float),
            d["stamina"].to_numpy(dtype=float),
            d["kekuatan"].to_numpy(dtype=float),
        ])

        val_raw = d["nilai_pasar"].to_numpy(dtype=float)
        kl_raw = d["klausul_pelepasan"].to_numpy(dtype=float)
        gaji_raw = d["gaji"].to_numpy(dtype=float)
        has_v = (~np.isnan(val_raw)) & (val_raw > 0.0)
        has_k = (~np.isnan(kl_raw)) & (kl_raw > 0.0)
        has_g = (~np.isnan(gaji_raw)) & (gaji_raw > 0.0)
        log_v = np.where(has_v, np.log(np.clip(val_raw, 1.0, None)), 0.0)
        log_k = np.where(has_k, np.log(np.clip(kl_raw, 1.0, None)), 0.0)
        log_g = np.where(has_g, np.log(np.clip(gaji_raw, 1.0, None)), 0.0)

        # EM 5-pass unsupervised dengan dekonvolusi confidence-gated (pot, usia) dan IRLS tanpa target y.
        if fitting:
            r_est = active.copy()
            p_est = pot.copy()
            u_est = usia.copy()
            sw_curr = np.ones(len(d), dtype=float)
            m_out_v = known_pos & has_v & (~gk_mask)
            m_gk_v = known_pos & has_v & gk_mask
            m_kv = known_pos & has_v & has_k
            m_g = known_pos & has_g
            gk_ci = classes.index("Kiper")
            n_passes = 5
            conf_gate = 0.68
            state_it: dict[str, Any] = {}

            for it in range(n_passes):
                st_v_out = _fit_fwd_v_state(
                    r_est, p_est, u_est, pos_mat, log_v, m_out_v,
                    sample_weight=sw_curr,
                    use_roh=(it >= 1),
                    delta=0.030 if it >= 2 else (0.040 if it == 1 else 0.080),
                    n_iter=4,
                    alpha=15.0,
                )
                st_v_gk = _fit_gk_delta_state(
                    st_v_out, gk_ci, len(classes), r_est, p_est, u_est, log_v, m_gk_v,
                    sample_weight=sw_curr,
                    delta=0.045 if it >= 1 else 0.090,
                    n_iter=4,
                )
                st_g = _fit_fwd_g_state(r_est, u_est, pos_mat, liga_round, rep, log_g, m_g)
                st_kv = _fit_kv_state(
                    r_est, p_est, u_est, pos_mat, liga_round, rep, log_g, has_g, gk_mask,
                    log_v, log_k, extra_kv, st_g, m_kv, n_iter=4,
                )
                gap_tab = _fit_gap_prior_table(usia, pot, gk_mask, r_est)

                vp_tr = np.zeros(len(d), dtype=float)
                vp_tr[m_out_v] = _predict_fwd_v(st_v_out, r_est[m_out_v], p_est[m_out_v], u_est[m_out_v], pos_mat[m_out_v])
                vp_tr[m_gk_v] = _predict_gk_delta(st_v_out, st_v_gk, r_est[m_gk_v], p_est[m_gk_v], u_est[m_gk_v])
                res_v = log_v - vp_tr
                sig_v_bins: dict[tuple[int, int, int], float] = {}
                for lo, hi in _V11_AGE_BINS:
                    fl = 0.026 if hi <= 26 else (0.024 if hi <= 29 else 0.020)
                    sig_v_bins[(0, lo, hi)] = _robust_mad_sigma(res_v[m_out_v & (u_est >= lo) & (u_est < hi)], lo=fl)
                    mg_b = m_gk_v & (u_est >= lo) & (u_est < hi)
                    sig_v_bins[(1, lo, hi)] = (
                        _robust_mad_sigma(res_v[mg_b], lo=max(fl, 0.030))
                        if mg_b.sum() >= 15
                        else _robust_mad_sigma(res_v[m_gk_v], lo=0.034)
                    )

                kv_pred_tr = _predict_kv(
                    st_kv, r_est[m_kv], p_est[m_kv], u_est[m_kv], pos_mat[m_kv],
                    liga_round[m_kv], rep[m_kv], log_g[m_kv], has_g[m_kv], gk_mask[m_kv],
                    extra_kv[m_kv], st_g,
                )
                res_kv = (log_k[m_kv] - log_v[m_kv]) - kv_pred_tr
                sig_kv_liga = {
                    lg_v: (
                        _robust_mad_sigma(res_kv[liga_round[m_kv] == lg_v], lo=0.04, hi=0.25)
                        if (liga_round[m_kv] == lg_v).sum() >= 20
                        else _robust_mad_sigma(res_kv, lo=0.04, hi=0.25)
                    )
                    for lg_v in (1, 2, 3, 4)
                }
                sig_g = float(
                    np.clip(
                        np.std(log_g[m_g] - _predict_fwd_g(st_g, r_est[m_g], u_est[m_g], pos_mat[m_g], liga_round[m_g], rep[m_g])),
                        0.35,
                        0.90,
                    )
                )
                state_it = {
                    "v_out": st_v_out,
                    "v_gk": st_v_gk,
                    "kv": st_kv,
                    "g_all": st_g,
                    "gap_tab": gap_tab,
                    "sig_v_bins": sig_v_bins,
                    "sig_kv_liga": sig_kv_liga,
                    "sig_g": sig_g,
                }
                b_out = self._compute_joint_discrete_bayes(
                    active, smat_c, pos_mat, probs_eff, classes, known_pos, is_gk, na_gk_skill,
                    usia, pot, rep, liga_round, log_v, has_v, log_k, has_k, log_g, has_g,
                    extra_kv, state_it, do_unk=(it == n_passes - 1),
                )
                if it < n_passes - 1:
                    r_est = b_out["k_map"]
                    p_est = np.where(b_out["dp_pmax"] >= conf_gate, b_out["p_map"], pot)
                    u_est = np.where(b_out["du_pmax"] >= conf_gate, b_out["u_map"], usia)
                    sw_curr = np.clip(b_out["p_max"] ** 2, 0.15, 1.0)
                else:
                    self.bayes_state_ = state_it
        else:
            b_out = self._compute_joint_discrete_bayes(
                active, smat_c, pos_mat, probs_eff, classes, known_pos, is_gk, na_gk_skill,
                usia, pot, rep, liga_round, log_v, has_v, log_k, has_k, log_g, has_g,
                extra_kv, self.bayes_state_, do_unk=True,
            )

        pos_post = b_out["pos_post"]
        act_post = np.sum(pos_post * smat_c, axis=1)
        b_mu = b_out["mu"]
        b_sd = b_out["sd"]
        b_kmap = b_out["k_map"]
        b_pmax = b_out["p_max"]
        b_skew = b_out["skew"]
        b_dp_mu = b_out["dp_mu"]
        b_du_mu = b_out["du_mu"]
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
            "no_v_has_k": ((~has_v) & has_k).astype(float),
            "no_v_no_k": ((~has_v) & (~has_k)).astype(float),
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
            "bayes_sd2": b_sd ** 2,
            "bayes_pmax": b_pmax,
            "bayes_skew": b_skew,
            "bayes_dp_mu": b_dp_mu,
            "bayes_du_mu": b_du_mu,
            "bayes_pot_diff": b_mu - pot,
            "bayes_over_pot": np.maximum(0.0, b_mu - (pot + 1.0)),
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
