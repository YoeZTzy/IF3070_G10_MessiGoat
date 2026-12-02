from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import (
    CLASSIFICATION_SENTINEL_COLS,
    ClassificationPreprocessor,
    load_csv_with_str_id,
    prepare_classification,
)

SEED = 42
DATA_DIR = ROOT / "data" / "klasifikasi"
OUT_DIR = ROOT / "output" / "klasifikasi" / "dtl"


def univariate_auc_table(df, y, sentinel_cols=()):
    rows = []
    for col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce")
        mask = s.notna().to_numpy(copy=True)
        if col in sentinel_cols:
            mask = mask & (s.to_numpy() >= 0)
        if mask.sum() < 2 or len(np.unique(y[mask])) < 2:
            continue
        vals = s.to_numpy()[mask]
        if np.nanstd(vals) == 0:
            continue
        raw_auc = roc_auc_score(y[mask], vals)
        rows.append({
            "fitur": col,
            "auc": max(raw_auc, 1.0 - raw_auc),
            "raw_auc": raw_auc,
            "n_valid": int(mask.sum()),
        })
    return pd.DataFrame(rows).sort_values("auc", ascending=False).reset_index(drop=True)


def to_sklearn_matrix(df, cat_maps=None):
    # Konversi kolom non-numerik jika ada agar kompatibel dengan DecisionTreeClassifier
    fit_mode = cat_maps is None
    if fit_mode:
        cat_maps = {}
    out = pd.DataFrame(index=df.index)
    non_numeric_cols = []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            out[col] = df[col].astype(float)
        else:
            non_numeric_cols.append(col)
            if fit_mode:
                cats = pd.Series(df[col].dropna().unique()).astype(str).tolist()
                cat_maps[col] = {v: float(i) for i, v in enumerate(cats)}
            out[col] = df[col].map(lambda v: cat_maps[col].get(str(v), np.nan) if pd.notna(v) else np.nan)
    return out.to_numpy(dtype=float), cat_maps, non_numeric_cols


def fit_eval_tree(X_tr_df, y_tr, eval_dfs, ccp_alpha, min_samples_leaf):
    X_tr, cat_maps, non_num = to_sklearn_matrix(X_tr_df)
    X_evals = [to_sklearn_matrix(df, cat_maps)[0] for df in eval_dfs]
    note = None
    if non_num:
        note = f"non-numeric cols encoded: {non_num}"

    clf = DecisionTreeClassifier(
        criterion="entropy",
        ccp_alpha=ccp_alpha,
        min_samples_leaf=min_samples_leaf,
        random_state=SEED,
    )
    try:
        clf.fit(X_tr, y_tr)
        probs_list = [clf.predict_proba(X_ev)[:, 1] for X_ev in X_evals]
    except ValueError as exc:
        # Fallback imputasi median khusus jika versi sklearn menolak NaN
        med = np.nanmedian(X_tr, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        X_tr_imp = np.where(np.isnan(X_tr), med, X_tr)
        clf.fit(X_tr_imp, y_tr)
        probs_list = [
            clf.predict_proba(np.where(np.isnan(X_ev), med, X_ev))[:, 1]
            for X_ev in X_evals
        ]
        note = f"fallback median impute ({exc})"

    return clf, probs_list, note


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df = load_csv_with_str_id(DATA_DIR / "train.csv")
    test_df = load_csv_with_str_id(DATA_DIR / "test.csv")

    feature_cols = [c for c in train_df.columns if c not in ("id", "target")]
    X_train_raw = train_df[feature_cols]
    X_test_raw = test_df[feature_cols]
    y_all = train_df["target"].to_numpy(dtype=int)

    print("[1] DIAGNOSTIK DATASET MENTAH")
    print(f"Dimensi train: {train_df.shape} ({len(feature_cols)} fitur)")
    print(f"Dimensi test : {test_df.shape}")
    print(f"Dtypes fitur train: {X_train_raw.dtypes.value_counts().to_dict()}")

    counts = pd.Series(y_all).value_counts().sort_index()
    props = counts / len(y_all)
    print(
        f"Proporsi target: 0={counts[0]} ({props[0]:.4%}), "
        f"1={counts[1]} ({props[1]:.4%})"
    )

    dup_mask = X_train_raw.duplicated(keep=False)
    n_dup_extra = int(X_train_raw.duplicated().sum())
    n_dup_rows = int(dup_mask.sum())
    conflict_groups = 0
    if n_dup_extra > 0:
        grp = train_df.loc[dup_mask].groupby(feature_cols, dropna=False)["target"].nunique()
        conflict_groups = int((grp > 1).sum())
    print(
        f"Duplikat fitur train: {n_dup_extra} baris ekstra "
        f"({n_dup_rows} total baris terlibat, {conflict_groups} grup konflik label)"
    )

    zero_var = [c for c in feature_cols if X_train_raw[c].nunique(dropna=True) <= 1]
    print(f"Fitur zero-variance ({len(zero_var)}): {zero_var}")

    print("\nFitur dengan NaN asli (train vs test):")
    nan_rows = []
    for c in feature_cols:
        nt = int(X_train_raw[c].isna().sum())
        ne = int(X_test_raw[c].isna().sum())
        if nt > 0 or ne > 0:
            nan_rows.append((c, nt, nt / len(X_train_raw), ne, ne / len(X_test_raw)))
    if nan_rows:
        for c, nt, pt, ne, pe in sorted(nan_rows, key=lambda r: r[1], reverse=True):
            print(f"  {c:32s} train={nt:4d} ({pt:6.2%}) | test={ne:4d} ({pe:6.2%})")
    else:
        print("  Tidak ada NaN asli.")

    print("\nFitur dengan nilai negatif (train vs test):")
    neg_rows = []
    for c in feature_cols:
        if not pd.api.types.is_numeric_dtype(X_train_raw[c]):
            continue
        tr_neg = int((X_train_raw[c] < 0).sum())
        te_neg = int((X_test_raw[c] < 0).sum())
        if tr_neg > 0 or te_neg > 0:
            tr_m1 = int((X_train_raw[c] == -1).sum())
            te_m1 = int((X_test_raw[c] == -1).sum())
            tr_min = float(X_train_raw[c].min())
            te_min = float(X_test_raw[c].min())
            neg_rows.append((c, tr_neg, tr_m1, tr_min, te_neg, te_m1, te_min))
    if neg_rows:
        for c, tr_neg, tr_m1, tr_min, te_neg, te_m1, te_min in sorted(neg_rows, key=lambda r: r[1], reverse=True):
            print(
                f"  {c:32s} train<0={tr_neg:4d} (eq -1: {tr_m1:4d}, min={tr_min:g}) | "
                f"test<0={te_neg:4d} (eq -1: {te_m1:4d}, min={te_min:g})"
            )
    else:
        print("  Tidak ada fitur bernilai negatif.")

    binary_cols, low_disc_cols, cont_cols = [], [], []
    for c in feature_cols:
        nu = int(X_train_raw[c].nunique(dropna=True))
        if nu <= 2:
            binary_cols.append((c, nu))
        elif nu <= 15:
            low_disc_cols.append((c, nu))
        else:
            cont_cols.append((c, nu))

    print("\nPengelompokan fitur berdasarkan jumlah nilai unik di train:")
    print(f"  Biner (<=2)        [{len(binary_cols)}]: {[c for c, _ in binary_cols]}")
    print(f"  Diskrit (3..15)    [{len(low_disc_cols)}]: {[(c, nu) for c, nu in low_disc_cols]}")
    print(f"  Kontinu (>15)      [{len(cont_cols)}]: {[(c, nu) for c, nu in cont_cols]}")

    print("\n[2] KEKUATAN FITUR UNIVARIATE (TRAIN ONLY)")
    raw_auc_df = univariate_auc_table(X_train_raw, y_all, sentinel_cols=CLASSIFICATION_SENTINEL_COLS)
    print("Top 25 fitur mentah (NaN & sentinel negatif WHOIS diabaikan per fitur):")
    for idx, row in raw_auc_df.head(25).iterrows():
        print(
            f"  {idx + 1:2d}. {row['fitur']:32s} auc={row['auc']:.5f} "
            f"(raw={row['raw_auc']:.5f}, n={int(row['n_valid'])})"
        )

    dtl_prep_full = ClassificationPreprocessor(mode="dtl", random_state=SEED)
    X_train_dtl = dtl_prep_full.fit_transform(X_train_raw)
    dtl_auc_df = univariate_auc_table(X_train_dtl, y_all)
    print(
        f"\nTop 15 fitur hasil ClassificationPreprocessor(mode='dtl') "
        f"(total fitur={X_train_dtl.shape[1]}, cat={len(dtl_prep_full.categorical_features_)}, "
        f"num={len(dtl_prep_full.numeric_features_)}):"
    )
    for idx, row in dtl_auc_df.head(15).iterrows():
        print(
            f"  {idx + 1:2d}. {row['fitur']:32s} auc={row['auc']:.5f} "
            f"(raw={row['raw_auc']:.5f}, n={int(row['n_valid'])})"
        )

    print("\n[3] 5-FOLD STRATIFIED CV FOLDS")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = np.full(len(train_df), -1, dtype=np.int64)
    for fold_id, (_, val_idx) in enumerate(skf.split(X_train_raw, y_all)):
        folds[val_idx] = fold_id
    fold_path = OUT_DIR / "cv_folds.npy"
    np.save(fold_path, folds)
    print(f"Disimpan ke: {fold_path.relative_to(ROOT)} | shape={folds.shape} | dtype={folds.dtype}")
    for fold_id in range(5):
        m = folds == fold_id
        print(f"  Fold {fold_id}: n={int(m.sum())}, pos_rate={y_all[m].mean():.4%}")

    print("\n[4] BASELINE SKLEARN - SKEMA 1 (SPLIT RESMI TIM 60/20/20, mode='dtl')")
    team_data = prepare_classification(DATA_DIR, mode="dtl", seed=SEED)
    X_tr, X_tu, X_va = team_data["X_train"], team_data["X_tune"], team_data["X_val"]
    y_tr, y_tu, y_va = team_data["y_train"], team_data["y_tune"], team_data["y_val"]
    print(
        f"Split shape: train={X_tr.shape}, tune={X_tu.shape}, val={X_va.shape} | "
        f"type={type(X_tr).__name__} | NaN train={int(X_tr.isna().sum().sum())}"
    )

    grid_results = []
    notes_seen = set()
    for ccp_alpha in [0.0, 1e-4, 5e-4, 1e-3, 3e-3, 5e-3]:
        for min_leaf in [1, 5, 10, 20, 40]:
            clf, [p_tu, p_va], note = fit_eval_tree(X_tr, y_tr, [X_tu, X_va], ccp_alpha, min_leaf)
            if note:
                notes_seen.add(note)
            grid_results.append({
                "ccp_alpha": ccp_alpha,
                "min_samples_leaf": min_leaf,
                "tune_auc": roc_auc_score(y_tu, p_tu),
                "val_auc": roc_auc_score(y_va, p_va),
                "nodes": int(clf.tree_.node_count),
                "depth": int(clf.get_depth()),
            })

    if notes_seen:
        print(f"Catatan kompatibilitas sklearn: {sorted(notes_seen)}")

    grid_df = (
        pd.DataFrame(grid_results)
        .sort_values(["tune_auc", "val_auc"], ascending=False)
        .reset_index(drop=True)
    )
    print("Top 10 konfigurasi berdasarkan ROC AUC di tune:")
    for idx, r in grid_df.head(10).iterrows():
        print(
            f"  {idx + 1:2d}. ccp_alpha={r['ccp_alpha']:<7g} min_leaf={int(r['min_samples_leaf']):2d} | "
            f"tune_auc={r['tune_auc']:.6f} | val_auc={r['val_auc']:.6f} | "
            f"nodes={int(r['nodes']):4d} depth={int(r['depth']):2d}"
        )

    best_alpha = float(grid_df.loc[0, "ccp_alpha"])
    best_leaf = int(grid_df.loc[0, "min_samples_leaf"])
    print(f"Hyperparameter terbaik Skema 1: ccp_alpha={best_alpha:g}, min_samples_leaf={best_leaf}")

    print("\n[5] BASELINE SKLEARN - SKEMA 2 (5-FOLD STRATIFIED CV)")
    variants = [
        (
            "a. mentah murni (eng=F, col=F, sent=F)",
            dict(add_engineered_features=False, drop_collinear=False, convert_sentinels_in_dtl=False),
        ),
        (
            "b. sentinel->NaN (eng=F, col=F, sent=T)",
            dict(add_engineered_features=False, drop_collinear=False, convert_sentinels_in_dtl=True),
        ),
        (
            "c. default tim   (eng=T, col=T, sent=T)",
            dict(add_engineered_features=True, drop_collinear=True, convert_sentinels_in_dtl=True),
        ),
        (
            "d. eng no-col    (eng=T, col=F, sent=T)",
            dict(add_engineered_features=True, drop_collinear=False, convert_sentinels_in_dtl=True),
        ),
    ]

    for label, kwargs in variants:
        oof = np.zeros(len(train_df), dtype=float)
        fold_aucs = []
        fold_times = []
        feat_counts = []
        cv_notes = set()

        for fold_id in range(5):
            val_mask = folds == fold_id
            tr_df_f = train_df.loc[~val_mask].reset_index(drop=True)
            va_df_f = train_df.loc[val_mask].reset_index(drop=True)
            y_tr_f = tr_df_f["target"].to_numpy(dtype=int)
            y_va_f = va_df_f["target"].to_numpy(dtype=int)

            t0 = time.perf_counter()
            prep = ClassificationPreprocessor(mode="dtl", random_state=SEED, **kwargs)
            X_tr_f = prep.fit_transform(tr_df_f)
            X_va_f = prep.transform(va_df_f)
            _, [probs_f], note = fit_eval_tree(X_tr_f, y_tr_f, [X_va_f], best_alpha, best_leaf)
            elapsed = time.perf_counter() - t0

            if note:
                cv_notes.add(note)
            oof[val_mask] = probs_f
            fold_aucs.append(roc_auc_score(y_va_f, probs_f))
            fold_times.append(elapsed)
            feat_counts.append(X_tr_f.shape[1])

        oof_auc = roc_auc_score(y_all, oof)
        print(
            f"  {label}: OOF_AUC={oof_auc:.6f} | "
            f"mean_fold_AUC={np.mean(fold_aucs):.6f} (+/- {np.std(fold_aucs):.6f}) | "
            f"avg_time={np.mean(fold_times):.4f}s/fold | n_feat={feat_counts}"
        )
        if cv_notes:
            print(f"    catatan: {sorted(cv_notes)}")


if __name__ == "__main__":
    main()
