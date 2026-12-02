import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decision_tree import DecisionTreeC45
from src.features_dtl import DTLFeatureEngineer
from src.preprocessing import load_csv_with_str_id, prepare_classification

SEED = 42
DATA_DIR = ROOT / "data" / "klasifikasi"
OUT_DIR = ROOT / "output" / "klasifikasi" / "dtl"
PREV_PURE_OOF = 0.974947
PREV_LMT_OOF = 0.985294


def build_cv_cache(train_df, folds, fe_kwargs):
    y_all = train_df["target"].to_numpy(dtype=int)
    cache = []
    for fold_id in range(5):
        val_mask = folds == fold_id
        tr_df = train_df.loc[~val_mask].reset_index(drop=True)
        va_df = train_df.loc[val_mask].reset_index(drop=True)
        y_tr = tr_df["target"].to_numpy(dtype=int)
        y_va = va_df["target"].to_numpy(dtype=int)
        t0 = time.perf_counter()
        fe = DTLFeatureEngineer(**fe_kwargs)
        X_tr = fe.fit_transform(tr_df, y_tr)
        X_va = fe.transform(va_df)
        fe_time = time.perf_counter() - t0
        cache.append({
            "val_mask": val_mask,
            "X_tr": X_tr,
            "X_va": X_va,
            "y_tr": y_tr,
            "y_va": y_va,
            "cat_cols": list(fe.categorical_features_),
            "fe_time": fe_time,
        })
    return cache, y_all


def eval_cv(cache, y_all, model_kwargs):
    oof = np.zeros(len(y_all), dtype=np.float64)
    fold_aucs = []
    fold_times = []
    fold_nodes = []
    fold_leaves = []

    for fold in cache:
        t0 = time.perf_counter()
        clf = DecisionTreeC45(
            categorical_features=fold["cat_cols"],
            random_state=SEED,
            **model_kwargs,
        )
        clf.fit(fold["X_tr"], fold["y_tr"])
        probs = clf.predict_proba(fold["X_va"])[:, 1]
        elapsed = time.perf_counter() - t0 + fold["fe_time"]

        oof[fold["val_mask"]] = probs
        fold_aucs.append(roc_auc_score(fold["y_va"], probs))
        fold_times.append(elapsed)
        fold_nodes.append(clf.get_n_nodes())
        fold_leaves.append(clf.get_n_leaves())

    return {
        "oof_auc": float(roc_auc_score(y_all, oof)),
        "mean_auc": float(np.mean(fold_aucs)),
        "std_auc": float(np.std(fold_aucs)),
        "avg_nodes": float(np.mean(fold_nodes)),
        "avg_leaves": float(np.mean(fold_leaves)),
        "avg_time": float(np.mean(fold_times)),
        "n_features": int(cache[0]["X_tr"].shape[1]),
    }


def fmt_res(tag, res):
    return (
        f"  {tag:52s} | OOF={res['oof_auc']:.6f} | "
        f"fold={res['mean_auc']:.6f}+/-{res['std_auc']:.6f} | "
        f"nodes={res['avg_nodes']:5.1f} lf={res['avg_leaves']:5.1f} | "
        f"t={res['avg_time']:.2f}s/f | nf={res['n_features']}"
    )


def validate_submission(csv_path, test_ids, sample_ids):
    sub = pd.read_csv(csv_path, dtype={"id": str}, keep_default_na=False)
    assert list(sub.columns) == ["id", "target"], f"Header tidak valid: {list(sub.columns)}"
    assert len(sub) == 3409, f"Jumlah baris harus 3409, didapat {len(sub)}"
    assert np.array_equal(sub["id"].to_numpy(dtype=str), test_ids), "ID tidak cocok test.csv"
    assert np.array_equal(sub["id"].to_numpy(dtype=str), sample_ids), "ID tidak cocok sample_submission.csv"
    vals = pd.to_numeric(sub["target"], errors="raise").to_numpy(dtype=np.float64)
    assert np.isfinite(vals).all(), "Terdapat NaN atau Inf pada target submission"
    assert float(vals.min()) >= 0.0 and float(vals.max()) <= 1.0, "Target di luar [0, 1]"
    q25, q50, q75 = np.percentile(vals, [25, 50, 75])
    print(
        f"  VALID {csv_path.relative_to(ROOT)} | rows={len(sub)} | "
        f"min={vals.min():.6f} p25={q25:.6f} med={q50:.6f} "
        f"mean={vals.mean():.6f} p75={q75:.6f} max={vals.max():.6f}",
        flush=True,
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df = load_csv_with_str_id(DATA_DIR / "train.csv")
    test_df = load_csv_with_str_id(DATA_DIR / "test.csv")
    sample_df = load_csv_with_str_id(DATA_DIR / "sample_submission.csv")
    folds = np.load(OUT_DIR / "cv_folds.npy")

    cfg_path = OUT_DIR / "best_configs.json"
    saved_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}

    print("[BAGIAN 1] MICRO-TUNING PURE C4.5 (shrinkage_lambda x ccp_alpha)", flush=True)
    pure_fe_kw = dict(
        add_missing_flags=True,
        convert_sentinels=True,
        add_domain_features=False,
        add_log_transforms=False,
        add_interactions=False,
        add_rank_features=False,
        add_spline_basis=False,
        n_rbf_landmarks=0,
        n_pca_components=0,
        random_state=SEED,
    )
    pure_cache, y_all = build_cv_cache(train_df, folds, pure_fe_kw)

    pure_recs = []
    for alpha in [0.0, 0.0003]:
        for lam in [40.0, 60.0, 80.0, 120.0, 200.0]:
            kw = dict(
                criterion="entropy",
                min_samples_leaf=10,
                ccp_alpha=alpha,
                max_depth=None,
                shrinkage_lambda=lam,
                laplace_m=0.0,
                leaf_model="constant",
            )
            res = eval_cv(pure_cache, y_all, kw)
            pure_recs.append((res["oof_auc"], kw, res))
            print(fmt_res(f"alpha={alpha:<6g} hs={lam:<5g}", res), flush=True)

    pure_recs.sort(key=lambda x: x[0], reverse=True)
    best_pure_auc, best_pure_model_kw, best_pure_res = pure_recs[0]
    print(
        f"Terbaik Pure C4.5: OOF={best_pure_auc:.6f} "
        f"(vs rekor {PREV_PURE_OOF:.6f}, delta={best_pure_auc - PREV_PURE_OOF:+.6f})",
        flush=True,
    )

    print("\n[BAGIAN 2] ABLASI FITUR NON-LINEAR LMT (md=3, leaf=250, rr=1, lr=100)", flush=True)
    lmt_base_kw = dict(
        criterion="gain_ratio",
        max_depth=3,
        min_samples_leaf=250,
        ccp_alpha=0.0,
        leaf_model="logistic",
        root_reg=1.0,
        leaf_reg=100.0,
        leaf_max_iter=15,
    )

    fe_variants = [
        (
            "a. missing+sentinel + rank(all)",
            dict(
                add_missing_flags=True, convert_sentinels=True,
                add_domain_features=False, add_log_transforms=False, add_interactions=False,
                add_rank_features=True, add_spline_basis=False, n_knots=4,
                n_rbf_landmarks=0, rbf_gammas=(0.5, 1.5), rbf_use_feature_weights=False,
                n_pca_components=0, random_state=SEED,
            ),
        ),
        (
            "b. + domain + log + interactions",
            dict(
                add_missing_flags=True, convert_sentinels=True,
                add_domain_features=True, add_log_transforms=True, add_interactions=True,
                add_rank_features=True, add_spline_basis=False, n_knots=4,
                n_rbf_landmarks=0, rbf_gammas=(0.5, 1.5), rbf_use_feature_weights=False,
                n_pca_components=0, random_state=SEED,
            ),
        ),
        (
            "c. + spline_basis(n_knots=4)",
            dict(
                add_missing_flags=True, convert_sentinels=True,
                add_domain_features=True, add_log_transforms=True, add_interactions=True,
                add_rank_features=True, add_spline_basis=True, n_knots=4,
                n_rbf_landmarks=0, rbf_gammas=(0.5, 1.5), rbf_use_feature_weights=False,
                n_pca_components=0, random_state=SEED,
            ),
        ),
        (
            "d. + rbf(250, weighted=False) + spline",
            dict(
                add_missing_flags=True, convert_sentinels=True,
                add_domain_features=True, add_log_transforms=True, add_interactions=True,
                add_rank_features=True, add_spline_basis=True, n_knots=4,
                n_rbf_landmarks=250, rbf_gammas=(0.5, 1.5), rbf_use_feature_weights=False,
                n_pca_components=0, random_state=SEED,
            ),
        ),
        (
            "e. + rbf(250, weighted=True) + spline",
            dict(
                add_missing_flags=True, convert_sentinels=True,
                add_domain_features=True, add_log_transforms=True, add_interactions=True,
                add_rank_features=True, add_spline_basis=True, n_knots=4,
                n_rbf_landmarks=250, rbf_gammas=(0.5, 1.5), rbf_use_feature_weights=True,
                n_pca_components=0, random_state=SEED,
            ),
        ),
        (
            "f1. + rbf(400, weighted=True) + spline",
            dict(
                add_missing_flags=True, convert_sentinels=True,
                add_domain_features=True, add_log_transforms=True, add_interactions=True,
                add_rank_features=True, add_spline_basis=True, n_knots=4,
                n_rbf_landmarks=400, rbf_gammas=(0.5, 1.5), rbf_use_feature_weights=True,
                n_pca_components=0, random_state=SEED,
            ),
        ),
        (
            "f2. + rbf(400, weighted=True) tanpa spline",
            dict(
                add_missing_flags=True, convert_sentinels=True,
                add_domain_features=True, add_log_transforms=True, add_interactions=True,
                add_rank_features=True, add_spline_basis=False, n_knots=4,
                n_rbf_landmarks=400, rbf_gammas=(0.5, 1.5), rbf_use_feature_weights=True,
                n_pca_components=0, random_state=SEED,
            ),
        ),
        (
            "f3. rank(all) + rbf(400, weighted=True) ringkas",
            dict(
                add_missing_flags=True, convert_sentinels=True,
                add_domain_features=False, add_log_transforms=False, add_interactions=False,
                add_rank_features=True, add_spline_basis=False, n_knots=4,
                n_rbf_landmarks=400, rbf_gammas=(0.5, 1.5), rbf_use_feature_weights=True,
                n_pca_components=0, random_state=SEED,
            ),
        ),
    ]

    b2_recs = []
    for name, fe_kw in fe_variants:
        cache, _ = build_cv_cache(train_df, folds, fe_kw)
        res = eval_cv(cache, y_all, lmt_base_kw)
        b2_recs.append((res["oof_auc"], name, fe_kw, cache, res))
        print(fmt_res(name, res), flush=True)

    b2_recs.sort(key=lambda x: x[0], reverse=True)
    best_fe_auc, best_fe_name, best_lmt_fe_kw, best_lmt_cache, _ = b2_recs[0]
    print(f"Pemenang Bagian 2: {best_fe_name} (OOF={best_fe_auc:.6f})", flush=True)

    print("\n[BAGIAN 3] TUNING HYPERPARAMETER LMT PADA FITUR TERBAIK", flush=True)
    if best_lmt_fe_kw.get("n_rbf_landmarks", 0) > 0:
        print("  [3a] Variasi rbf_gammas (rr=2.0, lr=150.0):", flush=True)
        gamma_recs = []
        for gammas in [(0.5, 1.5), (0.3, 1.0, 3.0), (0.25, 0.75, 2.0)]:
            fe_kw_g = dict(best_lmt_fe_kw, rbf_gammas=gammas)
            cache_g = (
                best_lmt_cache
                if gammas == best_lmt_fe_kw["rbf_gammas"]
                else build_cv_cache(train_df, folds, fe_kw_g)[0]
            )
            res = eval_cv(cache_g, y_all, dict(lmt_base_kw, root_reg=2.0, leaf_reg=150.0))
            gamma_recs.append((res["oof_auc"], gammas, fe_kw_g, cache_g, res))
            print(fmt_res(f"gammas={gammas}", res), flush=True)
        gamma_recs.sort(key=lambda x: x[0], reverse=True)
        best_lmt_fe_kw = gamma_recs[0][2]
        best_lmt_cache = gamma_recs[0][3]
        print(f"  Terpilih rbf_gammas={gamma_recs[0][1]} (OOF={gamma_recs[0][0]:.6f})", flush=True)

    print("  [3b] Sweep root_reg dan leaf_reg (md=3, leaf=250):", flush=True)
    rr_recs = []
    for rr in [0.5, 2.0, 10.0, 30.0]:
        kw = dict(lmt_base_kw, root_reg=rr, leaf_reg=150.0)
        res = eval_cv(best_lmt_cache, y_all, kw)
        rr_recs.append((res["oof_auc"], rr, kw, res))
        print(fmt_res(f"rr={rr:<4g} lr=150", res), flush=True)
    rr_recs.sort(key=lambda x: x[0], reverse=True)
    top_rrs = [r[1] for r in rr_recs[:2]]

    reg_recs = [(r[0], r[2], r[3]) for r in rr_recs]
    for rr in top_rrs:
        for lr in [50.0, 300.0, 600.0, 1200.0]:
            kw = dict(lmt_base_kw, root_reg=rr, leaf_reg=lr)
            res = eval_cv(best_lmt_cache, y_all, kw)
            reg_recs.append((res["oof_auc"], kw, res))
            print(fmt_res(f"rr={rr:<4g} lr={lr:<6g}", res), flush=True)

    reg_recs.sort(key=lambda x: x[0], reverse=True)
    best_rr = reg_recs[0][1]["root_reg"]
    best_lr = reg_recs[0][1]["leaf_reg"]
    print(f"  Terpilih regularisasi: root_reg={best_rr:g}, leaf_reg={best_lr:g}", flush=True)

    print("  [3c] Sweep max_depth, min_samples_leaf, dan criterion:", flush=True)
    struct_recs = []
    for md in [1, 2, 3, 4]:
        kw = dict(lmt_base_kw, max_depth=md, min_samples_leaf=250, root_reg=best_rr, leaf_reg=best_lr)
        res = eval_cv(best_lmt_cache, y_all, kw)
        struct_recs.append((res["oof_auc"], kw, res))
        print(fmt_res(f"md={md} leaf=250 rr={best_rr:g} lr={best_lr:g}", res), flush=True)

    struct_recs.sort(key=lambda x: x[0], reverse=True)
    top_mds = [r[1]["max_depth"] for r in struct_recs[:2]]
    for md in top_mds:
        for ml in [150, 400]:
            kw = dict(lmt_base_kw, max_depth=md, min_samples_leaf=ml, root_reg=best_rr, leaf_reg=best_lr)
            res = eval_cv(best_lmt_cache, y_all, kw)
            struct_recs.append((res["oof_auc"], kw, res))
            print(fmt_res(f"md={md} leaf={ml:3d} rr={best_rr:g} lr={best_lr:g}", res), flush=True)

    struct_recs.sort(key=lambda x: x[0], reverse=True)
    best_s_kw = struct_recs[0][1]

    for crit in ["gain_ratio", "entropy", "hellinger"]:
        if crit == best_s_kw["criterion"]:
            continue
        kw = dict(best_s_kw, criterion=crit)
        res = eval_cv(best_lmt_cache, y_all, kw)
        struct_recs.append((res["oof_auc"], kw, res))
        print(fmt_res(f"crit={crit} md={kw['max_depth']} leaf={kw['min_samples_leaf']}", res), flush=True)

    struct_recs.sort(key=lambda x: x[0], reverse=True)
    best_lmt_auc, best_lmt_model_kw, best_lmt_res = struct_recs[0]
    print(
        f"PEMENANG LMT TAHAP 2: OOF={best_lmt_auc:.6f} "
        f"(vs rekor {PREV_LMT_OOF:.6f}, delta={best_lmt_auc - PREV_LMT_OOF:+.6f})",
        flush=True,
    )
    print(f"  FE   : {best_lmt_fe_kw}", flush=True)
    print(f"  Model: {best_lmt_model_kw}", flush=True)

    print("\n[BAGIAN 4] VALIDASI SPLIT RESMI TIM (60/20/20, seed=42) & UPDATE SUBMISSION", flush=True)
    team_split = prepare_classification(DATA_DIR, mode="dtl", seed=SEED)
    idx_tr = team_split["split_indices"]["train"]
    idx_tu = team_split["split_indices"]["tune"]
    idx_va = team_split["split_indices"]["val"]

    df_tr = train_df.iloc[idx_tr].reset_index(drop=True)
    df_tu = train_df.iloc[idx_tu].reset_index(drop=True)
    df_va = train_df.iloc[idx_va].reset_index(drop=True)
    y_tr = df_tr["target"].to_numpy(dtype=int)
    y_tu = df_tu["target"].to_numpy(dtype=int)
    y_va = df_va["target"].to_numpy(dtype=int)

    team_results = {}
    for label, fe_kw, model_kw in [
        ("Pure C4.5", pure_fe_kw, best_pure_model_kw),
        ("Single-Tree LMT", best_lmt_fe_kw, best_lmt_model_kw),
    ]:
        t0 = time.perf_counter()
        fe = DTLFeatureEngineer(**fe_kw)
        X_tr = fe.fit_transform(df_tr, y_tr)
        X_tu = fe.transform(df_tu)
        X_va = fe.transform(df_va)

        clf = DecisionTreeC45(
            categorical_features=fe.categorical_features_,
            random_state=SEED,
            **model_kw,
        )
        clf.fit(X_tr, y_tr)
        p_tu = clf.predict_proba(X_tu)[:, 1]
        p_va = clf.predict_proba(X_va)[:, 1]
        elapsed = time.perf_counter() - t0

        tmp_path = OUT_DIR / "_tmp_verify_saveload.npz"
        clf.save(tmp_path)
        reloaded = DecisionTreeC45.load(tmp_path)
        p_va_reload = reloaded.predict_proba(X_va)[:, 1]
        np.testing.assert_allclose(p_va_reload, p_va, rtol=0.0, atol=0.0)
        tmp_path.unlink(missing_ok=True)

        pred_va = (p_va >= 0.5).astype(int)
        tu_auc = float(roc_auc_score(y_tu, p_tu))
        va_auc = float(roc_auc_score(y_va, p_va))
        prec = float(precision_score(y_va, pred_va, zero_division=0))
        rec = float(recall_score(y_va, pred_va, zero_division=0))
        f1 = float(f1_score(y_va, pred_va, zero_division=0))
        team_results[label] = {
            "tune_auc": tu_auc,
            "val_auc": va_auc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "nodes": clf.get_n_nodes(),
            "leaves": clf.get_n_leaves(),
            "depth": clf.get_depth(),
            "time_s": elapsed,
        }
        print(
            f"  {label:16s} | tune_auc={tu_auc:.6f} | val_auc={va_auc:.6f} | "
            f"P={prec:.4f} R={rec:.4f} F1={f1:.4f} | "
            f"nodes={clf.get_n_nodes()} leaves={clf.get_n_leaves()} depth={clf.get_depth()} | "
            f"t={elapsed:.2f}s | save/load=EXACT",
            flush=True,
        )

    test_ids = test_df["id"].to_numpy(dtype=str)
    sample_ids = sample_df["id"].to_numpy(dtype=str)
    y_full = train_df["target"].to_numpy(dtype=int)
    updated_any = False

    if best_pure_auc > PREV_PURE_OOF:
        t0 = time.perf_counter()
        fe = DTLFeatureEngineer(**pure_fe_kw)
        X_full = fe.fit_transform(train_df, y_full)
        X_test = fe.transform(test_df)
        clf = DecisionTreeC45(
            categorical_features=fe.categorical_features_,
            random_state=SEED,
            **best_pure_model_kw,
        )
        clf.fit(X_full, y_full)
        model_path = OUT_DIR / "model_dtl_pure.npz"
        clf.save(model_path)
        reloaded = DecisionTreeC45.load(model_path)
        probs_test = clf.predict_proba(X_test)[:, 1]
        np.testing.assert_allclose(reloaded.predict_proba(X_test)[:, 1], probs_test, rtol=0.0, atol=0.0)
        sub_path = OUT_DIR / "submission_dtl_pure.csv"
        pd.DataFrame({"id": test_ids, "target": probs_test}).to_csv(sub_path, index=False)
        print(
            f"  UPDATED Pure C4.5 | OOF {PREV_PURE_OOF:.6f} -> {best_pure_auc:.6f} | "
            f"nodes={clf.get_n_nodes()} leaves={clf.get_n_leaves()} t={time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        validate_submission(sub_path, test_ids, sample_ids)
        saved_cfg["pure_c45"] = {
            "fe_kwargs": pure_fe_kw,
            "model_kwargs": best_pure_model_kw,
            "cv_5fold": best_pure_res,
            "team_split": team_results["Pure C4.5"],
        }
        updated_any = True
    else:
        print(f"  Pure C4.5 tidak melampaui rekor ({best_pure_auc:.6f} <= {PREV_PURE_OOF:.6f}); file dipertahankan.", flush=True)

    if best_lmt_auc > PREV_LMT_OOF:
        t0 = time.perf_counter()
        fe = DTLFeatureEngineer(**best_lmt_fe_kw)
        X_full = fe.fit_transform(train_df, y_full)
        X_test = fe.transform(test_df)
        clf = DecisionTreeC45(
            categorical_features=fe.categorical_features_,
            random_state=SEED,
            **best_lmt_model_kw,
        )
        clf.fit(X_full, y_full)
        model_path = OUT_DIR / "model_dtl_lmt.npz"
        clf.save(model_path)
        reloaded = DecisionTreeC45.load(model_path)
        probs_test = clf.predict_proba(X_test)[:, 1]
        np.testing.assert_allclose(reloaded.predict_proba(X_test)[:, 1], probs_test, rtol=0.0, atol=0.0)
        sub_path = OUT_DIR / "submission_dtl_lmt.csv"
        pd.DataFrame({"id": test_ids, "target": probs_test}).to_csv(sub_path, index=False)
        print(
            f"  UPDATED Single-Tree LMT | OOF {PREV_LMT_OOF:.6f} -> {best_lmt_auc:.6f} | "
            f"nodes={clf.get_n_nodes()} leaves={clf.get_n_leaves()} t={time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        validate_submission(sub_path, test_ids, sample_ids)
        fe_json = dict(best_lmt_fe_kw)
        if "rbf_gammas" in fe_json:
            fe_json["rbf_gammas"] = list(fe_json["rbf_gammas"])
        saved_cfg["single_tree_lmt"] = {
            "fe_kwargs": fe_json,
            "model_kwargs": best_lmt_model_kw,
            "cv_5fold": best_lmt_res,
            "team_split": team_results["Single-Tree LMT"],
        }
        updated_any = True
    else:
        print(f"  Single-Tree LMT tidak melampaui rekor ({best_lmt_auc:.6f} <= {PREV_LMT_OOF:.6f}); file dipertahankan.", flush=True)

    if updated_any:
        cfg_path.write_text(json.dumps(saved_cfg, indent=2, sort_keys=True), encoding="utf-8")
        print(f"  Updated config: {cfg_path.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
