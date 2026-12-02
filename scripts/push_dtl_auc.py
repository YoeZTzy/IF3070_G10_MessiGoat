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
PREV_LMT_OOF = 0.987347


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
            "base_cols": list(fe.base_feature_names_),
            "fe_time": fe_time,
        })
    return cache, y_all


def eval_cv(cache, y_all, model_kwargs, use_base_splits=True):
    oof = np.zeros(len(y_all), dtype=np.float64)
    fold_aucs = []
    fold_times = []
    fold_nodes = []
    fold_leaves = []

    for fold in cache:
        t0 = time.perf_counter()
        split_cols = fold["base_cols"] if use_base_splits else None
        clf = DecisionTreeC45(
            categorical_features=fold["cat_cols"],
            split_features=split_cols,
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
        "n_split_features": int(len(cache[0]["base_cols"]) if use_base_splits else cache[0]["X_tr"].shape[1]),
    }


def fmt_res(tag, res):
    return (
        f"  {tag:54s} | OOF={res['oof_auc']:.6f} | "
        f"fold={res['mean_auc']:.6f}+/-{res['std_auc']:.6f} | "
        f"nd={res['avg_nodes']:4.1f} lf={res['avg_leaves']:4.1f} | "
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

    print("[EKSPERIMEN 1] SPLIT/LEAF DECOUPLING + PAIRWISE + FINER SPLINES", flush=True)
    fe_1a_kw = dict(
        add_missing_flags=True, convert_sentinels=True,
        add_domain_features=True, add_log_transforms=True, add_interactions=True,
        add_rank_features=True, add_spline_basis=True, spline_top_k=25, n_knots=4,
        add_pairwise_top_k=0, n_rbf_landmarks=0, n_pca_components=0, random_state=SEED,
    )
    cache_1a, y_all = build_cv_cache(train_df, folds, fe_1a_kw)

    base_lmt_kw = dict(
        criterion="gain_ratio",
        max_depth=4,
        min_samples_leaf=150,
        ccp_alpha=0.0,
        leaf_model="logistic",
        root_reg=10.0,
        leaf_reg=600.0,
        leaf_max_iter=15,
        leaf_use_dual=True,
    )

    res_1a = eval_cv(cache_1a, y_all, base_lmt_kw, use_base_splits=False)
    print(fmt_res("1a. baseline 331 feat (split=ALL)", res_1a), flush=True)

    res_1b = eval_cv(cache_1a, y_all, base_lmt_kw, use_base_splits=True)
    print(fmt_res("1b. baseline 331 feat (split=BASE)", res_1b), flush=True)

    fe_1c_kw = dict(
        add_missing_flags=True, convert_sentinels=True,
        add_domain_features=True, add_log_transforms=True, add_interactions=True,
        add_rank_features=True, add_spline_basis=True, spline_top_k=35, n_knots=6,
        add_pairwise_top_k=18, n_rbf_landmarks=0, n_pca_components=0, random_state=SEED,
    )
    cache_1c, _ = build_cv_cache(train_df, folds, fe_1c_kw)

    exp1_recs = [
        (res_1a["oof_auc"], "1a", fe_1a_kw, base_lmt_kw, False, cache_1a, res_1a),
        (res_1b["oof_auc"], "1b", fe_1a_kw, base_lmt_kw, True, cache_1a, res_1b),
    ]
    for rr in [10.0, 30.0, 80.0]:
        for lr in [600.0, 1500.0]:
            kw = dict(base_lmt_kw, root_reg=rr, leaf_reg=lr)
            res = eval_cv(cache_1c, y_all, kw, use_base_splits=True)
            exp1_recs.append((res["oof_auc"], f"1c rr={rr:g} lr={lr:g}", fe_1c_kw, kw, True, cache_1c, res))
            print(fmt_res(f"1c. +spline(35x6)+pair(18) rr={rr:<3g} lr={lr:<5g}", res), flush=True)

    exp1_recs.sort(key=lambda x: x[0], reverse=True)
    best_exp1 = exp1_recs[0]
    print(f"Pemenang Eksperimen 1: {best_exp1[1]} (OOF={best_exp1[0]:.6f})", flush=True)

    print("\n[EKSPERIMEN 2] ARD-WEIGHTED K-MEANS++ RBF KERNEL DI DAUN (split=BASE)", flush=True)
    fe_2a_kw = dict(
        add_missing_flags=True, convert_sentinels=True,
        add_domain_features=True, add_log_transforms=True, add_interactions=True,
        add_rank_features=True, add_spline_basis=False, add_pairwise_top_k=0,
        n_rbf_landmarks=300, rbf_gammas=(0.3, 1.0, 3.0), rbf_weight_mode="auc",
        rbf_weight_power=2.0, n_pca_components=0, random_state=SEED,
    )
    cache_2a, _ = build_cv_cache(train_df, folds, fe_2a_kw)

    exp2a_recs = []
    for rr in [5.0, 20.0, 60.0]:
        for lr in [300.0, 1000.0, 2500.0]:
            kw = dict(base_lmt_kw, root_reg=rr, leaf_reg=lr)
            res = eval_cv(cache_2a, y_all, kw, use_base_splits=True)
            exp2a_recs.append((res["oof_auc"], rr, lr, kw, res))
            print(fmt_res(f"2a. rbf300(auc) rr={rr:<3g} lr={lr:<5g}", res), flush=True)

    exp2a_recs.sort(key=lambda x: x[0], reverse=True)
    best_2a_auc, best_2a_rr, best_2a_lr, best_2a_kw, best_2a_res = exp2a_recs[0]
    print(
        f"Terbaik 2a (auc): rr={best_2a_rr:g}, lr={best_2a_lr:g} (OOF={best_2a_auc:.6f})",
        flush=True,
    )

    fe_2b_kw = dict(fe_2a_kw, rbf_weight_mode="logistic")
    cache_2b, _ = build_cv_cache(train_df, folds, fe_2b_kw)
    res_2b = eval_cv(cache_2b, y_all, best_2a_kw, use_base_splits=True)
    print(fmt_res(f"2b. rbf300(logistic) rr={best_2a_rr:<3g} lr={best_2a_lr:<5g}", res_2b), flush=True)

    if res_2b["oof_auc"] > best_2a_auc:
        best_rbf_mode = "logistic"
        best_2ab = (res_2b["oof_auc"], "2b rbf300(logistic)", fe_2b_kw, best_2a_kw, True, cache_2b, res_2b)
    else:
        best_rbf_mode = "auc"
        best_2ab = (best_2a_auc, "2a rbf300(auc)", fe_2a_kw, best_2a_kw, True, cache_2a, best_2a_res)

    exp2_recs = [best_2ab]

    # Gabungkan fitur terbaik Eksperimen 1 + RBF terbaik Eksperimen 2
    fe_2c_300_kw = dict(
        best_exp1[2],
        n_rbf_landmarks=300,
        rbf_gammas=(0.3, 1.0, 3.0),
        rbf_weight_mode=best_rbf_mode,
        rbf_weight_power=2.0,
    )
    cache_2c_300, _ = build_cv_cache(train_df, folds, fe_2c_300_kw)
    for rr, lr in [(best_2a_rr, best_2a_lr), (max(20.0, best_2a_rr), max(1000.0, best_2a_lr))]:
        kw = dict(base_lmt_kw, root_reg=rr, leaf_reg=lr)
        res = eval_cv(cache_2c_300, y_all, kw, use_base_splits=True)
        exp2_recs.append((res["oof_auc"], f"2c exp1+rbf300({best_rbf_mode}) rr={rr:g} lr={lr:g}", fe_2c_300_kw, kw, True, cache_2c_300, res))
        print(fmt_res(f"2c. exp1+rbf300({best_rbf_mode}) rr={rr:<3g} lr={lr:<5g}", res), flush=True)

    exp2_recs.sort(key=lambda x: x[0], reverse=True)
    if exp2_recs[0][6]["avg_time"] < 15.0:
        fe_2c_500_kw = dict(exp2_recs[0][2], n_rbf_landmarks=500)
        cache_2c_500, _ = build_cv_cache(train_df, folds, fe_2c_500_kw)
        kw_500 = exp2_recs[0][3]
        res_500 = eval_cv(cache_2c_500, y_all, kw_500, use_base_splits=True)
        exp2_recs.append((res_500["oof_auc"], f"2c-500 rbf500({best_rbf_mode})", fe_2c_500_kw, kw_500, True, cache_2c_500, res_500))
        print(fmt_res(f"2c. rbf500({best_rbf_mode}) rr={kw_500['root_reg']:<3g} lr={kw_500['leaf_reg']:<5g}", res_500), flush=True)

    exp2_recs.sort(key=lambda x: x[0], reverse=True)
    print(f"Pemenang Eksperimen 2: {exp2_recs[0][1]} (OOF={exp2_recs[0][0]:.6f})", flush=True)

    winner_rep = exp2_recs[0] if exp2_recs[0][0] >= best_exp1[0] else best_exp1
    win_fe_kw = winner_rep[2]
    win_model_kw = dict(winner_rep[3])
    win_use_base = winner_rep[4]
    win_cache = winner_rep[5]
    print(
        f"\n[EKSPERIMEN 3] TUNING STRUKTUR POHON FINAL PADA: {winner_rep[1]} (OOF={winner_rep[0]:.6f})",
        flush=True,
    )

    exp3_recs = [(winner_rep[0], win_model_kw, winner_rep[6])]
    depth_recs = []
    for md in [3, 4, 5, 6]:
        kw = dict(win_model_kw, max_depth=md, min_samples_leaf=150)
        res = eval_cv(win_cache, y_all, kw, use_base_splits=win_use_base)
        depth_recs.append((res["oof_auc"], md, kw, res))
        exp3_recs.append((res["oof_auc"], kw, res))
        print(fmt_res(f"3a. md={md} leaf=150", res), flush=True)

    depth_recs.sort(key=lambda x: x[0], reverse=True)
    top_mds = [r[1] for r in depth_recs[:2]]
    for md in top_mds:
        for ml in [80, 120, 180, 250]:
            kw = dict(win_model_kw, max_depth=md, min_samples_leaf=ml)
            res = eval_cv(win_cache, y_all, kw, use_base_splits=win_use_base)
            exp3_recs.append((res["oof_auc"], kw, res))
            print(fmt_res(f"3b. md={md} leaf={ml:3d}", res), flush=True)

    exp3_recs.sort(key=lambda x: x[0], reverse=True)
    best_3ab_kw = exp3_recs[0][1]

    rr0 = best_3ab_kw["root_reg"]
    lr0 = best_3ab_kw["leaf_reg"]
    fine_rr = sorted({max(0.5, round(rr0 * f, 2)) for f in (0.5, 1.0, 2.0)})
    fine_lr = sorted({max(50.0, round(lr0 * f, 2)) for f in (0.5, 1.0, 2.0)})
    for rr in fine_rr:
        for lr in fine_lr:
            if rr == rr0 and lr == lr0:
                continue
            kw = dict(best_3ab_kw, root_reg=rr, leaf_reg=lr)
            res = eval_cv(win_cache, y_all, kw, use_base_splits=win_use_base)
            exp3_recs.append((res["oof_auc"], kw, res))
            print(fmt_res(f"3c. fine rr={rr:<5g} lr={lr:<6g}", res), flush=True)

    exp3_recs.sort(key=lambda x: x[0], reverse=True)
    best_3c_kw = exp3_recs[0][1]
    alt_crit = "entropy" if best_3c_kw["criterion"] == "gain_ratio" else "gain_ratio"
    kw_alt = dict(best_3c_kw, criterion=alt_crit)
    res_alt = eval_cv(win_cache, y_all, kw_alt, use_base_splits=win_use_base)
    exp3_recs.append((res_alt["oof_auc"], kw_alt, res_alt))
    print(fmt_res(f"3d. crit={alt_crit}", res_alt), flush=True)

    exp3_recs.sort(key=lambda x: x[0], reverse=True)
    final_oof, final_model_kw, final_res = exp3_recs[0]
    print(
        f"\nPEMENANG FINAL LMT: OOF={final_oof:.6f} "
        f"(vs rekor {PREV_LMT_OOF:.6f}, delta={final_oof - PREV_LMT_OOF:+.6f})",
        flush=True,
    )
    print(f"  FE   : {win_fe_kw}", flush=True)
    print(f"  Model: {final_model_kw} | use_base_splits={win_use_base}", flush=True)

    print("\n[EKSPERIMEN 4] VALIDASI SPLIT RESMI TIM (60/20/20, seed=42) & UPDATE SUBMISSION", flush=True)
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

    t0 = time.perf_counter()
    fe_team = DTLFeatureEngineer(**win_fe_kw)
    X_tr = fe_team.fit_transform(df_tr, y_tr)
    X_tu = fe_team.transform(df_tu)
    X_va = fe_team.transform(df_va)

    clf_team = DecisionTreeC45(
        categorical_features=fe_team.categorical_features_,
        split_features=fe_team.base_feature_names_ if win_use_base else None,
        random_state=SEED,
        **final_model_kw,
    )
    clf_team.fit(X_tr, y_tr)
    p_tu = clf_team.predict_proba(X_tu)[:, 1]
    p_va = clf_team.predict_proba(X_va)[:, 1]
    elapsed_team = time.perf_counter() - t0

    tmp_path = OUT_DIR / "_tmp_verify_final_lmt.npz"
    clf_team.save(tmp_path)
    reloaded_team = DecisionTreeC45.load(tmp_path)
    np.testing.assert_allclose(reloaded_team.predict_proba(X_va)[:, 1], p_va, rtol=0.0, atol=0.0)
    tmp_path.unlink(missing_ok=True)

    pred_va = (p_va >= 0.5).astype(int)
    team_summary = {
        "tune_auc": float(roc_auc_score(y_tu, p_tu)),
        "val_auc": float(roc_auc_score(y_va, p_va)),
        "precision": float(precision_score(y_va, pred_va, zero_division=0)),
        "recall": float(recall_score(y_va, pred_va, zero_division=0)),
        "f1": float(f1_score(y_va, pred_va, zero_division=0)),
        "nodes": clf_team.get_n_nodes(),
        "leaves": clf_team.get_n_leaves(),
        "depth": clf_team.get_depth(),
        "time_s": elapsed_team,
    }
    print(
        f"  Single-Tree LMT | tune_auc={team_summary['tune_auc']:.6f} | "
        f"val_auc={team_summary['val_auc']:.6f} | P={team_summary['precision']:.4f} "
        f"R={team_summary['recall']:.4f} F1={team_summary['f1']:.4f} | "
        f"nodes={team_summary['nodes']} leaves={team_summary['leaves']} depth={team_summary['depth']} | "
        f"t={elapsed_team:.2f}s | save/load=EXACT",
        flush=True,
    )

    if final_oof > PREV_LMT_OOF:
        t0 = time.perf_counter()
        y_full = train_df["target"].to_numpy(dtype=int)
        test_ids = test_df["id"].to_numpy(dtype=str)
        sample_ids = sample_df["id"].to_numpy(dtype=str)

        fe_full = DTLFeatureEngineer(**win_fe_kw)
        X_full = fe_full.fit_transform(train_df, y_full)
        X_test = fe_full.transform(test_df)

        clf_full = DecisionTreeC45(
            categorical_features=fe_full.categorical_features_,
            split_features=fe_full.base_feature_names_ if win_use_base else None,
            random_state=SEED,
            **final_model_kw,
        )
        clf_full.fit(X_full, y_full)

        model_path = OUT_DIR / "model_dtl_lmt.npz"
        clf_full.save(model_path)
        reloaded_full = DecisionTreeC45.load(model_path)
        probs_test = clf_full.predict_proba(X_test)[:, 1]
        np.testing.assert_allclose(reloaded_full.predict_proba(X_test)[:, 1], probs_test, rtol=0.0, atol=0.0)

        sub_path = OUT_DIR / "submission_dtl_lmt.csv"
        pd.DataFrame({"id": test_ids, "target": probs_test}).to_csv(sub_path, index=False)
        print(
            f"  UPDATED Single-Tree LMT | OOF {PREV_LMT_OOF:.6f} -> {final_oof:.6f} | "
            f"nodes={clf_full.get_n_nodes()} leaves={clf_full.get_n_leaves()} "
            f"depth={clf_full.get_depth()} t={time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        validate_submission(sub_path, test_ids, sample_ids)

        fe_json = dict(win_fe_kw)
        if "rbf_gammas" in fe_json and fe_json["rbf_gammas"] is not None:
            fe_json["rbf_gammas"] = list(fe_json["rbf_gammas"])
        saved_cfg["single_tree_lmt"] = {
            "fe_kwargs": fe_json,
            "model_kwargs": final_model_kw,
            "use_base_splits": bool(win_use_base),
            "cv_5fold": final_res,
            "team_split": team_summary,
        }
        cfg_path.write_text(json.dumps(saved_cfg, indent=2, sort_keys=True), encoding="utf-8")
        print(f"  Updated config: {cfg_path.relative_to(ROOT)}", flush=True)
    else:
        print(
            f"  Single-Tree LMT tidak melampaui rekor ({final_oof:.6f} <= {PREV_LMT_OOF:.6f}); "
            "file submission & config dipertahankan.",
            flush=True,
        )


if __name__ == "__main__":
    main()
