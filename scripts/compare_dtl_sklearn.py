import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cost_sensitive import choose_cost_threshold, evaluate_cost
from src.decision_tree import DecisionTreeC45
from src.features_dtl import DTLFeatureEngineer
from src.preprocessing import load_csv_with_str_id, prepare_classification

SEED = 42
DATA_DIR = ROOT / "data" / "klasifikasi"
OUT_DIR = ROOT / "output" / "klasifikasi" / "dtl"


def eval_predictions(y_tu, p_tu, y_va, p_va):
    pred_va = (p_va >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_va, pred_va, labels=[0, 1]).ravel()
    return {
        "roc_auc_tune": float(roc_auc_score(y_tu, p_tu)),
        "roc_auc": float(roc_auc_score(y_va, p_va)),
        "accuracy": float(accuracy_score(y_va, pred_va)),
        "precision": float(precision_score(y_va, pred_va, zero_division=0)),
        "recall": float(recall_score(y_va, pred_va, zero_division=0)),
        "f1": float(f1_score(y_va, pred_va, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def plot_roc_comparison(roc_entries, y_va, save_path):
    fig, ax = plt.subplots(figsize=(7.6, 5.8))
    colors = ["#6b7280", "#2563eb", "#d97706", "#dc2626"]
    styles = ["--", "-.", "-", "-"]
    widths = [1.6, 1.9, 2.0, 2.4]

    for (label, p_va), color, ls, lw in zip(roc_entries, colors, styles, widths):
        fpr, tpr, _ = roc_curve(y_va, p_va)
        auc = roc_auc_score(y_va, p_va)
        ax.plot(fpr, tpr, label=f"{label} (AUC = {auc:.4f})", color=color, linestyle=ls, linewidth=lw)

    ax.plot([0, 1], [0, 1], color="#9ca3af", linestyle=":", linewidth=1.1, label="Random (AUC = 0.5000)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("False Positive Rate", fontsize=10.5)
    ax.set_ylabel("True Positive Rate", fontsize=10.5)
    ax.set_title("Perbandingan Kurva ROC pada Split Validasi (60/20/20)", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=8.8)
    fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_confusion_matrices(cm_entries, y_va, save_path):
    fig, axes = plt.subplots(1, len(cm_entries), figsize=(13.2, 4.2), layout="constrained")
    vmax = max(
        int(confusion_matrix(y_va, (p_va >= 0.5).astype(int), labels=[0, 1]).max())
        for _, p_va in cm_entries
    )
    for ax, (label, p_va) in zip(axes, cm_entries):
        pred = (p_va >= 0.5).astype(int)
        cm = confusion_matrix(y_va, pred, labels=[0, 1])
        acc = accuracy_score(y_va, pred)
        f1 = f1_score(y_va, pred, zero_division=0)
        ConfusionMatrixDisplay(cm, display_labels=["Legitimate", "Phishing"]).plot(
            ax=ax, colorbar=False, cmap="Blues", im_kw={"vmin": 0, "vmax": vmax}
        )
        ax.set_title(f"{label}\nAcc={acc:.4f} | F1={f1:.4f}", fontsize=9.8, fontweight="bold")
    fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((OUT_DIR / "best_configs.json").read_text(encoding="utf-8"))

    train_df = load_csv_with_str_id(DATA_DIR / "train.csv")
    team_dtl = prepare_classification(DATA_DIR, mode="dtl", seed=SEED)
    idx_tr = team_dtl["split_indices"]["train"]
    idx_tu = team_dtl["split_indices"]["tune"]
    idx_va = team_dtl["split_indices"]["val"]

    df_tr = train_df.iloc[idx_tr].reset_index(drop=True)
    df_tu = train_df.iloc[idx_tu].reset_index(drop=True)
    df_va = train_df.iloc[idx_va].reset_index(drop=True)
    y_tr = team_dtl["y_train"]
    y_tu = team_dtl["y_tune"]
    y_va = team_dtl["y_val"]
    val_ids = np.asarray(team_dtl["val_ids"], dtype=str)

    X_tr_sk = team_dtl["X_train"].to_numpy(dtype=np.float64)
    X_tu_sk = team_dtl["X_tune"].to_numpy(dtype=np.float64)
    X_va_sk = team_dtl["X_val"].to_numpy(dtype=np.float64)

    metric_rows = []
    cost_rows = []
    pred_frames = []
    val_probas = {}

    def record_model(impl, varian, model_name, p_tu, p_va, n_nodes, n_leaves, depth, fit_s, pred_s):
        m = eval_predictions(y_tu, p_tu, y_va, p_va)
        metric_rows.append({
            "implementasi": impl,
            "varian": varian,
            "model": model_name,
            **m,
            "n_nodes": int(n_nodes),
            "n_leaves": int(n_leaves),
            "depth": int(depth),
            "fit_time_s": float(fit_s),
            "predict_time_s": float(pred_s),
        })
        pred_frames.append(
            pd.DataFrame({
                "id": val_ids,
                "y_true": y_va.astype(int),
                "p_phishing": np.asarray(p_va, dtype=np.float64),
                "implementasi": impl,
                "varian": varian,
            })
        )
        val_probas[model_name] = p_va

        t_opt = choose_cost_threshold(y_tu, p_tu)
        for skenario, thr in [("Baseline (t=0.5)", 0.5), ("Cost-sensitive (tune)", t_opt)]:
            c = evaluate_cost(y_va, p_va, thr)
            c["f1"] = float(f1_score(y_va, p_va >= thr, zero_division=0))
            cost_rows.append({"model": model_name, "skenario": skenario, **c})

    # 1. sklearn DecisionTree (entropy, default)
    t0 = time.perf_counter()
    sk_def = DecisionTreeClassifier(criterion="entropy", random_state=SEED).fit(X_tr_sk, y_tr)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_tu = sk_def.predict_proba(X_tu_sk)[:, 1]
    p_va = sk_def.predict_proba(X_va_sk)[:, 1]
    pred_s = time.perf_counter() - t1
    record_model(
        "scikit-learn",
        "sklearn_default",
        "sklearn DT (entropy, default)",
        p_tu,
        p_va,
        sk_def.tree_.node_count,
        sk_def.get_n_leaves(),
        sk_def.get_depth(),
        fit_s,
        pred_s,
    )

    # 2. sklearn DecisionTree (entropy, tuned ccp_alpha)
    t0 = time.perf_counter()
    sk_tun = DecisionTreeClassifier(
        criterion="entropy", ccp_alpha=0.003, min_samples_leaf=40, random_state=SEED
    ).fit(X_tr_sk, y_tr)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_tu = sk_tun.predict_proba(X_tu_sk)[:, 1]
    p_va = sk_tun.predict_proba(X_va_sk)[:, 1]
    pred_s = time.perf_counter() - t1
    record_model(
        "scikit-learn",
        "sklearn_tuned",
        "sklearn DT (entropy, ccp_alpha=0.003)",
        p_tu,
        p_va,
        sk_tun.tree_.node_count,
        sk_tun.get_n_leaves(),
        sk_tun.get_depth(),
        fit_s,
        pred_s,
    )

    # 3. DecisionTreeC45 (Pure C4.5 + Hierarchical Shrinkage)
    pure_fe_kw = dict(cfg["pure_c45"]["fe_kwargs"])
    pure_model_kw = dict(cfg["pure_c45"]["model_kwargs"])
    t0 = time.perf_counter()
    fe_pure = DTLFeatureEngineer(**pure_fe_kw)
    X_tr_p = fe_pure.fit_transform(df_tr, y_tr)
    clf_pure = DecisionTreeC45(
        categorical_features=fe_pure.categorical_features_,
        random_state=SEED,
        **pure_model_kw,
    ).fit(X_tr_p, y_tr)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    X_tu_p = fe_pure.transform(df_tu)
    X_va_p = fe_pure.transform(df_va)
    p_tu = clf_pure.predict_proba(X_tu_p)[:, 1]
    p_va = clf_pure.predict_proba(X_va_p)[:, 1]
    pred_s = time.perf_counter() - t1
    record_model(
        "scratch",
        "scratch_pure_c45_hs",
        "DecisionTreeC45 (Pure C4.5 + HS)",
        p_tu,
        p_va,
        clf_pure.get_n_nodes(),
        clf_pure.get_n_leaves(),
        clf_pure.get_depth(),
        fit_s,
        pred_s,
    )

    # 4. DecisionTreeC45 (Single-Tree LMT + NCA L1)
    lmt_fe_kw = dict(cfg["single_tree_lmt"]["fe_kwargs"])
    if "rbf_gammas" in lmt_fe_kw and lmt_fe_kw["rbf_gammas"] is not None:
        lmt_fe_kw["rbf_gammas"] = tuple(lmt_fe_kw["rbf_gammas"])
    lmt_model_kw = dict(cfg["single_tree_lmt"]["model_kwargs"])
    use_base = bool(cfg["single_tree_lmt"].get("use_base_splits", True))

    t0 = time.perf_counter()
    fe_lmt = DTLFeatureEngineer(**lmt_fe_kw)
    X_tr_l = fe_lmt.fit_transform(df_tr, y_tr)
    clf_lmt = DecisionTreeC45(
        categorical_features=fe_lmt.categorical_features_,
        split_features=fe_lmt.base_feature_names_ if use_base else None,
        random_state=SEED,
        **lmt_model_kw,
    ).fit(X_tr_l, y_tr)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    X_tu_l = fe_lmt.transform(df_tu)
    X_va_l = fe_lmt.transform(df_va)
    p_tu = clf_lmt.predict_proba(X_tu_l)[:, 1]
    p_va = clf_lmt.predict_proba(X_va_l)[:, 1]
    pred_s = time.perf_counter() - t1
    record_model(
        "scratch",
        "scratch_lmt_nca_l1",
        "DecisionTreeC45 (Single-Tree LMT + NCA L1)",
        p_tu,
        p_va,
        clf_lmt.get_n_nodes(),
        clf_lmt.get_n_leaves(),
        clf_lmt.get_depth(),
        fit_s,
        pred_s,
    )

    metrik_df = pd.DataFrame(metric_rows)
    cost_df = pd.DataFrame(cost_rows)
    pred_df = pd.concat(pred_frames, ignore_index=True)
    metrik_df.to_csv(OUT_DIR / "metrik.csv", index=False)
    cost_df.to_csv(OUT_DIR / "cost_sensitive.csv", index=False)
    pred_df.to_csv(OUT_DIR / "prediksi_validasi.csv", index=False)

    print("[1] TABEL PERBANDINGAN METRIK PADA SPLIT RESMI TIM (60/20/20, seed=42)")
    disp_cols = [
        "model",
        "roc_auc_tune",
        "roc_auc",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "n_nodes",
        "n_leaves",
        "depth",
        "fit_time_s",
        "predict_time_s",
    ]
    print(metrik_df[disp_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n[2] EVALUASI COST-SENSITIVE (biaya = 2*FN + FP, threshold dari tune -> eval di val)")
    cost_cols = ["model", "skenario", "threshold", "TN", "FP", "FN", "TP", "biaya", "precision", "recall", "f1"]
    print(cost_df[cost_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Visualisasi ROC & Confusion Matrix
    roc_path = OUT_DIR / "roc_comparison.png"
    cm_path = OUT_DIR / "confusion_matrix.png"
    plot_roc_comparison([(name, val_probas[name]) for name in metrik_df["model"]], y_va, roc_path)
    plot_confusion_matrices(
        [
            ("sklearn DT (tuned)", val_probas["sklearn DT (entropy, ccp_alpha=0.003)"]),
            ("Pure C4.5 + HS", val_probas["DecisionTreeC45 (Pure C4.5 + HS)"]),
            ("Single-Tree LMT + NCA L1", val_probas["DecisionTreeC45 (Single-Tree LMT + NCA L1)"]),
        ],
        y_va,
        cm_path,
    )

    # Visualisasi bonus pohon top_n dari model full-train tersimpan
    full_pure = DecisionTreeC45.load(OUT_DIR / "model_dtl_pure.npz")
    full_lmt = DecisionTreeC45.load(OUT_DIR / "model_dtl_lmt.npz")

    tree_paths = [
        full_pure.plot_tree(
            top_n=7,
            save_path=OUT_DIR / "tree_pure_top7.png",
            title="Pure C4.5 + Hierarchical Shrinkage (Full Train) | top_n=7",
        ),
        full_pure.plot_tree(
            top_n=15,
            save_path=OUT_DIR / "tree_pure_top15.png",
            title="Pure C4.5 + Hierarchical Shrinkage (Full Train) | top_n=15",
        ),
        full_lmt.plot_tree(
            top_n=7,
            save_path=OUT_DIR / "tree_lmt_top7.png",
            title="Single-Tree LMT + NCA L1 (Full Train) | top_n=7",
        ),
        full_lmt.plot_tree(
            top_n=15,
            save_path=OUT_DIR / "tree_lmt_top15.png",
            title="Single-Tree LMT + NCA L1 (Full Train) | top_n=15",
        ),
    ]

    print("\n[3] TOP-7 ATURAN PERCABANGAN POHON (FULL TRAIN)")
    print("  -- Pure C4.5 + Hierarchical Shrinkage (nodes={}, leaves={}, depth={}):".format(
        full_pure.get_n_nodes(), full_pure.get_n_leaves(), full_pure.get_depth()
    ))
    for rule in full_pure.export_rules(top_n=7):
        print(f"    {rule}")

    print("  -- Single-Tree LMT + NCA L1 (nodes={}, leaves={}, depth={}):".format(
        full_lmt.get_n_nodes(), full_lmt.get_n_leaves(), full_lmt.get_depth()
    ))
    for rule in full_lmt.export_rules(top_n=7):
        print(f"    {rule}")

    print("\n[4] VERIFIKASI ARTEFAK VISUALISASI & CSV")
    all_outputs = [
        *tree_paths,
        roc_path,
        cm_path,
        OUT_DIR / "metrik.csv",
        OUT_DIR / "cost_sensitive.csv",
        OUT_DIR / "prediksi_validasi.csv",
    ]
    for p in all_outputs:
        assert p.is_file() and p.stat().st_size > 0, f"File hilang atau kosong: {p}"
        print(f"  OK {str(p.relative_to(ROOT)):48s} | {p.stat().st_size:9,d} bytes")


if __name__ == "__main__":
    main()
