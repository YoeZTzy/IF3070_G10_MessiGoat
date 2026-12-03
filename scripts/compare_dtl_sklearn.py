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
    ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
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
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def plot_roc_comparison(roc_entries, y_va, save_path):
    fig, ax = plt.subplots(figsize=(7.6, 5.8))
    colors = ["#6b7280", "#2563eb", "#d97706", "#dc2626"]
    styles, widths = ["--", "-.", "-", "-"], [1.6, 1.9, 2.0, 2.4]
    for (label, p_va), color, ls, lw in zip(roc_entries, colors, styles, widths):
        fpr, tpr, _ = roc_curve(y_va, p_va)
        ax.plot(fpr, tpr, label=f"{label} (AUC = {roc_auc_score(y_va, p_va):.4f})", color=color, linestyle=ls, linewidth=lw)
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
    vmax = max(int(confusion_matrix(y_va, (p_va >= 0.5).astype(int), labels=[0, 1]).max()) for _, p_va in cm_entries)
    for ax, (label, p_va) in zip(axes, cm_entries):
        pred = (p_va >= 0.5).astype(int)
        cm = confusion_matrix(y_va, pred, labels=[0, 1])
        ConfusionMatrixDisplay(cm, display_labels=["Legitimate", "Phishing"]).plot(
            ax=ax, colorbar=False, cmap="Blues", im_kw={"vmin": 0, "vmax": vmax}
        )
        ax.set_title(
            f"{label}\nAcc={accuracy_score(y_va, pred):.4f} | F1={f1_score(y_va, pred, zero_division=0):.4f}",
            fontsize=9.8, fontweight="bold",
        )
    fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((OUT_DIR / "best_configs.json").read_text(encoding="utf-8"))

    train_df = load_csv_with_str_id(DATA_DIR / "train.csv")
    team_dtl = prepare_classification(DATA_DIR, mode="dtl", seed=SEED)
    idx_tr, idx_tu, idx_va = (team_dtl["split_indices"][k] for k in ("train", "tune", "val"))
    df_tr = train_df.iloc[idx_tr].reset_index(drop=True)
    df_tu = train_df.iloc[idx_tu].reset_index(drop=True)
    df_va = train_df.iloc[idx_va].reset_index(drop=True)
    y_tr, y_tu, y_va = team_dtl["y_train"], team_dtl["y_tune"], team_dtl["y_val"]
    val_ids = np.asarray(team_dtl["val_ids"], dtype=str)

    X_tr_sk = team_dtl["X_train"].to_numpy(dtype=np.float64)
    X_tu_sk = team_dtl["X_tune"].to_numpy(dtype=np.float64)
    X_va_sk = team_dtl["X_val"].to_numpy(dtype=np.float64)

    metric_rows, cost_rows, pred_frames, val_probas = [], [], [], {}

    def record_model(impl, varian, model_name, p_tu, p_va, n_nodes, n_leaves, depth, fit_s, pred_s):
        m = eval_predictions(y_tu, p_tu, y_va, p_va)
        metric_rows.append({
            "implementasi": impl, "varian": varian, "model": model_name, **m,
            "n_nodes": int(n_nodes), "n_leaves": int(n_leaves), "depth": int(depth),
            "fit_time_s": float(fit_s), "predict_time_s": float(pred_s),
        })
        pred_frames.append(pd.DataFrame({
            "id": val_ids, "y_true": y_va.astype(int),
            "p_phishing": np.asarray(p_va, dtype=np.float64),
            "implementasi": impl, "varian": varian,
        }))
        val_probas[model_name] = p_va

        t_opt = choose_cost_threshold(y_tu, p_tu)
        for skenario, thr in (("Baseline (t=0.5)", 0.5), ("Cost-sensitive (tune)", t_opt)):
            c = evaluate_cost(y_va, p_va, thr)
            c["f1"] = float(f1_score(y_va, p_va >= thr, zero_division=0))
            cost_rows.append({"model": model_name, "skenario": skenario, **c})

    # 1-2. Pembanding scikit-learn DecisionTreeClassifier (default & pruned)
    sklearn_specs = [
        ("sklearn_default", "sklearn DT (entropy, default)", {"criterion": "entropy", "random_state": SEED}),
        ("sklearn_tuned", "sklearn DT (entropy, ccp_alpha=0.003)",
         {"criterion": "entropy", "ccp_alpha": 0.003, "min_samples_leaf": 40, "random_state": SEED}),
    ]
    for varian, name, kw in sklearn_specs:
        t0 = time.perf_counter()
        clf = DecisionTreeClassifier(**kw).fit(X_tr_sk, y_tr)
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        p_tu, p_va = clf.predict_proba(X_tu_sk)[:, 1], clf.predict_proba(X_va_sk)[:, 1]
        pred_s = time.perf_counter() - t1
        record_model("scikit-learn", varian, name, p_tu, p_va, clf.tree_.node_count, clf.get_n_leaves(), clf.get_depth(), fit_s, pred_s)

    # 3-4. DecisionTreeC45 (Pure C4.5 + HS dan Single-Tree LMT + NCA L1)
    dtl_specs = [
        ("scratch_pure_c45_hs", "DecisionTreeC45 (Pure C4.5 + HS)", cfg["pure_c45"], False),
        ("scratch_lmt_nca_l1", "DecisionTreeC45 (Single-Tree LMT + NCA L1)",
         cfg["single_tree_lmt"], bool(cfg["single_tree_lmt"].get("use_base_splits", True))),
    ]
    for varian, name, sub_cfg, use_base in dtl_specs:
        fe_kw = dict(sub_cfg["fe_kwargs"])
        if fe_kw.get("rbf_gammas") is not None:
            fe_kw["rbf_gammas"] = tuple(fe_kw["rbf_gammas"])
        t0 = time.perf_counter()
        fe = DTLFeatureEngineer(**fe_kw)
        X_tr_d = fe.fit_transform(df_tr, y_tr)
        clf = DecisionTreeC45(
            categorical_features=fe.categorical_features_,
            split_features=fe.base_feature_names_ if use_base else None,
            random_state=SEED,
            **dict(sub_cfg["model_kwargs"]),
        ).fit(X_tr_d, y_tr)
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        p_tu = clf.predict_proba(fe.transform(df_tu))[:, 1]
        p_va = clf.predict_proba(fe.transform(df_va))[:, 1]
        pred_s = time.perf_counter() - t1
        record_model("scratch", varian, name, p_tu, p_va, clf.get_n_nodes(), clf.get_n_leaves(), clf.get_depth(), fit_s, pred_s)

    metrik_df = pd.DataFrame(metric_rows)
    cost_df = pd.DataFrame(cost_rows)
    pred_df = pd.concat(pred_frames, ignore_index=True)
    metrik_df.to_csv(OUT_DIR / "metrik.csv", index=False)
    cost_df.to_csv(OUT_DIR / "cost_sensitive.csv", index=False)
    pred_df.to_csv(OUT_DIR / "prediksi_validasi.csv", index=False)

    print("[1] TABEL PERBANDINGAN METRIK PADA SPLIT RESMI TIM (60/20/20, seed=42)")
    disp_cols = [
        "model", "roc_auc_tune", "roc_auc", "accuracy", "precision", "recall", "f1",
        "n_nodes", "n_leaves", "depth", "fit_time_s", "predict_time_s",
    ]
    print(metrik_df[disp_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n[2] EVALUASI COST-SENSITIVE (biaya = 2*FN + FP, threshold dari tune -> eval di val)")
    cost_cols = ["model", "skenario", "threshold", "TN", "FP", "FN", "TP", "biaya", "precision", "recall", "f1"]
    print(cost_df[cost_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    roc_path, cm_path = OUT_DIR / "roc_comparison.png", OUT_DIR / "confusion_matrix.png"
    plot_roc_comparison([(name, val_probas[name]) for name in metrik_df["model"]], y_va, roc_path)
    plot_confusion_matrices(
        [
            ("sklearn DT (tuned)", val_probas["sklearn DT (entropy, ccp_alpha=0.003)"]),
            ("Pure C4.5 + HS", val_probas["DecisionTreeC45 (Pure C4.5 + HS)"]),
            ("Single-Tree LMT + NCA L1", val_probas["DecisionTreeC45 (Single-Tree LMT + NCA L1)"]),
        ],
        y_va, cm_path,
    )

    full_pure = DecisionTreeC45.load(OUT_DIR / "model_dtl_pure.npz")
    full_lmt = DecisionTreeC45.load(OUT_DIR / "model_dtl_lmt.npz")
    plot_specs = [
        (full_pure, 7, "tree_pure_top7.png", "Pure C4.5 + Hierarchical Shrinkage (Full Train) | top_n=7"),
        (full_pure, 15, "tree_pure_top15.png", "Pure C4.5 + Hierarchical Shrinkage (Full Train) | top_n=15"),
        (full_lmt, 7, "tree_lmt_top7.png", "Single-Tree LMT + NCA L1 (Full Train) | top_n=7"),
        (full_lmt, 15, "tree_lmt_top15.png", "Single-Tree LMT + NCA L1 (Full Train) | top_n=15"),
    ]
    tree_paths = [m.plot_tree(top_n=n, save_path=OUT_DIR / fname, title=ttl) for m, n, fname, ttl in plot_specs]

    print("\n[3] TOP-7 ATURAN PERCABANGAN POHON (FULL TRAIN)")
    for lbl, mdl in (("Pure C4.5 + Hierarchical Shrinkage", full_pure), ("Single-Tree LMT + NCA L1", full_lmt)):
        print(f"  -- {lbl} (nodes={mdl.get_n_nodes()}, leaves={mdl.get_n_leaves()}, depth={mdl.get_depth()}):")
        for rule in mdl.export_rules(top_n=7):
            print(f"    {rule}")

    print("\n[4] VERIFIKASI ARTEFAK VISUALISASI & CSV")
    all_outputs = [*tree_paths, roc_path, cm_path, OUT_DIR / "metrik.csv", OUT_DIR / "cost_sensitive.csv", OUT_DIR / "prediksi_validasi.csv"]
    for p in all_outputs:
        assert p.is_file() and p.stat().st_size > 0, f"File hilang atau kosong: {p}"
        print(f"  OK {str(p.relative_to(ROOT)):48s} | {p.stat().st_size:9,d} bytes")


if __name__ == "__main__":
    main()
