"""
Evaluasi gabungan model klasifikasi phishing (C4.5, Logistic Regression, KNN, Naive Bayes)
pada split validasi akhir yang sama (urutan val_ids identik).

Isi modul:
- compute_metrics / comparison_table : metrik ROC AUC, accuracy, precision, recall, F1, confusion matrix, biaya.
- mcnemar_test   : uji beda keputusan dua model pada threshold 0.5.
  Ref: Q. McNemar (1947), Psychometrika 12(2); T. G. Dietterich (1998), Neural Computation 10(7).
- delong_test    : uji beda ROC AUC dua model berpasangan (metrik utama Kaggle).
  Ref: E. R. DeLong, D. M. DeLong, D. L. Clarke-Pearson (1988), Biometrics 44(3);
       X. Sun & W. Xu (2014), "Fast implementation of DeLong's algorithm", IEEE Signal Processing Letters 21(11).
- plot_*         : diagram untuk notebook/laporan (ROC + PR, batang metrik, confusion matrix, kalibrasi,
                   dan ringkasan uji signifikansi). Setiap fungsi mengembalikan objek Figure.
"""
from itertools import combinations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.stats import binom, chi2, norm
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)

WARNA = ["#2b6cb0", "#c05621", "#2f855a", "#9b2c2c", "#6b46c1", "#718096"]


# ============================================================ metrik
def compute_metrics(y_true, p_phishing, threshold=0.5, cost_fn=2.0, cost_fp=1.0):
    """Metrik klasifikasi dari probabilitas kelas phishing (kelas 1)."""
    y_true = np.asarray(y_true).astype(int)
    p = np.asarray(p_phishing, dtype=float)
    y_pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y_true, p),
        "pr_auc": average_precision_score(y_true, p),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "biaya": float(cost_fn * fn + cost_fp * fp),
    }


def comparison_table(y_true, proba_dict, threshold=0.5):
    """proba_dict: {"nama model": p_phishing validasi} -> DataFrame diurutkan menurut ROC AUC."""
    rows = [{"model": name, **compute_metrics(y_true, p, threshold)} for name, p in proba_dict.items()]
    return pd.DataFrame(rows).set_index("model").sort_values("roc_auc", ascending=False)


# ============================================================ uji signifikansi
def mcnemar_test(y_true, p_a, p_b, threshold=0.5):
    """
    b = A benar & B salah, c = A salah & B benar. H0: tingkat kesalahan kedua model sama.
    b + c < 25 -> uji eksak binomial; selain itu chi-square dengan koreksi kontinuitas.
    """
    y_true = np.asarray(y_true).astype(int)
    benar_a = (np.asarray(p_a) >= threshold).astype(int) == y_true
    benar_b = (np.asarray(p_b) >= threshold).astype(int) == y_true
    b = int(np.sum(benar_a & ~benar_b))
    c = int(np.sum(~benar_a & benar_b))
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "statistik": 0.0, "p_value": 1.0, "metode": "-"}
    if n < 25:
        return {"b": b, "c": c, "statistik": float(min(b, c)),
                "p_value": float(min(1.0, 2 * binom.cdf(min(b, c), n, 0.5))), "metode": "eksak"}
    stat = (abs(b - c) - 1) ** 2 / n
    return {"b": b, "c": c, "statistik": float(stat), "p_value": float(chi2.sf(stat, df=1)), "metode": "chi2"}


def _midrank(x):
    """Peringkat tengah (rata-rata untuk nilai kembar), 1-based."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    ranks_sorted = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks_sorted[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    ranks = np.empty(n)
    ranks[order] = ranks_sorted
    return ranks


def delong_test(y_true, p_a, p_b):
    """
    Uji DeLong berpasangan untuk selisih ROC AUC (implementasi cepat Sun & Xu, 2014).
    Return: auc_a, auc_b, selisih, CI 95%, statistik z, p-value dua sisi.
    """
    y_true = np.asarray(y_true).astype(int)
    pos, neg = y_true == 1, y_true == 0
    m, n = pos.sum(), neg.sum()
    preds = np.vstack([np.asarray(p_a, dtype=float), np.asarray(p_b, dtype=float)])
    aucs, v01, v10 = [], [], []
    for p in preds:
        tx, ty, tz = _midrank(p[pos]), _midrank(p[neg]), _midrank(np.r_[p[pos], p[neg]])
        aucs.append((tz[:m].sum() - m * (m + 1) / 2) / (m * n))
        v01.append((tz[:m] - tx) / n)            # komponen struktural untuk sampel positif
        v10.append(1.0 - (tz[m:] - ty) / m)      # komponen struktural untuk sampel negatif
    s = np.cov(np.vstack(v01)) / m + np.cov(np.vstack(v10)) / n
    diff = aucs[0] - aucs[1]
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    se = np.sqrt(max(var, 1e-18))
    z = diff / se
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "selisih_auc": float(diff),
            "ci_low": float(diff - 1.96 * se), "ci_high": float(diff + 1.96 * se),
            "z": float(z), "p_value": float(2 * norm.sf(abs(z)))}


def significance_table(y_true, proba_dict, alpha=0.05, threshold=0.5):
    """McNemar + DeLong untuk setiap pasangan model."""
    rows = []
    for a, b in combinations(proba_dict, 2):
        mc = mcnemar_test(y_true, proba_dict[a], proba_dict[b], threshold)
        dl = delong_test(y_true, proba_dict[a], proba_dict[b])
        rows.append({
            "model_A": a, "model_B": b,
            "A_benar_B_salah": mc["b"], "A_salah_B_benar": mc["c"], "mcnemar_p": mc["p_value"],
            "selisih_auc(A-B)": dl["selisih_auc"], "ci95_low": dl["ci_low"], "ci95_high": dl["ci_high"],
            "delong_p": dl["p_value"],
            "beda_akurasi_signifikan": mc["p_value"] < alpha, "beda_auc_signifikan": dl["p_value"] < alpha,
        })
    return pd.DataFrame(rows)


# ============================================================ diagram
def _warna(names):
    """Warna tetap per model (berdasarkan urutan abjad) agar konsisten di semua diagram."""
    return {name: WARNA[i % len(WARNA)] for i, name in enumerate(sorted(names))}


def plot_roc_pr(y_true, proba_dict, title="Kurva ROC dan Precision-Recall (validasi akhir)"):
    """Panel kiri: ROC + zoom pojok kiri atas. Panel kanan: Precision-Recall."""
    warna = _warna(proba_dict)
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5.6), layout="constrained")
    inset = ax_roc.inset_axes([0.36, 0.36, 0.60, 0.50])
    for name, p in proba_dict.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        auc = roc_auc_score(y_true, p)
        ax_roc.plot(fpr, tpr, color=warna[name], lw=1.8, label=f"{name} (AUC={auc:.4f})")
        inset.plot(fpr, tpr, color=warna[name], lw=1.6)
        prec, rec, _ = precision_recall_curve(y_true, p)
        ax_pr.plot(rec, prec, color=warna[name], lw=1.8, label=f"{name} (AP={average_precision_score(y_true, p):.4f})")
    ax_roc.plot([0, 1], [0, 1], ":", color="gray", lw=1)
    inset.set_xlim(0, 0.15)
    inset.set_ylim(0.80, 1.0)
    inset.set_title("Zoom FPR ≤ 0.15", fontsize=9)
    inset.tick_params(labelsize=8)
    inset.grid(alpha=0.3)
    ax_roc.set(xlabel="False Positive Rate", ylabel="True Positive Rate (Recall)", title="ROC")
    ax_roc.legend(loc="lower right", fontsize=8.5)
    base = np.mean(np.asarray(y_true) == 1)
    ax_pr.axhline(base, ls=":", color="gray", lw=1, label=f"Acak (={base:.2f})")
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall", ylim=(0.45, 1.01))
    ax_pr.legend(loc="lower left", fontsize=8.5)
    for ax in (ax_roc, ax_pr):
        ax.grid(alpha=0.3)
    fig.suptitle(title, fontsize=13)
    return fig


def plot_metric_bars(table, metrics=("roc_auc", "accuracy", "precision", "recall", "f1"),
                     title="Perbandingan metrik model (threshold 0.5, validasi akhir)"):
    """Diagram batang berkelompok: setiap kelompok = metrik, setiap batang = model."""
    names = list(table.index)
    warna = _warna(names)
    x = np.arange(len(metrics))
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(12, 5.2), layout="constrained")
    for i, name in enumerate(names):
        vals = [table.loc[name, m] for m in metrics]
        bars = ax.bar(x + (i - (len(names) - 1) / 2) * width, vals, width, color=warna[name], label=name)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=7.5, rotation=90)
    lo = max(0.0, min(table[list(metrics)].min()) - 0.04)
    ax.set_ylim(lo, 1.02)
    ax.set_xticks(x, ["ROC AUC", "Accuracy", "Precision", "Recall", "F1"][:len(metrics)] if
                  tuple(metrics) == ("roc_auc", "accuracy", "precision", "recall", "f1") else metrics)
    ax.set_ylabel("Skor")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(names), fontsize=9, frameon=False)
    return fig


def plot_confusion_matrices(y_true, proba_dict, threshold=0.5, title="Confusion matrix (threshold 0.5)"):
    n = len(proba_dict)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.8), layout="constrained", squeeze=False)
    for ax, (name, p) in zip(axes[0], proba_dict.items()):
        cm = confusion_matrix(y_true, (np.asarray(p) >= threshold).astype(int), labels=[0, 1])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum() / 2)
        labels = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{labels[i][j]}\n{cm[i, j]}", ha="center", va="center", fontsize=11,
                        color="white" if cm[i, j] > cm.sum() / 4 else "black")
        ax.set_xticks([0, 1], ["Sah", "Phishing"])
        ax.set_yticks([0, 1], ["Sah", "Phishing"])
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        ax.set_title(f"{name}\nbiaya 2·FN+FP = {2 * cm[1, 0] + cm[0, 1]}", fontsize=10)
    fig.suptitle(title, fontsize=12)
    return fig


def plot_calibration(y_true, proba_dict, n_bins=10, title="Diagram kalibrasi (reliability) pada validasi akhir"):
    """Rata-rata probabilitas prediksi vs proporsi phishing aktual per bin KUANTIL
    (setiap bin berisi jumlah sampel yang sama sehingga proporsinya stabil)."""
    y_true = np.asarray(y_true)
    warna = _warna(proba_dict)
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(7, 7.2), height_ratios=(3, 1), sharex=True, layout="constrained")
    for name, p in proba_dict.items():
        p = np.asarray(p, dtype=float)
        order = np.argsort(p, kind="mergesort")
        groups = np.array_split(order, n_bins)
        mean_p = np.array([p[g].mean() for g in groups])
        frac = np.array([y_true[g].mean() for g in groups])
        brier = np.mean((p - y_true) ** 2)
        ax.plot(mean_p, frac, "o-", color=warna[name], lw=1.6, ms=4, label=f"{name} (Brier={brier:.4f})")
        axh.hist(p, bins=np.linspace(0, 1, 21), histtype="step", color=warna[name], lw=1.4)
    ax.plot([0, 1], [0, 1], ":", color="gray", lw=1, label="Kalibrasi sempurna")
    ax.set(ylabel="Proporsi phishing aktual", title=title + f"\n({n_bins} bin kuantil, ±{len(y_true) // n_bins} sampel per bin)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.3)
    axh.set(xlabel="Probabilitas phishing yang diprediksi", ylabel="Jumlah")
    axh.set_yscale("log")
    axh.grid(alpha=0.3)
    return fig


def plot_significance(y_true, proba_dict, sig_table, alpha=0.05,
                      title="Uji signifikansi berpasangan (validasi akhir)"):
    """Kiri: heatmap p-value McNemar. Kanan: forest plot selisih AUC (DeLong) terhadap model terbaik."""
    names = list(proba_dict)
    k = len(names)
    pmat = np.full((k, k), np.nan)
    for _, r in sig_table.iterrows():
        i, j = names.index(r["model_A"]), names.index(r["model_B"])
        pmat[i, j] = pmat[j, i] = r["mcnemar_p"]
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained", width_ratios=(1, 1.25))
    shown = np.where(np.isnan(pmat), 1.0, pmat)
    axl.imshow(-np.log10(np.clip(shown, 1e-12, 1)), cmap="Oranges", vmin=0, vmax=6)
    for i in range(k):
        for j in range(k):
            txt = "–" if i == j else (f"{pmat[i, j]:.1e}" if pmat[i, j] < 1e-3 else f"{pmat[i, j]:.3f}")
            bold = i != j and pmat[i, j] < alpha
            gelap = i != j and -np.log10(max(shown[i, j], 1e-12)) > 3.5
            axl.text(j, i, txt + (" *" if bold else ""), ha="center", va="center", fontsize=9,
                     fontweight="bold" if bold else "normal", color="white" if gelap else "black")
    short = [n.split(" (")[0] for n in names]
    axl.set_xticks(range(k), short, rotation=20, ha="right")
    axl.set_yticks(range(k), short)
    axl.set_title(f"p-value McNemar (* = signifikan, α={alpha})", fontsize=11)

    aucs = {n: roc_auc_score(y_true, p) for n, p in proba_dict.items()}
    best = max(aucs, key=aucs.get)
    others = [n for n in names if n != best]
    for row, other in enumerate(others):
        d = delong_test(y_true, proba_dict[best], proba_dict[other])
        sig = d["p_value"] < alpha
        axr.errorbar(d["selisih_auc"], row, xerr=[[d["selisih_auc"] - d["ci_low"]], [d["ci_high"] - d["selisih_auc"]]],
                     fmt="o", color="#9b2c2c" if sig else "#4a5568", capsize=4, lw=1.6)
        axr.text(d["ci_high"] + 0.0006, row, f"p={d['p_value']:.2g}" + (" *" if sig else ""), va="center", fontsize=9)
    axr.axvline(0, color="gray", ls=":", lw=1)
    axr.set_yticks(range(len(others)), [f"{best.split(' (')[0]} − {o.split(' (')[0]}" for o in others])
    axr.invert_yaxis()
    axr.set_xlabel("Selisih ROC AUC (CI 95%, DeLong)")
    axr.set_title(f"Selisih AUC terhadap model terbaik: {best.split(' (')[0]}", fontsize=11)
    axr.grid(axis="x", alpha=0.3)
    xmax = max(axr.get_xlim()[1], 0.005)
    axr.set_xlim(min(axr.get_xlim()[0], -0.002), xmax + 0.006)
    fig.suptitle(title, fontsize=13)
    return fig
