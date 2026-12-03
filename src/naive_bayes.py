"""
Naive Bayes (hibrida) from scratch.

    P(c | x1..xn)  ∝  P(c) * Π_i P(xi | c)          (asumsi naive: fitur independen bersyarat kelas)
    log P(c | x)   =  log P(c) + Σ_i log P(xi | c) + konstanta

- Fitur DISKRIT (nilai unik <= max_discrete_values): P(xi = v | c) dari frekuensi + Laplace smoothing.
- Fitur KONTINU: P(xi | c) Gaussian dengan mean & varians per kelas.
- Missing value (NaN): fitur tsb dilewati untuk sampel itu (setara memarginalkan fitur).

Referensi: N. U. Maulidevi, "Bayes Net", IF3170 Inteligensi Artifisial, ITB.
"""
import pickle
import numpy as np


class NaiveBayes:
    def __init__(self, alpha=1.0, var_smoothing=1e-9, max_discrete_values=20):
        self.alpha = alpha
        self.var_smoothing = var_smoothing
        self.max_discrete_values = max_discrete_values

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_classes, n_features = len(self.classes_), X.shape[1]

        # 1) Pisahkan fitur diskrit dan kontinu berdasarkan jumlah nilai unik
        is_discrete = [len(np.unique(X[~np.isnan(X[:, j]), j])) <= self.max_discrete_values
                       for j in range(n_features)]
        self.discrete_ = np.where(is_discrete)[0]
        self.continuous_ = np.where(~np.array(is_discrete))[0]

        # 2) Prior: log P(c)
        self.log_prior_ = np.log([np.mean(y == c) for c in self.classes_])

        # 3) Fitur kontinu: mean & varians per kelas (NaN diabaikan)
        Xc = X[:, self.continuous_]
        eps = self.var_smoothing * np.nanvar(Xc, axis=0).max() if len(self.continuous_) else 0.0
        self.mean_ = np.array([np.nanmean(Xc[y == c], axis=0) for c in self.classes_])
        self.var_ = np.array([np.nanvar(Xc[y == c], axis=0) for c in self.classes_]) + eps

        # 4) Fitur diskrit: tabel log P(v | c) dengan Laplace smoothing
        #    (k + 1) -> satu slot cadangan untuk nilai yang tidak muncul saat training
        self.tables_, self.unseen_ = {}, {}
        for j in self.discrete_:
            col = X[:, j]
            values = np.unique(col[~np.isnan(col)])
            k = len(values)
            table = {v: np.zeros(n_classes) for v in values}
            unseen = np.zeros(n_classes)
            for ci, c in enumerate(self.classes_):
                col_c = col[(y == c) & ~np.isnan(col)]
                denom = len(col_c) + self.alpha * (k + 1)
                for v in values:
                    table[v][ci] = np.log((np.sum(col_c == v) + self.alpha) / denom)
                unseen[ci] = np.log(self.alpha / denom)
            self.tables_[j], self.unseen_[j] = table, unseen
        return self

    def _joint_log_likelihood(self, X):
        X = np.asarray(X, dtype=float)
        jll = np.tile(self.log_prior_, (X.shape[0], 1))

        # Kontribusi Gaussian: log N(x | mean, var); NaN -> dilewati oleh nansum
        Xc = X[:, self.continuous_]
        for ci in range(len(self.classes_)):
            m, v = self.mean_[ci], self.var_[ci]
            jll[:, ci] += np.nansum(-0.5 * np.log(2 * np.pi * v) - (Xc - m) ** 2 / (2 * v), axis=1)

        # Kontribusi diskrit: lookup tabel; NaN -> dilewati
        for j in self.discrete_:
            table, unseen = self.tables_[j], self.unseen_[j]
            for i, v in enumerate(X[:, j]):
                if not np.isnan(v):
                    jll[i] += table.get(v, unseen)
        return jll

    def predict_proba(self, X):
        jll = self._joint_log_likelihood(X)
        jll -= jll.max(axis=1, keepdims=True)      # log-sum-exp agar tidak underflow/overflow
        p = np.exp(jll)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)

    # ---------------- Bonus: gambar graf Naive Bayes (kelas -> fitur) ----------------
    def plot_graph(self, X, y, feature_names, top_n=15, save_path=None):
        """Node kelas menunjuk ke top-N fitur; tebal panah = mutual information dengan target."""
        import matplotlib.pyplot as plt
        import networkx as nx
        from sklearn.feature_selection import mutual_info_classif

        mi = mutual_info_classif(np.nan_to_num(np.asarray(X, dtype=float)), y, random_state=42)
        idx = np.argsort(mi)[::-1][:top_n]
        G = nx.DiGraph()
        pos = {"target": (0, 0)}
        for k, i in enumerate(idx):
            G.add_edge("target", feature_names[i])
            a = 2 * np.pi * k / len(idx)
            pos[feature_names[i]] = (np.cos(a), np.sin(a))

        fig, ax = plt.subplots(figsize=(9, 9))
        nx.draw_networkx_edges(G, pos, ax=ax, width=[1 + 6 * mi[i] / mi[idx].max() for i in idx],
                               edge_color="#7a8ca5", arrowsize=14, node_size=2600)
        nx.draw_networkx_nodes(G, pos, nodelist=["target"], node_color="#d9534f", node_size=3000, ax=ax)
        nx.draw_networkx_nodes(G, pos, nodelist=[feature_names[i] for i in idx],
                               node_color="#5b9bd5", node_size=2600, ax=ax)
        nx.draw_networkx_labels(G, pos, font_size=11, ax=ax,
                                bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1))
        ax.set_title(f"Struktur Naive Bayes: target -> top-{top_n} fitur\n(tebal panah = mutual information)", fontsize=13)
        ax.margins(0.12)
        ax.axis("off")
        if save_path:
            fig.tight_layout()
            fig.savefig(save_path, dpi=150)
        return fig


# Alias agar kode lama yang memakai nama NaiveBayesScratch tetap berjalan
NaiveBayesScratch = NaiveBayes
