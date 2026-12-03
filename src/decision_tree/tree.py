import numpy as np

from .encoding import prepare_columns
from .leaf_models import fit_lmt_models, prepare_lmt_matrix, sigmoid
from .pruning import apply_hierarchical_shrinkage, ccp_prune
from .serialization import load_tree, node_from_dict, node_to_dict, save_tree
from .splitting import (
    best_categorical_split,
    best_numeric_split,
    binary_entropy,
    route_categorical_branch,
    route_numeric_fractional,
)


class _TreeNode:
    __slots__ = (
        "n_samples", "pos_weight", "impurity", "proba", "gain_ratio",
        "feature_idx", "is_numeric", "threshold", "left", "right",
        "children", "branch_probs", "leaf_w", "leaf_b",
    )

    def __init__(self, n_samples, pos_weight, impurity, proba):
        self.n_samples = float(n_samples)
        self.pos_weight = float(pos_weight)
        self.impurity = float(impurity)
        self.proba = float(proba)
        self.gain_ratio = 0.0
        self.feature_idx = None
        self.is_numeric = True
        self.threshold = None
        self.left = self.right = None
        self.children = self.branch_probs = None
        self.leaf_w = None
        self.leaf_b = 0.0

    @property
    def is_leaf(self):
        return self.feature_idx is None

    def make_leaf(self):
        self.gain_ratio = 0.0
        self.feature_idx = self.threshold = None
        self.left = self.right = self.children = self.branch_probs = None

    def to_dict(self):
        return node_to_dict(self)

    @classmethod
    def from_dict(cls, data):
        return node_from_dict(data, cls)


# Ref: Quinlan (1993), C4.5: Programs for Machine Learning
# Ref: Breiman et al. (1984), Classification and Regression Trees
# Ref: Cieslak et al. (2012), Hellinger Distance Decision Trees
# Ref: Agarwal et al. (2022), Hierarchical Shrinkage
# Ref: Landwehr, Hall, & Frank (2005), Logistic Model Trees
class DecisionTreeC45:
    def __init__(
        self,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        min_gain=1e-7,
        ccp_alpha=0.0,
        laplace_m=0.0,
        categorical_features=None,
        random_state=42,
        criterion="gain_ratio",
        shrinkage_lambda=0.0,
        leaf_model="constant",
        leaf_reg=10.0,
        root_reg=1.0,
        leaf_max_iter=15,
        split_features=None,
        leaf_use_dual=False,
    ):
        if max_depth is not None and (not isinstance(max_depth, (int, np.integer)) or max_depth < 0):
            raise ValueError("max_depth harus None atau bilangan bulat nonnegatif.")
        for name, val, lo in (
            ("min_samples_split", min_samples_split, 2),
            ("min_samples_leaf", min_samples_leaf, 1),
            ("leaf_max_iter", leaf_max_iter, 1),
        ):
            if not isinstance(val, (int, np.integer)) or val < lo:
                raise ValueError(f"{name} harus bilangan bulat >= {lo}.")
        for name, val in (
            ("min_gain", min_gain), ("ccp_alpha", ccp_alpha), ("laplace_m", laplace_m),
            ("shrinkage_lambda", shrinkage_lambda), ("leaf_reg", leaf_reg), ("root_reg", root_reg),
        ):
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} harus nonnegatif dan berhingga.")
        if criterion not in {"gain_ratio", "entropy", "hellinger"}:
            raise ValueError("Pilih criterion: 'gain_ratio', 'entropy', atau 'hellinger'.")
        if leaf_model not in {"constant", "logistic"}:
            raise ValueError("Pilih leaf_model: 'constant' atau 'logistic'.")

        self.max_depth = None if max_depth is None else int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.min_gain = float(min_gain)
        self.ccp_alpha = float(ccp_alpha)
        self.laplace_m = float(laplace_m)
        self.categorical_features = None if categorical_features is None else list(categorical_features)
        self.random_state = int(random_state)
        self.criterion = str(criterion)
        self.shrinkage_lambda = float(shrinkage_lambda)
        self.leaf_model = str(leaf_model)
        self.leaf_reg = float(leaf_reg)
        self.root_reg = float(root_reg)
        self.leaf_max_iter = int(leaf_max_iter)
        self.split_features = None if split_features is None else list(split_features)
        self.leaf_use_dual = bool(leaf_use_dual)

        self.classes_ = np.array([0, 1], dtype=np.int64)
        self.root_ = self.feature_names_ = None
        self.n_features_in_ = 0
        self.categorical_indices_ = set()
        self.split_indices_, self.cat_vocab_ = [], {}
        self.prior_, self._root_weight_ = 0.5, 0.0
        self.lmt_feature_indices_ = []
        self.lmt_medians_ = self.lmt_means_ = self.lmt_stds_ = None

    def _node_proba(self, w1, w_tot):
        denom = w_tot + self.laplace_m
        return self.prior_ if denom <= 0.0 else (w1 + self.laplace_m * self.prior_) / denom

    def _build_tree(self, cols, y, idx, weights, depth, code_to_key):
        w_total = float(weights.sum())
        y_sub = y[idx]
        w1 = float(np.dot(weights, y_sub))
        impurity = binary_entropy(w1, w_total)
        node = _TreeNode(w_total, w1, impurity, self._node_proba(w1, w_total))

        if (
            impurity <= 1e-12
            or w_total < self.min_samples_split
            or w_total < 2.0 * self.min_samples_leaf
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return node

        candidates = []
        for feat_idx in self.split_indices_:
            if feat_idx in self.categorical_indices_:
                cand = best_categorical_split(
                    cols[feat_idx], idx, y_sub, weights, w_total, feat_idx,
                    len(code_to_key[feat_idx]), self.criterion, self.min_samples_leaf, self.min_gain,
                )
            else:
                cand = best_numeric_split(
                    cols[feat_idx], idx, y_sub, weights, w_total, feat_idx,
                    self.criterion, self.min_samples_leaf, self.min_gain,
                )
            if cand is not None:
                candidates.append(cand)

        if not candidates:
            return node

        if self.criterion == "gain_ratio":
            avg_gain = sum(c["gain"] for c in candidates) / len(candidates)
            eligible = [c for c in candidates if c["gain"] >= avg_gain - 1e-12]
            best = max(eligible, key=lambda c: (c["gain_ratio"], c["gain"], -c["feature_idx"]))
        else:
            best = max(candidates, key=lambda c: (c["gain_ratio"], -c["feature_idx"]))

        feat_idx = best["feature_idx"]
        node.feature_idx = feat_idx
        node.is_numeric = best["is_numeric"]
        node.gain_ratio = float(best["gain_ratio"])

        if best["is_numeric"]:
            thr = best["threshold"]
            p_left, p_right = best["branch_probs"]
            node.threshold = thr
            node.branch_probs = [p_left, p_right]
            l_idx, l_w, r_idx, r_w = route_numeric_fractional(
                cols[feat_idx][idx], idx, weights, thr, p_left, p_right
            )
            node.left = self._build_tree(cols, y, l_idx, l_w, depth + 1, code_to_key)
            node.right = self._build_tree(cols, y, r_idx, r_w, depth + 1, code_to_key)
        else:
            codes = cols[feat_idx][idx]
            miss_mask = codes < 0
            has_miss = bool(np.any(miss_mask))
            miss_idx = idx[miss_mask] if has_miss else None
            miss_w = weights[miss_mask] if has_miss else None
            key_list = code_to_key[feat_idx]
            node.children, node.branch_probs = {}, {}
            for code_val, p_branch in zip(best["active_codes"], best["branch_probs"]):
                key = key_list[int(code_val)]
                node.branch_probs[key] = float(p_branch)
                c_idx, c_w = route_categorical_branch(
                    codes, idx, weights, code_val, p_branch, has_miss, miss_idx, miss_w
                )
                node.children[key] = self._build_tree(cols, y, c_idx, c_w, depth + 1, code_to_key)
        return node

    def fit(self, X, y, sample_weight=None):
        cols, raw_cols, n_rows = prepare_columns(self, X, fitting=True)
        y_arr = np.asarray(y, dtype=np.float64)
        if y_arr.ndim != 1 or len(y_arr) != n_rows:
            raise ValueError("y harus berupa vektor 1D dengan panjang sama dengan X.")
        if not np.all(np.isin(np.unique(y_arr), [0.0, 1.0])):
            raise ValueError("y harus berisi label biner 0 dan 1.")

        if sample_weight is None:
            weights = np.ones(n_rows, dtype=np.float64)
        else:
            weights = np.asarray(sample_weight, dtype=np.float64)
            if weights.shape != (n_rows,) or not np.isfinite(weights).all() or np.any(weights < 0.0):
                raise ValueError("sample_weight harus nonnegatif dan panjangnya sama dengan X.")

        keep = weights > 1e-12
        idx, weights = np.flatnonzero(keep), weights[keep]
        w_root = float(weights.sum())
        if w_root <= 1e-12:
            raise ValueError("Total sample_weight harus positif.")

        self._root_weight_ = w_root
        self.prior_ = float(np.dot(weights, y_arr[idx]) / w_root)
        code_to_key = {
            fidx: [k for k, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
            for fidx, vocab in self.cat_vocab_.items()
        }

        self.root_ = self._build_tree(cols, y_arr, idx, weights, 0, code_to_key)
        ccp_prune(self.root_, self.ccp_alpha, self._root_weight_)
        apply_hierarchical_shrinkage(self.root_, self.shrinkage_lambda)

        if self.leaf_model == "logistic":
            Z = prepare_lmt_matrix(self, raw_cols, n_rows, fitting=True)
            fit_lmt_models(self, cols, Z, y_arr, idx, weights)
        else:
            self.lmt_feature_indices_ = []
            self.lmt_medians_ = self.lmt_means_ = self.lmt_stds_ = None
        return self

    def _predict_node(self, node, cols, Z, idx, weights, out_p1):
        if idx.size == 0:
            return
        if node.is_leaf:
            if Z is not None and node.leaf_w is not None:
                out_p1[idx] += weights * sigmoid(Z[idx] @ node.leaf_w + node.leaf_b)
            else:
                out_p1[idx] += weights * node.proba
            return

        feat_idx = node.feature_idx
        if node.is_numeric:
            vals = cols[feat_idx][idx]
            miss_mask = np.isnan(vals)
            has_miss = bool(np.any(miss_mask))
            known_mask = ~miss_mask
            left_mask = known_mask & (vals <= node.threshold)
            right_mask = known_mask & (vals > node.threshold)
            p_left, p_right = node.branch_probs
            for child, bmask, p_br in ((node.left, left_mask, p_left), (node.right, right_mask, p_right)):
                if has_miss and p_br > 0.0:
                    c_idx = np.concatenate((idx[bmask], idx[miss_mask]))
                    c_w = np.concatenate((weights[bmask], weights[miss_mask] * p_br))
                    self._predict_node(child, cols, Z, c_idx, c_w, out_p1)
                elif np.any(bmask):
                    self._predict_node(child, cols, Z, idx[bmask], weights[bmask], out_p1)
            return

        codes = cols[feat_idx][idx]
        vocab = self.cat_vocab_.get(feat_idx, {})
        valid_codes = {vocab[k]: k for k in node.children if k in vocab}
        matched = np.zeros(idx.size, dtype=bool)
        branch_masks = []
        for code_val, key in valid_codes.items():
            m = codes == code_val
            if np.any(m):
                matched |= m
            branch_masks.append((key, m))

        soft_mask = ~matched
        has_soft = bool(np.any(soft_mask))
        soft_idx = idx[soft_mask] if has_soft else None
        soft_w = weights[soft_mask] if has_soft else None
        for key, m in branch_masks:
            p_br = node.branch_probs.get(key, 0.0)
            if has_soft and p_br > 0.0:
                c_idx = np.concatenate((idx[m], soft_idx))
                c_w = np.concatenate((weights[m], soft_w * p_br))
                self._predict_node(node.children[key], cols, Z, c_idx, c_w, out_p1)
            elif np.any(m):
                self._predict_node(node.children[key], cols, Z, idx[m], weights[m], out_p1)

    def predict_proba(self, X):
        if self.root_ is None:
            raise RuntimeError("Jalankan fit() atau load() sebelum memprediksi.")
        cols, raw_cols, n_rows = prepare_columns(self, X, fitting=False)
        Z = (
            prepare_lmt_matrix(self, raw_cols, n_rows, fitting=False)
            if self.leaf_model == "logistic" and len(self.lmt_feature_indices_) > 0
            else None
        )
        out_p1 = np.zeros(n_rows, dtype=np.float64)
        self._predict_node(self.root_, cols, Z, np.arange(n_rows, dtype=np.int64), np.ones(n_rows), out_p1)
        out_p1 = np.clip(out_p1, 0.0, 1.0)
        return np.column_stack((1.0 - out_p1, out_p1))

    def predict(self, X, threshold=0.5):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold harus berada di antara 0 dan 1.")
        return (self.predict_proba(X)[:, 1] >= threshold).astype(np.int64)

    def get_depth(self):
        def _d(n):
            if n.is_leaf:
                return 0
            return 1 + max(_d(c) for c in ((n.left, n.right) if n.is_numeric else n.children.values()))
        return 0 if self.root_ is None else _d(self.root_)

    def get_n_nodes(self):
        def _c(n):
            if n.is_leaf:
                return 1
            return 1 + sum(_c(c) for c in ((n.left, n.right) if n.is_numeric else n.children.values()))
        return 0 if self.root_ is None else _c(self.root_)

    def get_n_leaves(self):
        def _l(n):
            if n.is_leaf:
                return 1
            return sum(_l(c) for c in ((n.left, n.right) if n.is_numeric else n.children.values()))
        return 0 if self.root_ is None else _l(self.root_)

    def export_rules(self, feature_names=None, top_n=10):
        from .visualization import export_rules as _export_rules
        return _export_rules(self, feature_names=feature_names, top_n=top_n)

    def plot_tree(self, feature_names=None, top_n=10, save_path=None, title=None, figsize=None):
        from .visualization import plot_tree as _plot_tree
        return _plot_tree(self, feature_names=feature_names, top_n=top_n, save_path=save_path, title=title, figsize=figsize)

    def save(self, path):
        save_tree(self, path)

    @classmethod
    def load(cls, path):
        return load_tree(cls, _TreeNode, path)
