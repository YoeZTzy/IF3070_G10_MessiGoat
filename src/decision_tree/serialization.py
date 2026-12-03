import json
from pathlib import Path

import numpy as np


def node_to_dict(node):
    data = {
        "n_samples": node.n_samples,
        "pos_weight": node.pos_weight,
        "impurity": node.impurity,
        "proba": node.proba,
        "gain_ratio": node.gain_ratio,
        "feature_idx": node.feature_idx,
        "is_numeric": node.is_numeric,
    }
    if node.feature_idx is None:
        if node.leaf_w is not None:
            data["leaf_w"] = node.leaf_w.tolist()
            data["leaf_b"] = float(node.leaf_b)
        return data
    if node.is_numeric:
        data["threshold"] = node.threshold
        data["branch_probs"] = list(node.branch_probs)
        data["left"] = node_to_dict(node.left)
        data["right"] = node_to_dict(node.right)
    else:
        data["branch_probs"] = dict(node.branch_probs)
        data["children"] = {k: node_to_dict(c) for k, c in node.children.items()}
    return data


def node_from_dict(data, node_cls):
    node = node_cls(
        n_samples=data["n_samples"],
        pos_weight=data["pos_weight"],
        impurity=data["impurity"],
        proba=data["proba"],
    )
    node.gain_ratio = float(data["gain_ratio"])
    node.feature_idx = data["feature_idx"]
    node.is_numeric = bool(data["is_numeric"])
    if node.feature_idx is None:
        if "leaf_w" in data:
            node.leaf_w = np.asarray(data["leaf_w"], dtype=np.float64)
            node.leaf_b = float(data["leaf_b"])
    elif node.is_numeric:
        node.threshold = float(data["threshold"])
        node.branch_probs = [float(p) for p in data["branch_probs"]]
        node.left = node_from_dict(data["left"], node_cls)
        node.right = node_from_dict(data["right"], node_cls)
    else:
        node.branch_probs = {str(k): float(v) for k, v in data["branch_probs"].items()}
        node.children = {str(k): node_from_dict(v, node_cls) for k, v in data["children"].items()}
    return node


def save_tree(model, path):
    if model.root_ is None:
        raise RuntimeError("Latih model sebelum menyimpannya.")
    state = {
        "n_features_in": model.n_features_in_,
        "feature_names": model.feature_names_,
        "categorical_indices": sorted(model.categorical_indices_),
        "split_indices": list(model.split_indices_),
        "cat_vocab": {str(k): v for k, v in model.cat_vocab_.items()},
        "prior": model.prior_,
        "root_weight": model._root_weight_,
        "lmt_feature_indices": list(model.lmt_feature_indices_),
        "lmt_medians": None if model.lmt_medians_ is None else model.lmt_medians_.tolist(),
        "lmt_means": None if model.lmt_means_ is None else model.lmt_means_.tolist(),
        "lmt_stds": None if model.lmt_stds_ is None else model.lmt_stds_.tolist(),
        "root": node_to_dict(model.root_),
    }
    params = {
        "max_depth": model.max_depth,
        "min_samples_split": model.min_samples_split,
        "min_samples_leaf": model.min_samples_leaf,
        "min_gain": model.min_gain,
        "ccp_alpha": model.ccp_alpha,
        "laplace_m": model.laplace_m,
        "categorical_features": model.categorical_features,
        "random_state": model.random_state,
        "criterion": model.criterion,
        "shrinkage_lambda": model.shrinkage_lambda,
        "leaf_model": model.leaf_model,
        "leaf_reg": model.leaf_reg,
        "root_reg": model.root_reg,
        "leaf_max_iter": model.leaf_max_iter,
        "split_features": model.split_features,
        "leaf_use_dual": model.leaf_use_dual,
    }
    raw_bytes = np.frombuffer(
        json.dumps({"params": params, "state": state}, sort_keys=True, separators=(",", ":")).encode("utf-8"),
        dtype=np.uint8,
    )
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as model_file:
        np.savez(model_file, payload_utf8=raw_bytes)


def load_tree(cls, node_cls, path):
    with np.load(path, allow_pickle=False) as data:
        raw_bytes = data["payload_utf8"].tobytes()
    payload = json.loads(raw_bytes.decode("utf-8"))
    model = cls(**payload["params"])
    state = payload["state"]
    model.n_features_in_ = int(state["n_features_in"])
    model.feature_names_ = state["feature_names"]
    model.categorical_indices_ = {int(i) for i in state["categorical_indices"]}
    model.split_indices_ = [
        int(i) for i in state.get("split_indices", list(range(model.n_features_in_)))
    ]
    model.cat_vocab_ = {
        int(k): {str(ck): int(cv) for ck, cv in v.items()}
        for k, v in state["cat_vocab"].items()
    }
    model.prior_ = float(state["prior"])
    model._root_weight_ = float(state["root_weight"])
    model.lmt_feature_indices_ = [int(i) for i in state.get("lmt_feature_indices", [])]
    for attr, key in (
        ("lmt_medians_", "lmt_medians"),
        ("lmt_means_", "lmt_means"),
        ("lmt_stds_", "lmt_stds"),
    ):
        val = state.get(key)
        setattr(model, attr, None if val is None else np.asarray(val, dtype=np.float64))
    model.root_ = node_from_dict(state["root"], node_cls)
    return model
