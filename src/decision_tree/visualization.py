import heapq
from pathlib import Path
import sys

import numpy as np


def _wrap_label_name(name, max_len=19):
    text = str(name)
    if len(text) <= max_len:
        return text
    lines, cur = [], ""
    for part in text.split("_"):
        cand = part if not cur else f"{cur}_{part}"
        if len(cand) <= max_len:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = part
    if cur:
        lines.append(cur)
    return "\n".join(lines[:3])


def _proba_box_color(p1):
    p = float(np.clip(p1, 0.0, 1.0))
    if p <= 0.5:
        t = p / 0.5
        return (0.76 + 0.20 * t, 0.87 + 0.09 * t, 0.98 - 0.02 * t)
    t = (p - 0.5) / 0.5
    return (0.96 + 0.03 * t, 0.96 - 0.18 * t, 0.96 - 0.26 * t)


def count_subtree_nodes(node):
    if node.is_leaf:
        return 1
    children = (node.left, node.right) if node.is_numeric else node.children.values()
    return 1 + sum(count_subtree_nodes(c) for c in children)


def resolve_display_names(model, feature_names):
    if feature_names is not None:
        names = [str(c) for c in feature_names]
        if len(names) < model.n_features_in_:
            raise ValueError("Jumlah feature_names kurang dari jumlah fitur model.")
        return names
    if model.feature_names_ is not None:
        return list(model.feature_names_)
    return [f"x{i}" for i in range(model.n_features_in_)]


def select_expanded_splits(model, top_n):
    if model.root_ is None:
        raise RuntimeError("Jalankan fit() atau load() sebelum mengekspor atau memplot pohon.")
    if top_n is not None and (not isinstance(top_n, (int, np.integer)) or int(top_n) < 1):
        raise ValueError("top_n harus None atau bilangan bulat >= 1.")

    limit = None if top_n is None else int(top_n)
    expanded_ids, ordered_splits, heap = set(), [], []
    counter = 0
    if not model.root_.is_leaf:
        heapq.heappush(heap, (0, -model.root_.n_samples, counter, model.root_))
        counter += 1

    while heap and (limit is None or len(expanded_ids) < limit):
        depth, _, _, node = heapq.heappop(heap)
        expanded_ids.add(id(node))
        ordered_splits.append((depth, node))
        children = (
            (node.left, node.right)
            if node.is_numeric
            else tuple(node.children[k] for k in sorted(node.children.keys()))
        )
        for child in children:
            if not child.is_leaf:
                heapq.heappush(heap, (depth + 1, -child.n_samples, counter, child))
                counter += 1
    return expanded_ids, ordered_splits


def export_rules(model, feature_names=None, top_n=10):
    names = resolve_display_names(model, feature_names)
    _, ordered_splits = select_expanded_splits(model, top_n)
    tag = {"gain_ratio": "gr", "entropy": "gain", "hellinger": "hd"}.get(model.criterion, "score")
    rules = []
    for idx, (depth, node) in enumerate(ordered_splits, 1):
        fname = names[node.feature_idx]
        if node.is_numeric:
            cond = f"{fname} <= {node.threshold:.4g}"
        else:
            cond = f"{fname} in {{{', '.join(sorted(node.children.keys()))}}}"
        rules.append(
            f"{idx:2d}. [D{depth}] {cond} | n={node.n_samples:.0f}, "
            f"{tag}={node.gain_ratio:.4f}, H={node.impurity:.3f}, p1={node.proba:.3f}"
        )
    return rules


def plot_tree(model, feature_names=None, top_n=10, save_path=None, title=None, figsize=None):
    names = resolve_display_names(model, feature_names)
    expanded_ids, ordered_splits = select_expanded_splits(model, top_n)
    total_splits = model.get_n_nodes() - model.get_n_leaves()
    tag = {"gain_ratio": "GR", "entropy": "IG", "hellinger": "HD"}.get(model.criterion, "score")

    def build_display(node, depth):
        if node.is_leaf:
            if model.leaf_model == "logistic" and node.leaf_w is not None:
                lbl = f"LMT Leaf\nn={node.n_samples:.0f} | p_node={node.proba:.3f}\nlogistic(d={int(node.leaf_w.size)})"
            else:
                ptag = "p_hs" if model.shrinkage_lambda > 0.0 else "p1"
                cls_lbl = "Phishing" if node.proba >= 0.5 else "Legit"
                lbl = f"Leaf ({cls_lbl})\nn={node.n_samples:.0f}\n{ptag}={node.proba:.3f}"
            return {"kind": "leaf", "label": lbl, "proba": node.proba, "depth": depth, "children": []}

        if id(node) not in expanded_ids:
            sub_cnt = count_subtree_nodes(node) - 1
            lbl = f"... (+{sub_cnt} sub-nodes)\nn={node.n_samples:.0f} | p1={node.proba:.3f}"
            return {"kind": "truncated", "label": lbl, "proba": node.proba, "depth": depth, "children": []}

        fname = _wrap_label_name(names[node.feature_idx], max_len=19)
        if node.is_numeric:
            head = f"{fname}\n<= {node.threshold:.3g}"
            ch = [
                (f"<= {node.threshold:.3g}", build_display(node.left, depth + 1)),
                (f"> {node.threshold:.3g}", build_display(node.right, depth + 1)),
            ]
        else:
            head = f"{fname} (cat)"
            ch = [(f"= {k}", build_display(node.children[k], depth + 1)) for k in sorted(node.children.keys())]
        lbl = f"{head}\nn={node.n_samples:.0f} | {tag}={node.gain_ratio:.3f}\nH={node.impurity:.2f} | p1={node.proba:.3f}"
        return {"kind": "split", "label": lbl, "proba": node.proba, "depth": depth, "children": ch}

    disp_root = build_display(model.root_, 0)
    leaf_x, max_depth_disp, y_step = [0.0], [0], 1.45

    def assign_coords(dnode):
        if dnode["depth"] > max_depth_disp[0]:
            max_depth_disp[0] = dnode["depth"]
        if not dnode["children"]:
            dnode["x"] = leaf_x[0]
            leaf_x[0] += 1.0
        else:
            for _, child in dnode["children"]:
                assign_coords(child)
            dnode["x"] = 0.5 * (dnode["children"][0][1]["x"] + dnode["children"][-1][1]["x"])
        dnode["y"] = -float(dnode["depth"]) * y_step

    assign_coords(disp_root)
    n_disp_leaves, max_d = max(1, int(leaf_x[0])), max_depth_disp[0]

    import matplotlib
    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Patch

    if figsize is None:
        figsize = (max(11.0, min(34.0, n_disp_leaves * 2.1)), max(6.0, min(20.0, (max_d + 1) * 2.35)))
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_axis_off()

    box_w, box_h = 0.88, 0.72
    fontsize = max(6.4, min(8.8, 9.6 - 0.10 * n_disp_leaves))
    edge_fs = max(6.0, fontsize - 0.6)
    has_truncated = [False]

    def draw(dnode):
        x, y = dnode["x"], dnode["y"]
        for edge_lbl, child in dnode["children"]:
            cx, cy = child["x"], child["y"]
            ax.annotate(
                "", xy=(cx, cy + box_h * 0.5), xytext=(x, y - box_h * 0.5),
                arrowprops=dict(arrowstyle="-|>", color="#4b5563", lw=1.1, shrinkA=0, shrinkB=0),
                zorder=1,
            )
            ex = 0.56 * cx + 0.44 * x
            ey = 0.56 * (cy + box_h * 0.5) + 0.44 * (y - box_h * 0.5)
            ax.text(
                ex, ey, edge_lbl, ha="center", va="center", fontsize=edge_fs, color="#1f2937",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88), zorder=3,
            )
            draw(child)

        kind = dnode["kind"]
        if kind == "truncated":
            has_truncated[0] = True
            edge_col, ls, lw = "#6b7280", "--", 1.2
        else:
            edge_col = "#1d4ed8" if dnode["proba"] < 0.5 else "#b91c1c"
            ls, lw = "-", (1.5 if kind == "leaf" else 1.2)

        ax.add_patch(FancyBboxPatch(
            (x - box_w * 0.5, y - box_h * 0.5), box_w, box_h,
            boxstyle="round,pad=0.03,rounding_size=0.08",
            facecolor=_proba_box_color(dnode["proba"]), edgecolor=edge_col,
            linestyle=ls, linewidth=lw, zorder=2,
        ))
        ax.text(x, y, dnode["label"], ha="center", va="center", fontsize=fontsize, color="#111827", zorder=4)

    draw(disp_root)
    ax.set_xlim(-0.65, n_disp_leaves - 0.35)
    ax.set_ylim(-max_d * y_step - 0.65, 0.72)

    if title is None:
        top_str = "all" if top_n is None else str(top_n)
        title = (
            f"DecisionTreeC45 (criterion={model.criterion}, leaf={model.leaf_model}) | "
            f"top_n={top_str} ({len(ordered_splits)}/{total_splits} percabangan ditampilkan)"
        )
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=12, color="#111827")

    legend_items = [
        Patch(facecolor=_proba_box_color(0.05), edgecolor="#1d4ed8", label="Legitimate (p1 rendah)"),
        Patch(facecolor=_proba_box_color(0.50), edgecolor="#6b7280", label="Campuran (p1 ~ 0.5)"),
        Patch(facecolor=_proba_box_color(0.95), edgecolor="#b91c1c", label="Phishing (p1 tinggi)"),
    ]
    if has_truncated[0]:
        legend_items.append(
            Patch(facecolor="#f3f4f6", edgecolor="#6b7280", linestyle="--", label="Cabang dipotong (di luar top_n)")
        )
    ax.legend(handles=legend_items, loc="upper right", frameon=True, fontsize=8.0)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return out
    return fig
