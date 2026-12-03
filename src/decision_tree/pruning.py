import numpy as np

# Ref: Breiman et al. (1984), Classification and Regression Trees
# Ref: Agarwal et al. (2022), Hierarchical Shrinkage


def ccp_prune(root, ccp_alpha, root_weight):
    if ccp_alpha <= 0.0 or root is None or root_weight <= 0.0:
        return

    while not root.is_leaf:
        candidates = []

        def evaluate(node):
            r_node = (node.n_samples / root_weight) * node.impurity
            if node.is_leaf:
                return 1, r_node
            children = (node.left, node.right) if node.is_numeric else node.children.values()
            n_leaves = 0
            r_sub = 0.0
            for child in children:
                c_cnt, c_r = evaluate(child)
                n_leaves += c_cnt
                r_sub += c_r
            eff_alpha = max(0.0, (r_node - r_sub) / max(1, n_leaves - 1))
            candidates.append((eff_alpha, node))
            return n_leaves, r_sub

        evaluate(root)
        if not candidates:
            break
        min_alpha = min(a for a, _ in candidates)
        if min_alpha > ccp_alpha:
            break
        for alpha, node in candidates:
            if alpha <= min_alpha + 1e-12:
                node.make_leaf()


def apply_hierarchical_shrinkage(root, shrinkage_lambda):
    # Ref: Agarwal et al. (2022), Hierarchical Shrinkage
    if shrinkage_lambda <= 0.0 or root is None:
        return

    def recurse(node, parent_hs, parent_raw, parent_w):
        p_raw = node.proba
        if parent_hs is None:
            p_hs = p_raw
        else:
            p_hs = parent_hs + (p_raw - parent_raw) / (1.0 + shrinkage_lambda / max(parent_w, 1e-12))
        node.proba = float(np.clip(p_hs, 1e-7, 1.0 - 1e-7))
        if node.is_leaf:
            return
        children = (node.left, node.right) if node.is_numeric else node.children.values()
        for child in children:
            recurse(child, p_hs, p_raw, node.n_samples)

    recurse(root, None, None, 0.0)
