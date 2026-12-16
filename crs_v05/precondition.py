"""Search a rescaled grammar and export the winning expression in raw units."""

import numpy as np

from .synth import Model, cost, solve


def _raw_node(node, affine):
    if isinstance(node, int):
        return affine[node]
    if isinstance(node, float):
        return node
    return (node[0], *(_raw_node(arg, affine) for arg in node[1:]))


def solve_preconditioned(X, y, V, v):
    """Compare raw and rescaled symbolic searches on the supplied validation set.

    The returned Model uses only the existing operators and the original input
    units. Export is rescored to account for floating-point reassociation.
    """
    raw = solve(X, y, V, v, mode="symbolic_guarded")
    x = np.asarray(X, dtype=float)
    validation = np.asarray(V, dtype=float)
    center = np.median(x, axis=0)
    spread = np.quantile(x, 0.75, axis=0) - np.quantile(x, 0.25, axis=0)
    spread = np.where(spread > 0, spread, np.maximum(x.std(0), 1e-12))
    with np.errstate(all="ignore"):
        fit = (x - center) / spread
        hold = (validation - center) / spread
    if not np.isfinite(fit).all() or not np.isfinite(hold).all():
        return raw
    alt = solve(fit, y, hold, v, mode="symbolic_guarded")
    affine = [
        ("/", ("-", j, float(m)), float(s))
        for j, (m, s) in enumerate(zip(center, spread, strict=True))
    ]
    nodes = [_raw_node(node, affine) for node in alt.nodes]
    exported = Model(nodes, alt.weights, alt.bias, alt.validation)
    err_raw = raw.predict(validation) - v
    err_new = exported.predict(validation) - v
    if not np.isfinite(err_new).all():
        return raw
    scale = max(float(np.std(y)), 1e-15)
    improvement = (err_raw / scale) ** 2 - (err_new / scale) ** 2
    # Charge for switching grammar only if the replacement carries more nodes.
    extra = sum(cost(n) + 2 for n in nodes) > sum(cost(n) + 2 for n in raw.nodes)
    safety = improvement.std(ddof=1) / np.sqrt(len(improvement)) if extra else 0.0
    if improvement.mean() > safety:
        exported.validation = float(np.sqrt(np.mean((err_new / scale) ** 2)))
        return exported
    return raw


def solve_residual(X, y, V, v):
    """Extend an incumbent law with corrections that transfer between train folds."""
    from .synth import Search, value

    with np.errstate(all="ignore"):
        search = Search(X, y, V, v, refinement=True, guarded=True)
        incumbent = search.find()
        if incumbent.validation < 1e-9:
            return incumbent
        if not search.val:
            search.seeds()
        if not search.val or search.n < 16:
            return incumbent
        features = np.asarray(search.val)[:, : search.n]
        centered = features - features.mean(axis=1, keepdims=True)
        nodes = list(incumbent.nodes)
        keep = np.array([node not in nodes for node in search.nodes])
        target = search.y - search.y.mean()
        folds = (slice(0, None, 2), slice(1, None, 2))
        for _ in range(8):
            if nodes:
                design = np.stack(
                    [value(n, search.X)[: search.n] for n in nodes], axis=1
                )
                design -= design.mean(axis=0)
                q, singular, _ = np.linalg.svd(design, full_matrices=False)
                q = q[:, singular > singular[0] * 1e-11]
                remaining = centered - (centered @ q) @ q.T
                residual = target - q @ (q.T @ target)
            else:
                remaining, residual = centered, target
            norm_sq = np.sum(remaining**2, axis=1)
            # Learn a slope on each half, then evaluate its residual reduction
            # on the opposite half. Both transfers must reduce training loss.
            dots = [remaining[:, f] @ residual[f] for f in folds]
            energy = [np.sum(remaining[:, f] ** 2, axis=1) for f in folds]
            slopes = [
                d / np.maximum(e, 1e-16) for d, e in zip(dots, energy, strict=True)
            ]
            gain = np.minimum(
                2 * slopes[0] * dots[1] - slopes[0] ** 2 * energy[1],
                2 * slopes[1] * dots[0] - slopes[1] ** 2 * energy[0],
            )
            eligible = (
                keep
                & (norm_sq >= 1e-9 * np.sum(centered**2, axis=1))
                & np.isfinite(gain)
            )
            gain[~eligible] = -np.inf
            best = int(np.argmax(gain))
            if gain[best] <= 0:
                break
            keep[best] = False
            nodes.append(search.nodes[best])
            search.pick(nodes, np.stack([value(n, search.X) for n in nodes]))
        return search.best[1]
