"""Transfer an offset only when its sign and predictive gain persist across blocks."""

from dataclasses import replace
import numpy as np


def offset(y, prediction, blocks=6):
    y = np.asarray(y, float)
    p = np.asarray(prediction, float)
    if (
        y.ndim != 1
        or p.shape != y.shape
        or not np.isfinite(y).all()
        or not np.isfinite(p).all()
        or blocks < 3
        or len(y) < 8 * blocks
    ):
        raise ValueError(
            "Provide aligned, finite calibration rows with >=8 observations per block"
        )
    r = y - p
    parts = np.array_split(r, blocks)
    gains = []
    for group in parts:
        shift = (r.sum() - group.sum()) / (len(r) - len(group))
        gains.append(2 * group.mean() * shift - shift**2)
    if np.mean(np.array(gains) > 0) < 0.8 or np.mean(gains) <= 0.02 * np.mean(r * r):
        return 0.0
    return float(r.mean())


def calibrate(model, X, y, blocks=6):
    """Return an independent model. Use separate calibration and final test rows."""
    shift = offset(y, model.predict(X), blocks)
    return replace(
        model,
        weights=model.weights.copy(),
        nodes=list(model.nodes),
        bias=model.bias + shift,
        validation=float("nan"),
    )
