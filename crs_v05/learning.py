"""Small-data structural adaptation on the same explicit expression space.

The learner controls effective dimension through a single spectral fit, and
compares a few nested degrees of freedom on separate validation rows. Its
selection is empirical, not a distribution-free or algebraic certificate.
"""
import numpy as np
from .synth import Model, cost


def adapt_linear(s):
    """An inexpensive regularized alternative, including low sample counts.

    Use training-only normalization; one SVD defines all candidate learners.
    A paired validation margin is required to adopt a new representation.
    The original candidate remains available at no extra prediction cost.
    """
    if s.best[1].validation < 1e-9:
        return
    X = s.X[:s.n]
    scale = X.std(0)
    ids = np.flatnonzero(np.isfinite(scale) & (scale > 1e-12))
    if not len(ids):
        return
    means = X[:, ids].mean(0)
    z = (s.X[:, ids] - means) / scale[ids]
    if not np.isfinite(z).all():
        return
    U, D, Vt = np.linalg.svd(z[:s.n], full_matrices=False)
    target = U.T @ (s.y - s.y.mean())
    best = s.best[1]
    baseline = (best.predict(s.X[s.n:]) - s.v) ** 2 / s.scale**2
    # The fixed scale grid is shared across sample sizes and features.
    # Degrees of freedom can contract even when the ambient dimension grows.
    for lam in (0., .001, .01, .1, 1.):
        gain = np.divide(D, D*D + s.n*lam, out=np.zeros_like(D),
                         where=D > max(D[0]*1e-11, 1e-15))
        w = (Vt.T @ (gain*target)) / scale[ids]
        bias = float(s.y.mean() - w @ means)
        m = Model([int(i) for i in ids], w, bias, 0.)
        loss = ((m.predict(s.X[s.n:])-s.v)/s.scale)**2
        if not np.isfinite(loss).all():
            continue
        diff = baseline - loss
        # One-standard-error paired guard is descriptive, not a hypothesis test.
        # Use the original incumbent as the comparison throughout this search.
        if diff.mean() <= max(0.02*baseline.mean(), diff.std(ddof=1)/np.sqrt(len(diff))):
            continue
        e = float(np.sqrt(loss.mean()))
        if e < s.best[1].validation:
            m.validation=e
            size=sum(map(cost,m.nodes))+2*len(m.nodes)
            s.best=((round(e,10),size,e),m)
