"""Residual obligation calculus (ROC): typed claims, budget and transport.

This is a policy/claim interface, not a proof checker for arbitrary user claims.
Only trusted producers may construct executable numeric/statistical claims.
"""
from dataclasses import dataclass
from enum import Enum
from math import isfinite, inf, nextafter


class Evidence(str, Enum):
    EXACT = 'exact'
    BOUNDED = 'bounded'
    STATISTICAL = 'statistical'
    EMPIRICAL = 'empirical'


def up(x):
    return nextafter(x, inf) if x else 0.0


@dataclass(frozen=True)
class Obligation:
    """Bound on a named discrepancy, conditional on the declared scope/assumptions.

    Statistical failure is a union-bound budget, not a probability inferred from
    empirical improvement. scope is a caller-defined immutable experiment/domain ID.
    """
    reference: str
    metric: str
    scope: str
    kind: Evidence
    bound: float
    failure: float = 0.0
    assumptions: tuple[str, ...] = ()

    def __post_init__(self):
        if (not all(isinstance(s,str) and s for s in (self.reference,self.metric,self.scope))
                or not isinstance(self.kind,Evidence) or not isfinite(self.bound)
                or self.bound < 0 or not isfinite(self.failure) or not 0 <= self.failure <= 1
                or not isinstance(self.assumptions,tuple)
                or any(not isinstance(s,str) or not s for s in self.assumptions)):
            raise ValueError('invalid obligation')
        if self.kind == Evidence.EXACT and (self.bound or self.failure):
            raise ValueError('exact claim requires zero budgets')
        if self.kind == Evidence.BOUNDED and self.failure:
            raise ValueError('deterministic bound requires zero failure')
        if self.kind == Evidence.STATISTICAL and (not self.failure or not self.assumptions):
            raise ValueError('statistical claim requires explicit assumptions and failure budget')

    def permits(self, *, reference, metric, scope, tolerance, failure=0.0, accepted_assumptions=()):
        if not isfinite(tolerance) or tolerance < 0 or not isfinite(failure) or not 0 <= failure < 1:
            raise ValueError('invalid budget')
        return (self.kind != Evidence.EMPIRICAL and self.reference == reference
                and self.metric == metric and self.scope == scope
                and set(self.assumptions) <= set(accepted_assumptions)
                and self.bound <= tolerance and self.failure <= failure)

    def transport(self, *, scope, radius, sensitivity, accepted_assumptions=()):
        """Transfer deterministic residual bound if an external proof supplies
        Lipschitz sensitivity of the residual (not merely of the reference).
        Caller must establish that the new scope lies within radius of old scope.
        """
        if self.kind not in (Evidence.EXACT,Evidence.BOUNDED):
            raise ValueError('only deterministic residuals can be transported here')
        if (not set(self.assumptions) <= set(accepted_assumptions) or
                not all(isfinite(x) and x >= 0 for x in (radius,sensitivity))):
            raise ValueError('unproved transport conditions')
        product = radius*sensitivity
        extra = 0.0 if radius == 0 or sensitivity == 0 else nextafter(product,inf)
        bound = up(self.bound + extra)
        return Obligation(self.reference,self.metric,scope,Evidence.BOUNDED,bound,0.,
                          tuple(sorted(set(self.assumptions)|{'residual Lipschitz and scope-distance proof'})))


def compose(terms, *, reference, metric, scope, gains, proof):
    """Propagate residuals to a common output. Each gain is a *proved* sensitivity.
    No independence assumed. Caller must supply the named propagation proof and
    check that term scopes/metrics match it; no automatic conversion of claims.
    """
    terms, gains = tuple(terms), tuple(gains)
    if (not terms or len(terms)!=len(gains) or not isinstance(proof,str) or not proof
            or any(t.scope != scope or t.metric != metric for t in terms)
            or any(not isfinite(g) or g < 0 for g in gains)):
        raise ValueError('incompatible composition')
    bound, failure = 0.,0.
    for t,g in zip(terms,gains):
        p = 0. if t.bound == 0 or g == 0 else nextafter(t.bound*g,inf)
        bound = up(bound+p)
        failure = min(1.,up(failure+t.failure))
    kind = (Evidence.EMPIRICAL if any(t.kind==Evidence.EMPIRICAL for t in terms)
            else Evidence.STATISTICAL if failure else Evidence.BOUNDED if bound else Evidence.EXACT)
    assumptions = tuple(sorted({proof}|{a for t in terms for a in t.assumptions}))
    return Obligation(reference,metric,scope,kind,bound,failure,assumptions)


def audit_fixed_policy(p, g, y, thresholds, *, model_id, population_id, alpha=.05):
    """Adapt the existing fixed-policy binomial audit without upgrading its type.

    The caller must establish pre-freezing, independence and deployment population.
    A failed or empty group receives upper=1. This is not per-example correctness.
    """
    from hashlib import sha256
    import json
    from .risk import certify, inputs
    import numpy as np
    if not isinstance(model_id,str) or not model_id or not isinstance(population_id,str) or not population_id:
        raise ValueError('model and population identifiers required')
    upper,_=certify(p,g,y,thresholds,limit=0.,alpha=alpha)
    e,group=inputs(p,g,y)
    counts={int(k):int(((group==k)&(e<=t)).sum()) for k,t in thresholds.items()}
    ref=sha256(json.dumps([model_id,sorted((int(k),float(t)) for k,t in thresholds.items())],separators=(',',':')).encode()).hexdigest()
    claim=Obligation(ref,'max_group_conditional_error',population_id,Evidence.STATISTICAL,
                     max(upper.values()),float(alpha),
                     ('fixed model and thresholds before independent audit',
                      'iid representative audit within groups; same deployment population',
                      'nominal Clopper-Pearson confidence; scipy beta quantile accuracy'))
    return claim,upper,counts
