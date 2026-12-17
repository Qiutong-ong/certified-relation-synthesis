"""Budgeted relation geometry selection with a remaining validation-merit bound.

The bound is mathematical in exact arithmetic; numerical comparisons use a
conservative margin, not a formal floating-point certificate. No test labels.
"""
from dataclasses import dataclass
import numpy as np
from .relationir import _TaskGeometry
from .metricspace import paths, MetricModel, MetricResult, PENALTIES
from .placedkernel import placed_paths, PlacedModel, PLACED
from .conditionedkernel import conditioned_paths, ConditionedModel

@dataclass
class AdaptiveGeometryResult:
    result: MetricResult
    merit: float
    upper_bound: float
    evaluations: int
    full_evaluations: int
    pruned: int
    tolerance: float
    refit_failed: bool = False
    @property
    def model(self): return self.result.model


def _score(c,q,penalty):
    w=np.clip(c.sum(0)/(q.sum(0)+max(penalty,1e-30)),0.,1.)
    gain=2*c*w-q*w*w
    merit=gain.sum(0)+.5*np.minimum(0.,gain.min(0))-penalty*w*w
    merit[~np.isfinite(merit)|((gain>0).sum(0)<max(2,(len(c)+1)//2))]=-np.inf
    return merit,w


def _bound(c,q,penalty,remaining):
    # Each unseen fold can improve at most its anchor residual energy.
    # Maximize the observed quadratic over a common weight in [0,1].
    C=c.sum(0); Q=q.sum(0)+penalty
    w=np.clip(np.divide(C,Q,out=np.zeros_like(C),where=Q>0),0.,1.)
    return 2*C*w-Q*w*w+remaining


def propose_adaptive_geometry(space,X,y,*,seed=431,groups=None,chronological=False,use_history=True,relative_tolerance=0.,prune=True):
    """Select ONE conservative geometry across metric/placed/conditioned.

    `relative_tolerance` permits an additive shortfall in the fixed OOF merit
    (fraction of anchor OOF residual energy), not a bound on test error.
    `prune=False` exhaustively replays the identical candidate selection.
    PositionModel uses a different admission objective and is not included.
    Merit is the max of the admission threshold and the selected OOF score;
    bounds refer to selection before full-data refitting. A failed refit is
    explicitly marked and returns the anchor, not a certified fitted model.
    """
    if not np.isfinite(relative_tolerance) or not 0<=relative_tolerance<=1:raise ValueError('relative_tolerance')
    X=np.asarray(X,float);y=np.asarray(y,float)
    task=_TaskGeometry(space,X,y,dict(seed=seed,groups=groups,chronological=chronological,use_history=use_history))
    tr=task.trace;anchor=task.anchor
    raw,j=tr['raw'],tr['selected'];R=[p[:,raw]+anchor.weight*(p[:,j]-p[:,raw]) for p in tr['predictions']]
    residual=[v-b for v,b in zip(tr['labels'],R)];energy=np.array([v@v for v in residual]);total=float(energy.sum())
    penalty=4.*sum(v@v for v in residual)/sum(map(len,residual))
    threshold=.002*np.sum((y-y.mean())**2);tol=float(relative_tolerance*total)
    specs=[('metric',task.gs)]
    if tr['laws']:specs += [(kind,PLACED) for kind in ('placed','conditioned')]
    n=len(residual);full=n*sum(len(gs) for _,gs in specs);count=0;pruned=0;best=float(threshold);winner=None;upper=best
    # Strongest residual-energy folds first, but sum in original fold order.
    order=np.argsort(-energy,kind='stable');margin=1e-10*max(1.,total,abs(best))
    for kind,gs in specs:
        c=np.zeros((n,len(gs)*len(PENALTIES)));q=np.zeros_like(c);seen=np.zeros(n,bool);skipped=False
        for step,i in enumerate(order):
            if prune and (step>=max(1,n//2) or (step==0 and total+margin<best+tol)):
                unseen=float(energy[~seen].sum());b=_bound(c,q,penalty,unseen)
                # Positive gain at a positive weight requires c > 0.
                # A small roundoff margin prevents near-zero sign pruning.
                possible=(c> -margin).sum(0) # unseen zeros already count as possible
                b=np.where(possible>=max(2,(n+1)//2),b,-np.inf)
                bound=float(b.max())
                # NaNs/+inf cannot justify pruning. Strict comparison protects ties.
                if np.isfinite(c).all() and np.isfinite(q).all() and bound+margin<best+tol:
                    upper=max(upper,bound+margin);pruned+=1;skipped=True;break
            try:
                f=task.folds[i]
                if kind=='metric':M=f.evaluate(paths,gs)
                elif kind=='placed':M=f.evaluate(placed_paths,gs)
                else:M=f.evaluate(conditioned_paths,geoms=gs)
                count+=len(gs)
                D=M-R[i][:,None];c[i]=D.T@residual[i];q[i]=np.sum(D*D,0);seen[i]=True
            except (FloatingPointError,np.linalg.LinAlgError):
                # Reject failed group, retaining previously valid candidates.
                skipped=True;break
        if skipped:continue
        merit,w=_score(c,q,penalty);k=int(np.argmax(merit))
        if merit[k]>best:
            best=float(merit[k]);g,j=divmod(k,len(PENALTIES));winner=(kind,gs[g],j,float(w[k]))
    refit_failed=False
    if winner is None:result=MetricResult(anchor.model,'anchor',0.,(),anchor)
    else:
        kind,g,k,w=winner
        try:
            state=task.refit(kind,g);cls={'metric':MetricModel,'placed':PlacedModel,'conditioned':ConditionedModel}[kind]
            result=MetricResult(cls(anchor.model,state,k,w),kind,w,(*g,PENALTIES[k]),anchor)
        except (FloatingPointError,np.linalg.LinAlgError):
            refit_failed=True
            result=MetricResult(anchor.model,'anchor',0.,(),anchor)
    return AdaptiveGeometryResult(result,best,max(best,upper),count,full,pruned,tol,refit_failed)
