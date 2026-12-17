"""SECA.32: task-scoped relation geometry execution.

One task, one anchor and one bank of fold predictions. The family API reuses
only identical mathematical work; each family's admission and final fitting objective are
unchanged. No cross-task or global cache. Results have independent model state.
"""
from copy import deepcopy
import numpy as np
from .invariantspace import propose_conditional
from .metricspace import GEOMETRIES, paths, propose_metric, standard
from .geometryexec import paired_parts
from .placedkernel import placed_paths, propose_placed
from .conditionedkernel import conditioned_paths, propose_conditioned
from .positiongeometry import propose_position

class _FoldGeometry:
    """Fold-local standardized coordinates and Gram/distance sufficient data."""
    def __init__(self,args):
        self.args=args
        X,A,_,V,W,laws=args
        self.standardized=(standard(X,V),standard(A,W))
        x,v=self.standardized[0][:2];a,w=self.standardized[1][:2]
        raw,vr=paired_parts(x,v)
        law,vl=paired_parts(a,w) if laws else (None,None)
        self.shared=(raw,law,vr,vl)
    def evaluate(self,fn,*args,**kwargs):
        return fn(*self.args,*args,shared=self.shared,_standardized=self.standardized,**kwargs)

class _TaskGeometry:
    def __init__(self,space,X,y,options):
        self.trace={}
        self.anchor=propose_conditional(space,X,y,observation_split=True,_trace=self.trace,**options)
        A=self.trace['design'];laws=self.trace['laws']
        self.gs=GEOMETRIES if laws else GEOMETRIES[:2]
        self.folds=[_FoldGeometry((X[t],A[t],y[t],X[h],A[h],laws)) for t,h in self.trace['folds']]
        self._metric=None
        self._fit_states={}
        self._fit_args=(X,A,y,X[:0],A[:0],laws)
    def metric(self):
        if self._metric is None:self._metric=[f.evaluate(paths,self.gs) for f in self.folds]
        return self._metric
    def placed(self,localized):
        return [np.column_stack((m,f.evaluate(placed_paths,localized=localized))) for m,f in zip(self.metric(),self.folds)]
    def conditioned(self,learned):
        return [np.column_stack((m,f.evaluate(conditioned_paths,learned=learned))) for m,f in zip(self.metric(),self.folds)]

    def refit(self,kind,g,*,localized=True,learned=True):
        """One final fit per identical mathematical configuration, task scoped."""
        key=(kind,g,localized,learned)
        if key not in self._fit_states:
            if kind=='metric':result=paths(*self._fit_args,(g,),fit=True)
            elif kind=='placed':result=placed_paths(*self._fit_args,(g,),fit=True,localized=localized)
            elif kind=='conditioned':result=conditioned_paths(*self._fit_args,geoms=(g,),fit=True,learned=learned)
            else:raise ValueError('unknown refit kind')
            self._fit_states[key]=result[1][0]
        return self._fit_states[key]

_METHODS={'metric':propose_metric,'placed':propose_placed,'conditioned':propose_conditioned,'position':propose_position}

def propose_geometry_family(space,X,y,*,methods=('metric','placed','conditioned','position'),seed=431,groups=None,chronological=False,use_history=True):
    """Return separately admitted geometry models for one labelled task.

    Identical options and training folds are shared. No test data are used.
    Does not select the best family on held-out test labels. Individual methods
    remain available; use them when only one family is needed. Results are
    independent mutable objects, as with separate invocations.
    """
    methods=tuple(methods)
    if not methods or len(set(methods))!=len(methods) or any(m not in _METHODS for m in methods):raise ValueError('invalid geometry methods')
    X=np.asarray(X,float);y=np.asarray(y,float)
    kw=dict(seed=seed,groups=groups,chronological=chronological,use_history=use_history)
    if len(methods)==1:return {methods[0]:_METHODS[methods[0]](space,X,y,**kw)}
    task=_TaskGeometry(space,X,y,kw)
    # Deepcopy per result to prevent mutable anchor state aliasing across models.
    return {m:deepcopy(_METHODS[m](space,X,y,_prepared=task,**kw)) for m in methods}


def _same(a,b):
    """Bitwise equality of supported state, never approximate model matching.

    Check on each invocation: independently mutable model objects may have
    changed since training. Unknown objects are deliberately not shared.
    """
    if type(a) is not type(b):return False
    if type(a) is np.ndarray:
        if a.dtype!=b.dtype or a.shape!=b.shape or a.dtype.hasobject:return False
        if a.dtype.kind in 'fiub' and a.itemsize in (1,2,4,8):
            bits=np.dtype('u'+str(a.itemsize))
            return np.array_equal(a.view(bits),b.view(bits))
        return a.tobytes()==b.tobytes()
    if type(a) in (tuple,list):return len(a)==len(b) and all(_same(x,y) for x,y in zip(a,b))
    if type(a) is float:return np.float64(a).tobytes()==np.float64(b).tobytes()
    if isinstance(a,np.generic) and not a.dtype.hasobject:return a.tobytes()==b.tobytes()
    if type(a) in (int,bool,str,type(None)):return a==b
    return False


def _anchor_equal(a,b):
    from .synth import Model
    from .domainmodel import DomainGuardedModel
    if type(a) is not type(b) or type(a) not in (Model,DomainGuardedModel):return False
    # Dynamic attributes (including overridden predict) disable sharing.
    fields={'nodes','weights','bias','validation'}
    if type(a) is DomainGuardedModel:fields.add('fallback')
    if set(vars(a))!=fields or set(vars(b))!=fields:return False
    if not all(_same(getattr(a,k),getattr(b,k)) for k in ('nodes','weights','bias')):return False
    return type(a) is Model or _anchor_equal(a.fallback,b.fallback)


def predict_geometry_family(results,X,*,share_query=False):
    """Predict a family on the same query batch, sharing identical execution.

    Supports independently mutable results from propose_geometry_family.
    Reuse is call-local and exact-state checked (including signed zeros).
    No persistent cache, no label use, and each output owns its own array.
    Unknown/custom models use their original predict method.
    `share_query=True` additionally reuses query geometry across distinct
    kernel families. It is optional because state checks may cost more than
    recomputing small or already identical queries.
    """
    from .metricspace import MetricModel,parts,kernel
    from .placedkernel import PlacedModel,placed_kernel
    from .conditionedkernel import ConditionedModel,port_bank,overlap
    from .positiongeometry import PositionModel,local_weight
    from .geometryexec import law_values,linear
    from .synth import Model
    from .domainmodel import DomainGuardedModel
    X=np.asarray(X,float)
    anchors=[];geometries=[]
    # Share query/train geometry even when kernel family or regularization differs.
    # Only enable for multiple built-in states with matching mathematical inputs.
    raw_cache=[];law_cache=[];eligible=[]
    for result in (results.values() if share_query else ()):
        model=result.model
        if type(model) is PositionModel and set(vars(model))=={'metric','ref','ref_law','c','q','prior_weight','indices'} and model.indices is not None:
            model=model.metric
        if ((type(model) is MetricModel and set(vars(model))=={'anchor','state','index','weight'}) or
            (type(model) is PlacedModel and set(vars(model))=={'anchor','state','index','weight','localized'}) or
            (type(model) is ConditionedModel and set(vars(model))=={'anchor','state','index','weight'})):
            eligible.append((type(model),model.state))
    shared=share_query and len(eligible)>1 and any(t is not eligible[0][0] or not _same(st[:8],eligible[0][1][:8]) for t,st in eligible[1:])
    def raw_for(state):
        x,_,m,s,*_=state
        key=(x,m,s)
        if shared:
            for old,value in raw_cache:
                if _same(old,key):return value
        value=parts((X-m)/s,x)
        if shared and sum(_same((st[0],st[2],st[3]),key) for _,st in eligible)>1:raw_cache.append((key,value))
        return value
    def law_for(state,need_distance=False):
        _,a,_,_,am,ass,laws,*_=state
        key=(a,am,ass,laws)
        if shared:
            for old,value in law_cache:
                if _same(old,key):
                    if need_distance and value[2] is None:
                        value[2]=parts(value[0],a)
                    return value
        w=(law_values(X,laws)-am)/ass
        result=[w,linear(w,a) if not need_distance else None,parts(w,a) if need_distance else None]
        if result[1] is None:result[1]=result[2][0]
        if shared and sum(_same((st[1],st[4],st[5],st[6]),key) for _,st in eligible)>1:law_cache.append((key,result))
        return result
    # Retain large query matrices only for states that will actually be reused.
    metric_models=[];position_models=[]
    for result in results.values():
        m=result.model
        if type(m) is MetricModel:metric_models.append(m)
        elif type(m) is PositionModel and m.indices is not None and type(m.metric) is MetricModel:
            metric_models.append(m.metric);position_models.append(m.metric)
    def base_for(model):
        for previous,base in anchors:
            if _anchor_equal(previous,model):return base
        base=model.predict(X);anchors.append((model,base));return base
    def metric_for(model,need_distance=False):
        for previous,index,state in geometries:
            if index==model.index and _same(previous,model.state) and (not need_distance or state[0] is not None):return state
        x,a,m,s,am,ass,laws,g,c,b,coef,ym=model.state
        if X.ndim!=2 or X.shape[1]!=len(m):raise ValueError('schema')
        law=(law_for(model.state,True)[2] if shared else parts((law_values(X,laws)-am)/ass,a)) if g[0] else None
        raw=raw_for(model.state) if shared else parts((X-m)/s,x)
        T=kernel(raw,law,g);T=T-T.mean(1)[:,None]-c[None,:]+b
        state=(raw,law,ym+T@coef[:,model.index])
        if any(other is not model and other.index==model.index and _same(other.state,model.state) for other in metric_models):
            keep=any(other is not model and other.index==model.index and _same(other.state,model.state) for other in position_models)
            geometries.append((model.state,model.index,state if keep else (None,None,state[2])))
        return state
    def metric_supported(m):
        return type(m) is MetricModel and set(vars(m))=={'anchor','state','index','weight'}
    out={}
    for name,result in results.items():
        m=result.model
        with np.errstate(all='ignore'):
            if metric_supported(m):
                base=base_for(m.anchor);_,_,pred=metric_for(m)
                value=base+m.weight*(pred-base);value=np.where(np.isfinite(value),value,base)
            elif (type(m) is PositionModel and set(vars(m))=={'metric','ref','ref_law','c','q','prior_weight','indices'}
                  and metric_supported(m.metric) and m.indices is not None):
                base=base_for(m.metric.anchor);raw,law,pred=metric_for(m.metric,need_distance=True)
                g=m.metric.state[7];laws=m.metric.state[6]
                D=raw[1][:,m.indices].copy()
                if g[0] and laws:D+=g[0]*law[1][:,m.indices]
                ok=np.isfinite(D).all(1)&np.isfinite(pred);w=np.zeros(len(X))
                if ok.any():w[ok]=local_weight(D[ok],m.c,m.q,global_weight=m.prior_weight)[:,0]
                value=base+w*(pred-base);value=np.where(np.isfinite(value),value,base)
            elif type(m) is PlacedModel and set(vars(m))=={'anchor','state','index','weight','localized'}:
                if not shared:value=m.predict(X,_base=base_for(m.anchor))
                else:
                    base=base_for(m.anchor);x,a,mean,s,am,ass,laws,g,c,b,coef,ym=m.state
                    if X.ndim!=2 or X.shape[1]!=len(mean):raise ValueError('schema')
                    w,h,_=law_for(m.state);T=placed_kernel(raw_for(m.state),(h,None),w,a,g[1],m.localized)
                    T=T-T.mean(1)[:,None]-c[None,:]+b
                    pred=ym+T@coef[:,m.index];value=base+m.weight*(pred-base);value=np.where(np.isfinite(value),value,base)
            elif type(m) is ConditionedModel and set(vars(m))=={'anchor','state','index','weight'}:
                if not shared:value=m.predict(X,_base=base_for(m.anchor))
                else:
                    base=base_for(m.anchor);x,a,mean,s,am,ass,laws,g,c,b,coef,ym,weights,G=m.state
                    if X.ndim!=2 or X.shape[1]!=len(mean):raise ValueError('schema')
                    w,h,_=law_for(m.state);l,d=raw_for(m.state);r=l+np.exp(-d/g[1])
                    T=r+h+(1.+r)*overlap(port_bank(w),G,weights);T=T-T.mean(1)[:,None]-c[None,:]+b
                    pred=ym+T@coef[:,m.index];value=base+m.weight*(pred-base);value=np.where(np.isfinite(value),value,base)
            elif type(m) in (Model,DomainGuardedModel):value=base_for(m)
            else:value=m.predict(X)
        out[name]=np.array(value,copy=True)
    return out
