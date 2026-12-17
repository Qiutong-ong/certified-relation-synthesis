"""SECA.16: regressions found by independent dev7 review."""
import unittest
from itertools import combinations
import numpy as np
from . import AbstractRelationSpace, RelationSpace, LawSpace, AccuracyLawSpace, Model
from .abstractspace import Abstraction, generalize, match, _arity
from .continual import _key
from .synth import cost, value, solve
from .bank import check_node


def exhaustive_templates(lib):
    terms=[(task,n) for task,(_,ns) in lib._records.items() for n in ns]
    candidates={}
    for (i,a),(j,b) in combinations(terms,2):
        if i!=j:
            t=generalize(a,b)
            if t is not None: candidates.setdefault(_key(t),t)
    result=[]
    for t in candidates.values():
        sources=set(); bindings=set()
        for task,n in terms:
            bind=match(t,n)
            if bind is not None:
                sources.add(task); bindings.add(tuple(_key(b) for b in bind))
        if len(sources)>=2:
            result.append(Abstraction(t,tuple(sorted(sources)),_arity(t),len(bindings)))
    result.sort(key=lambda t:(-len(t.sources),-t.distinct_bindings,-cost(t.template),t.arity,repr(t.template)))
    return tuple(result[:lib.template_capacity])

class AuditTests(unittest.TestCase):
    def test_nan_assessment_cannot_admit(self):
        x=np.arange(12.).reshape(6,2); y=np.array([1e200,-1e200]*3)
        m=Model([('sin',0)],np.array([1e200]),0.,0.)
        for cls in (RelationSpace,LawSpace,AccuracyLawSpace):
            s=cls(['a','b']); self.assertFalse(s.remember(m,x,y,max_error=1e-8));self.assertEqual(s.nodes,())
        l=AbstractRelationSpace(); self.assertFalse(l.remember('bad',m,x,y,max_error=1e-8));self.assertEqual(l.templates,())
    def test_nonfinite_residual_cannot_admit(self):
        x=np.arange(12.).reshape(6,2); y=x[:,0]; m=Model([('sin',0)],np.array([1e200]),0.,0.)
        s=LawSpace(['a','b']); self.assertFalse(s.remember(m,x,y,max_error=1.));self.assertEqual(s.laws,())
    def test_bad_weight_shape_rejected(self):
        x=np.arange(12.).reshape(6,2);m=Model([('sin',0)],np.ones((1,1)),0.,0.)
        for s in (RelationSpace(['a','b']),LawSpace(['a','b'])):
            with self.assertRaises(ValueError): s.remember(m,x,x[:,0],max_error=1.)
        with self.assertRaises(ValueError): AbstractRelationSpace().remember('bad',m,x,x[:,0],max_error=1.)
    def test_solver_fails_explicitly_at_unsupported_scale(self):
        x=np.arange(24.).reshape(12,2); y=np.array([1e200,-1e200]*6)
        with self.assertRaisesRegex(ValueError,'floating-point scale'): solve(x[:8],y[:8],x[8:],y[8:])
        with self.assertRaisesRegex(ValueError,'floating-point scale'): solve(x[:8],x[:8,0],x[8:],y[8:])
    def test_invalid_operator(self):
        with self.assertRaises(ValueError): check_node([['sin'],0],2)
    def test_dedup_preserves_evidence_and_order(self):
        rng=np.random.default_rng(1615)
        pool=[('sin',('*',i,j)) for i in range(4) for j in range(4) if i!=j]+[('cos',('-',i,j)) for i in range(4) for j in range(4) if i!=j]+[('/',i,('+',1.,('^',i,2.))) for i in range(4)]
        for k in range(30):
            lib=AbstractRelationSpace(source_capacity=32,template_capacity=32)
            for i in range(1+k%15):
                ns=tuple(pool[j] for j in rng.choice(len(pool),size=4,replace=False));lib._records[str(i)]=(4,ns)
            self.assertEqual(lib.templates,exhaustive_templates(lib))
    def test_eviction_invalidates_template_cache(self):
        lib=AbstractRelationSpace(source_capacity=2);rng=np.random.default_rng(12);x=rng.uniform(-2,2,(80,4))
        for i,n in enumerate([('sin',('*',0,1)),('sin',('*',2,3)),('cos',('-',0,1))]):
            m=Model([n],np.ones(1),0.,0.);self.assertTrue(lib.remember(str(i),m,x,value(n,x),max_error=1e-12));self.assertEqual(lib.templates,exhaustive_templates(lib))
