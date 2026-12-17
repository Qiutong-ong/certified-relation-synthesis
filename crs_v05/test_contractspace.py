import unittest
import numpy as np
from .accuracyspace import AccuracyLawSpace, _paths, _dictionary, _rank, CONFIGS
from .contractspace import contracted_paths, _state, _candidates

class TestContractSpace(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(771); self.x=r.normal(size=(150,12)); x=self.x
        self.y=x[:,1]*x[:,2]+x[:,3]**2+.25*r.normal(size=len(x)); self.space=AccuracyLawSpace([str(i) for i in range(12)])
    def check_paths(self,x,y,space):
        args=space,x[:100],y[:100],x[100:]; a,_=_paths(*args); b,m=contracted_paths(*args)
        for c in CONFIGS:
            np.testing.assert_allclose(a[c],b[c],rtol=2e-8,atol=2e-8)
            np.testing.assert_allclose(m[c].predict(x[100:]),b[c],rtol=2e-8,atol=2e-8)
    def test_all_paths(self): self.check_paths(self.x,self.y,self.space)
    def test_score_equivalence(self):
        x=self.x[:100]; v=self.x[100:]; y=self.y[:100]
        nodes,_,a,_=_dictionary(self.space,x,v); new,_,s,*_=_candidates(self.space,x,v,_state(x,y,v),block_size=7)
        self.assertEqual(nodes,new); np.testing.assert_allclose(_rank(x,a,y),s,rtol=1e-10,atol=1e-10)
    def test_constant_and_discrete(self):
        x=np.round(self.x); x[:,0]=1; x[:,1]=x[:,2]; self.check_paths(x,self.y,self.space)
    def test_large_offset(self): self.check_paths(self.x*1e-2+10000,self.y,self.space)
    def test_history_duplicate(self):
        from .continual import _key
        x=self.x[:100]; v=self.x[100:]; y=self.y[:100]; nodes,*_=_dictionary(self.space,x,v)
        # Public admission can filter duplicates, so use fixture state directly.
        self.space._nodes=[nodes[0],nodes[-1],('sin',3),('log',4)]
        self.check_paths(self.x,self.y,self.space)
    def test_near_tie_fallback(self):
        x=self.x.copy(); x[:,2:]=x[:,[0]]; self.check_paths(x,self.y,self.space)
    def test_full_fold_equivalence(self):
        args=self.x[:100],self.y[:100],self.x[100:],self.y[100:]
        a=self.space.propose_accuracy(*args,reference=True); b=self.space.propose_accuracy(*args)
        self.assertEqual(a.config,b.config); np.testing.assert_allclose(a.fold_sse,b.fold_sse,rtol=1e-9,atol=1e-9)
        np.testing.assert_allclose(a.model.predict(self.x),b.model.predict(self.x),rtol=1e-9,atol=1e-9)
