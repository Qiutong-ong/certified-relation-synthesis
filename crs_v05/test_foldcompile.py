import unittest
import numpy as np
from .foldcompile import compiled_fold_sse,_reference
from .compactjoint import CONFIGS,RAW
from .domainmodel import DomainGuardedModel
from .synth import Model
from . import AccuracyLawSpace,AbstractRelationSpace

class TestFoldCompile(unittest.TestCase):
    def test_fold_equivalence(self):
        rng=np.random.default_rng(77)
        for n in (16,32,64,80,79):
            for d,k in ((1,0),(6,1),(32,12),(12,32)):
                B=rng.normal(size=(n,d));A=rng.normal(size=(n,k));y=rng.normal(size=n);folds=np.array_split(rng.permutation(n),4);conf=CONFIGS if k else CONFIGS[:len(RAW)]
                if k:A[:,0]=B[:,0];A[:,1:2]=A[:,:1]+1e-7*A[:,1:2] if k>1 else A[:,1:2]
                a=compiled_fold_sse(B,A,y,folds,conf);b=_reference(B,A,y,folds,conf);np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-10)
    def test_model_equivalence(self):
        rng=np.random.default_rng(88);x=rng.normal(size=(300,6));m=Model([('*',0,1),2],np.array([2.,.3]),0.,0.);y=m.predict(x)+.1*rng.normal(size=len(x));space=AccuracyLawSpace(list(map(str,range(6))));lib=AbstractRelationSpace();self.assertTrue(space.remember(m,x[:100],y[:100],max_error=.2))
        args=x[100:132],y[100:132],x[132:180],y[132:180];a=lib.propose_compact_joint(space,*args);b=lib.propose_compact_joint(space,*args,compiled_folds=True,guard_domains=True);self.assertEqual(a.config,b.config);np.testing.assert_array_equal(a.model.predict(x[180:]),b.model.predict(x[180:]))
    def test_invalid_domain_row_fallback_and_admission(self):
        n=('log',0);raw=Model([0],np.array([2.]),1.,0.);m=DomainGuardedModel([n],np.array([1.]),0.,0.,raw);x=np.array([[1.],[-1.],[2.],[0.]])
        np.testing.assert_allclose(m.predict(x),[0.,-1.,np.log(2),1.]);self.assertIn('finite',m.expression)
        s=AccuracyLawSpace(['a']);self.assertFalse(s.remember(m,x,m.predict(x),max_error=1.));self.assertEqual(s.laws,())
