import unittest
import numpy as np
from .adaptivegeometry import propose_adaptive_geometry,_bound,_score
from . import SplitLawSpace
from .synth import Model

class TestAdaptiveGeometry(unittest.TestCase):
    def test_bounds(self):
        rng=np.random.default_rng(441)
        for _ in range(100):
            r=rng.normal(size=(4,11));d=rng.normal(size=(4,11,5));c=np.einsum('fnk,fn->fk',d,r);q=(d*d).sum(1);p=.3
            m,_=_score(c,q,p)
            for k in range(5):
                b=_bound(c[:k],q[:k],p,float((r[k:]**2).sum()))
                self.assertTrue(np.all(m<=b+1e-10))
    def test_pruning_and_tolerance(self):
        rng=np.random.default_rng(56);x=rng.normal(size=(100,6));y=np.sin(x[:,0])+x[:,1]*x[:,2];s=SplitLawSpace(list('abcdef'))
        s.remember(Model([('*',1,2)],np.array([1.]),0.,0.),x[:20],x[:20,1]*x[:20,2],max_error=.01)
        for kw in ({},{'use_history':False},{'chronological':True},{'groups':np.repeat(np.arange(15),4)}):
            a=propose_adaptive_geometry(s,x[20:80],y[20:80],prune=False,**kw)
            b=propose_adaptive_geometry(s,x[20:80],y[20:80],**kw)
            self.assertEqual((a.result.route,a.result.config,a.result.weight),(b.result.route,b.result.config,b.result.weight))
            np.testing.assert_array_equal(a.model.predict(x[80:]),b.model.predict(x[80:]))
            c=propose_adaptive_geometry(s,x[20:80],y[20:80],relative_tolerance=.1,**kw)
            self.assertLessEqual(a.merit-c.merit,c.tolerance+1e-8)
            self.assertGreaterEqual(c.upper_bound+1e-8,a.merit)
    def test_zero_residual(self):
        rng=np.random.default_rng(2);x=rng.normal(size=(50,5));s=SplitLawSpace(list('abcde'));y=np.ones(50)
        # Constant response is permitted by upstream only if it can fit.
        with self.assertRaises(ValueError):propose_adaptive_geometry(s,x,y,relative_tolerance=-1)
