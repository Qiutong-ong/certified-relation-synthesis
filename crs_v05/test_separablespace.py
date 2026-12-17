import unittest
import numpy as np
from . import AbstractRelationSpace,AccuracyLawSpace
from .synth import Model,value
from .separablespace import factor,moment_scores,cross_form_templates

class TestSeparableSpace(unittest.TestCase):
    def setUp(self): self.rng=np.random.default_rng(551)
    def library(self,cross=False):
        lib=AbstractRelationSpace()
        for k,(i,j) in enumerate(((0,1),(2,3))):
            x=self.rng.uniform(-2,2,(100,4)); den=('+',1.,('^',j,2.))
            node=('/',('sin',i),den) if cross else ('/',i,den)
            if cross and k: node=('*',('/',1.,den),('sin',i))
            self.assertTrue(lib.remember(str(k),Model([node],np.ones(1),0.,0.),x,value(node,x),max_error=1e-12))
        return lib
    def test_factor_only_separable(self):
        a,b=('port',0),('port',1)
        self.assertIsNotNone(factor(('/',('sin',a),('+',1.,('^',b,2.)))))
        self.assertIsNone(factor(('sin',('*',a,b))))
        self.assertIsNone(factor(('/',a,('+',a,b))))
    def test_moment_equivalence(self):
        a=self.rng.normal(size=(300,24)); b=self.rng.normal(size=(300,19)); y=a[:,3]*b[:,11]+.01*self.rng.normal(size=300)
        x=moment_scores(a,b,y); z=moment_scores(a,b,y,reference=True)
        np.testing.assert_allclose(x,z,rtol=1e-10,atol=1e-10); self.assertEqual(np.unravel_index(x.argmax(),x.shape),(3,11))
    def test_bad_and_near_constant(self):
        a=self.rng.normal(size=(128,4)); b=self.rng.normal(size=(128,3)); y=self.rng.normal(size=128)
        a[:,0]=1+1e-9*a[:,0]; b[:,0]=1.; a[0,1]=np.inf; b[:,2]=0.
        x=moment_scores(a,b,y); z=moment_scores(a,b,y,reference=True)
        np.testing.assert_allclose(x,z,rtol=1e-9,atol=1e-10); self.assertTrue(np.isneginf(x[1]).all()); self.assertTrue(np.isneginf(x[:,2]).all())
    def test_cross_form_evidence(self):
        lib=self.library(True); self.assertEqual(lib.templates,()); t=cross_form_templates(lib)
        self.assertEqual(len(t),1); self.assertEqual(t[0].sources,('0','1'))
        self.assertIsNotNone(factor(t[0].template))
    def test_rebinding_and_label_isolation(self):
        lib=self.library(True); space=AccuracyLawSpace([str(i) for i in range(12)])
        x=self.rng.uniform(-2,2,(400,12)); y=.5+2*np.sin(x[:,8])/(1+x[:,11]**2)
        a=lib.propose_separable(space,x[:160],y[:160],x[160:240],y[160:240]); b=lib.propose_separable(space,x[:160],y[:160],x[160:240],-y[160:240],reference_rank=True)
        self.assertEqual(a.route,'separable'); self.assertEqual(a.model.nodes,b.model.nodes); np.testing.assert_array_equal(a.model.weights,b.model.weights)
        np.testing.assert_allclose(a.model.predict(x[240:]),y[240:],atol=1e-12)
    def test_composite_and_budget(self):
        lib=self.library(); space=AccuracyLawSpace([str(i) for i in range(8)]); x=self.rng.uniform(-2,2,(400,8)); node=('*',0,1)
        self.assertTrue(space.remember(Model([node],np.ones(1),0.,0.),x[:50],value(node,x[:50]),max_error=1e-12))
        y=x[:,0]*x[:,1]/(1+x[:,7]**2); args=(x[50:180],y[50:180],x[180:260],y[180:260]); before=space.nodes
        a=lib.propose_separable(space,*args); self.assertEqual(a.route,'separable'); np.testing.assert_allclose(a.model.predict(x[260:]),y[260:],atol=1e-12); self.assertEqual(space.nodes,before)
        b=lib.propose_separable(space,*args,pair_budget=1); self.assertEqual(b.route,'fallback'); self.assertEqual(b.pairs,0)
    def test_negative_control(self):
        lib=self.library(); space=AccuracyLawSpace([str(i) for i in range(8)]); x=self.rng.uniform(-2,2,(300,8)); y=x[:,0]+x[:,1]*2
        args=(x[:120],y[:120],x[120:180],y[120:180]); a=lib.propose_separable(space,*args); b=lib.propose(space,*args)
        self.assertEqual(a.route,'fallback'); np.testing.assert_array_equal(a.model.predict(x[180:]),b.model.predict(x[180:]))
