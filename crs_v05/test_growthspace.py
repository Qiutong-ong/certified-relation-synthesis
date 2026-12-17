import unittest,tempfile
from pathlib import Path
import numpy as np
from .growthspace import GrowthLawSpace,pair_scores

class GrowthTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(4319); self.X=self.rng.normal(size=(1200,6)); self.y=3*self.X[:,0]*self.X[:,3]+.2*self.X[:,1]+self.rng.normal(size=1200)*.05
        self.a,self.b,self.c,self.d,self.e,self.f=np.array_split(np.arange(len(self.X)),6)
        self.s=GrowthLawSpace(list('abcdef'))
    def propose(self,materialize=False):
        return self.s.propose_growth(self.X[self.a],self.y[self.a],self.X[self.b],self.y[self.b],materialize=materialize)
    def test_contraction(self):
        z=self.rng.normal(size=(257,41)); r=self.rng.normal(size=len(z)); a=pair_scores(z,r);b=pair_scores(z,r,materialize=True)
        np.testing.assert_array_equal(a[0],b[0]); np.testing.assert_array_equal(a[1],b[1]); np.testing.assert_allclose(a[2],b[2],rtol=1e-10,atol=1e-12)
    def test_constant(self):
        z=np.ones((20,3)); self.assertTrue(np.isneginf(pair_scores(z,np.arange(20.))[2]).all())
    def test_recover(self):
        a=self.propose(); b=self.propose(True); self.assertEqual(a.route,'grown');self.assertEqual(a.candidate,b.candidate)
        self.assertLess(np.std(a.model.predict(self.X[self.b])-self.y[self.b]),.4)
        np.testing.assert_allclose(a.model.weights,b.model.weights)
    def test_label_isolation(self):
        a=self.propose(); b=self.s.propose_growth(self.X[self.a],self.y[self.a],self.X[self.b],-self.y[self.b]);self.assertEqual(a.candidate,b.candidate);np.testing.assert_array_equal(a.model.weights,b.model.weights)
    def test_independent_admission(self):
        a=self.propose(); r=self.s.confirm_growth(a.candidate,self.X[self.c],self.y[self.c],self.X[self.d],self.y[self.d]);self.assertTrue(r.accepted); self.assertIn(a.candidate,self.s.nodes)
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'space.json';self.s.save(p);new=GrowthLawSpace.load(p);self.assertEqual(self.s.nodes,new.nodes);self.assertEqual(self.s.laws,new.laws)
            q=new.propose_quotient(self.X[self.e],self.y[self.e],self.X[self.f],self.y[self.f]);self.assertLess(q.model.validation,.3)
    def test_reject_irrelevant(self):
        a=self.propose(); y=self.X[:,2];r=self.s.confirm_growth(a.candidate,self.X[self.c],y[self.c],self.X[self.d],y[self.d]);self.assertFalse(r.accepted); self.assertEqual(self.s.nodes,())
    def test_small_data(self):
        a=self.s.propose_growth(self.X[:20],self.y[:20],self.X[20:30],self.y[20:30]);self.assertEqual(a.route,'base');self.assertEqual(a.screened_pairs,0)

    def test_nested_relation(self):
        from .synth import Model
        x=self.rng.uniform(-3.14,3.14,size=(1800,3)); a,b,c=np.array_split(np.arange(len(x)),3)
        store=GrowthLawSpace(list('abc')); source=Model([('sin',0)],np.array([1.]),0.,0.)
        self.assertTrue(store.remember(source,x[a],source.predict(x[a]),max_error=0.))
        y=np.sin(x[:,0])*x[:,1]+.1*x[:,2]
        out=store.propose_growth(x[b],y[b],x[c],y[c]); self.assertEqual(out.route,'grown')
        self.assertIn(('sin',0),[out.candidate[1][1][1],out.candidate[2][1][1]])
        self.assertLess(out.model.validation,.2)
    def test_nearly_constant_product(self):
        t=self.rng.uniform(.5,2.,size=1000); z=np.column_stack([t,1/t+1e-8*self.rng.normal(size=len(t))]); r=self.rng.normal(size=len(t))
        a=pair_scores(z,r);b=pair_scores(z,r,materialize=True);np.testing.assert_allclose(a[2],b[2],rtol=1e-8,atol=1e-10)
