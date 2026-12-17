import tempfile,unittest
from pathlib import Path
import numpy as np
from . import AbstractRelationSpace,AccuracyLawSpace
from .abstractspace import generalize,match,instantiate
from .synth import Model,value

class TestAbstractRelationSpace(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(281); self.lib=AbstractRelationSpace()
        for i,(a,b) in enumerate(((0,1),(2,3))):
            x=self.rng.uniform(-2,2,(100,4)); node=('sin',('*',a,b)); m=Model([node],np.array([1.]),0.,0.)
            self.assertTrue(self.lib.remember(str(i),m,x,value(node,x),max_error=1e-12))
    def test_antiunification_repeated_roles(self):
        a=('/',0,('+',1.,('^',0,2.))); b=('/',2,('+',1.,('^',2,2.))); t=generalize(a,b)
        self.assertEqual(match(t,a),(0,)); self.assertEqual(match(t,b),(2,)); self.assertIsNone(match(t,('/',0,('+',1.,('^',2,2.)))))
        self.assertEqual(instantiate(t,(('*',1,2),)),('/',('*',1,2),('+',1.,('^',('*',1,2),2.))))
    def test_constant_mismatch(self): self.assertIsNone(generalize(('sin',('*',0,2.)),('sin',('*',1,3.))))
    def test_evidence_and_budget(self):
        self.assertEqual(len(self.lib.templates),1); self.assertEqual(self.lib.templates[0].distinct_bindings,2)
        s=AccuracyLawSpace(['a','b','c','d']); self.assertEqual(self.lib.candidates(s,budget=15),((),0)); self.assertEqual(len(self.lib.candidates(s,budget=16)[0]),10)
    def test_no_single_source(self):
        x=self.rng.normal(size=(20,4)); node=('sin',('*',0,1)); m=Model([node],np.ones(1),0.,0.); l=AbstractRelationSpace()
        self.assertFalse(l.remember('bad',m,x,-value(node,x),max_error=.01)); self.assertTrue(l.remember('good',m,x,value(node,x),max_error=1e-12)); self.assertEqual(l.templates,())
    def test_persistence(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'lib.json'; self.lib.save(p); l=AbstractRelationSpace.load(p); self.assertEqual(l.templates,self.lib.templates)
    def test_composite_and_label_isolation(self):
        x=self.rng.uniform(-2,2,(360,6)); s=AccuracyLawSpace([str(i) for i in range(6)]); n=('*',0,1); m=Model([n],np.ones(1),0.,0.); s.remember(m,x[:30],value(n,x[:30]),max_error=1e-12)
        node=('sin',('*',n,4)); y=value(node,x); before=(s.nodes,s.laws,self.lib.templates)
        a=self.lib.propose(s,x[30:150],y[30:150],x[150:220],y[150:220]); b=self.lib.propose(s,x[30:150],y[30:150],x[150:220],-100*y[150:220]); self.assertEqual(a.route,'abstract'); self.assertEqual(a.model.nodes,b.model.nodes); np.testing.assert_array_equal(a.model.weights,b.model.weights)
        self.assertEqual(before,(s.nodes,s.laws,self.lib.templates)); self.assertLess(np.mean((a.model.predict(x[220:])-y[220:])**2),.1*np.mean((a.baseline.model.predict(x[220:])-y[220:])**2))
    def test_negative_control(self):
        x=self.rng.uniform(-2,2,(300,6)); y=x[:,3]-.7*x[:,4]; s=AccuracyLawSpace([str(i) for i in range(6)]); a=self.lib.propose(s,x[:100],y[:100],x[100:180],y[100:180]); self.assertEqual(a.route,'baseline'); np.testing.assert_array_equal(a.model.predict(x[180:]),a.baseline.model.predict(x[180:]))
