import tempfile
import unittest
from pathlib import Path
import numpy as np
from .lawspace import LawSpace, _design, _direction
from .innovation import _path
from .synth import Model
from .continual import _fit

class LawSpaceTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(1234)
        self.x=self.rng.normal(size=(260,4))
        self.nodes=[('*',0,1),('sin',2),('^',3,2.)]
        self.source=Model(self.nodes,np.array([2.,-3.,.5]),4.,0.)
        self.space=LawSpace(list('abcd'))
        self.assertTrue(self.space.remember(self.source,self.x[:80],self.source.predict(self.x[:80]),max_error=1e-9))
    def test_flatten_equivalence(self):
        x=self.x[80:200]; v=self.x[200:]; y=2.5*self.source.predict(x)+x[:,0]
        r=self.space.propose_law(x,y,v,2.5*self.source.predict(v)+v[:,0]); self.assertEqual(r.route,'law')
        A,AV,_,_=_design(self.space,x,v); p,*_=_path(x,A,y,v,AV,(r.penalty,))
        np.testing.assert_allclose(r.model.predict(v),p[:,0],atol=1e-10,rtol=1e-10)
        self.assertEqual(r.fitted_dimension,5)
    def test_external_labels_do_not_select(self):
        x=self.x[80:200]; v=self.x[200:]; y=self.source.predict(x)
        for expand in (False,True):
            a=self.space.propose_law(x,y,v,self.source.predict(v),expand=expand)
            b=self.space.propose_law(x,y,v,self.rng.normal(size=len(v)),expand=expand)
            self.assertEqual(a.route,b.route); np.testing.assert_array_equal(a.model.weights,b.model.weights)
    def test_empty_and_invalid(self):
        x=self.x[80:200]; v=self.x[200:]; y=x[:,0]; s=LawSpace(list('abcd'))
        a=s.propose_law(x,y,v,v[:,0]); b=_fit(list(range(4)),x,y)
        self.assertEqual(a.route,'raw'); np.testing.assert_array_equal(a.model.weights,b.weights)
        m=Model([('log',0)],np.array([1.]),0.,0.); z=np.abs(self.x[:80])+1
        self.assertTrue(s.remember(m,z,m.predict(z),max_error=0.)); x=-np.abs(x); v=-np.abs(v)
        self.assertEqual(s.propose_law(x,y,v,v[:,0]).laws,0)
    def test_roundtrip_and_capacity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'s.json'; self.space.save(p); s=LawSpace.load(p)
            self.assertEqual(s.laws,self.space.laws); self.assertEqual(s.nodes,self.space.nodes)
        t=LawSpace(list('abcd'),capacity=1,law_capacity=1)
        self.assertTrue(t.remember(self.source,self.x[:80],self.source.predict(self.x[:80]),max_error=0.))
        self.assertEqual(len(t.nodes),1); self.assertEqual(len(t.laws[0]),1)
        self.assertFalse(t.remember(self.source,self.x[:80],self.rng.normal(size=80),max_error=0.))
        self.assertEqual(len(t.laws),1)
    def test_direction_invariance_and_duplicate(self):
        self.assertEqual(_direction(self.nodes,self.source.weights),_direction(self.nodes,-2*self.source.weights))
        self.space.remember(self.source,self.x[:80],self.source.predict(self.x[:80]),max_error=0.)
        self.assertEqual(len(self.space.laws),1)
    def test_irrelevant_history_can_be_ignored(self):
        x=self.x[80:200]; v=self.x[200:]; y=x[:,0]
        r=self.space.propose_law(x,y,v,v[:,0]); self.assertEqual(r.route,'raw')

    def test_multiple_laws_compiled_matches_direct(self):
        from .synth import value
        second=Model([('*',0,1),('sin',2),('cos',3)],np.array([1.,4.,2.]),0.,0.)
        self.assertTrue(self.space.remember(second,self.x[:80],second.predict(self.x[:80]),max_error=0.))
        x=self.x[80:200]; v=self.x[200:]
        A,AV,laws,_=_design(self.space,x,v)
        self.assertEqual(len(laws),2)
        for j,law in enumerate(laws):
            for z,p in ((x,A[:,j]),(v,AV[:,j])):
                ref=sum(w*value(n,z) for n,w in law)
                np.testing.assert_allclose(p,ref,rtol=1e-12,atol=1e-12)
        self.assertLess(len(self.space._program.ops),sum(len(law)*3 for law in laws))
        y=second.predict(x)+self.source.predict(x)
        r=self.space.propose_law(x,y,v,second.predict(v)+self.source.predict(v))
        self.assertLess(r.model.validation,.08)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'s.json'; self.space.save(p); restored=LawSpace.load(p)
            np.testing.assert_array_equal(restored.propose_law(x,y,v,y[:len(v)]).model.weights,r.model.weights)

    def test_bad_law_does_not_disable_other_laws(self):
        s=LawSpace(list('abcd')); x=np.abs(self.x[:80])+1
        a=Model([('log',0)],np.array([1.]),0.,0.)
        s.remember(a,x,a.predict(x),max_error=0.)
        s.remember(self.source,x,self.source.predict(x),max_error=0.)
        x=-np.abs(self.x[80:200]); v=-np.abs(self.x[200:]); y=self.source.predict(x)
        r=s.propose_law(x,y,v,self.source.predict(v))
        self.assertEqual(r.laws,1); self.assertEqual(r.route,'law')

    def test_state_retains_no_source_observations(self):
        with tempfile.TemporaryDirectory() as d:
            import json
            p=Path(d)/'s.json'; self.space.save(p)
            data=json.loads(p.read_text())
            self.assertEqual(set(data),{'version','columns','capacity','law_capacity','nodes','laws'})
            self.assertLess(p.stat().st_size,1000)
