import unittest
from itertools import product
import numpy as np
from .abstractcompile import (port_symmetries,port_properties,orbit_bindings,orbit_count,
                              compiled_candidates,history_matrix)
from .abstractspace import _comm_key,instantiate
from .contractspace import _state,_candidates,_extend_candidates
from . import AbstractRelationSpace,AccuracyLawSpace
from .synth import Model,value
from .continual import _Values

A,B,C=(('port',i) for i in range(3))

class TestAbstractCompile(unittest.TestCase):
    def setUp(self): self.rng=np.random.default_rng(721)
    def library(self,nodes):
        l=AbstractRelationSpace()
        for i,n in enumerate(nodes):
            x=self.rng.uniform(-2,2,(100,6)); m=Model([n],np.ones(1),0.,0.)
            self.assertTrue(l.remember(str(i),m,x,value(n,x),max_error=1e-12))
        return l
    def test_properties(self):
        for t,s in [(('cos',('-',A,B)),1),(('sin',('-',A,B)),-1),(('abs',('-',A,B)),1)]:
            self.assertEqual(port_properties(t,2),(((0,1),1),((1,0),s)))
            self.assertEqual(port_symmetries(t,2),((0,1),))
        for t in [('/',A,B),('log',('-',A,B)),('sin',('/',A,B))]: self.assertEqual(port_properties(t,2),(((0,1),1),))
    def test_orbits_match_exhaustive(self):
        for t,a in [(('sin',('*',A,B)),2),(('sin',('-',A,B)),2),(('sin',('+',('*',A,C),B)),3),(('cos',('+',('+',A,B),C)),3),(('sin',('+',A,('*',B,C))),3)]:
            g=port_symmetries(t,a)
            for m in range(1,8):
                exhaustive=[]; seen=set()
                for b in product(range(m),repeat=a):
                    k=_comm_key(instantiate(t,b))
                    if k not in seen: exhaustive.append(k); seen.add(k)
                actual=[_comm_key(instantiate(t,b)) for b in orbit_bindings(m,g)]
                # Repeated bindings can cause accidental collisions beyond the
                # template group; final canonical dedup handles those.
                self.assertEqual(list(dict.fromkeys(actual)),exhaustive)
                self.assertEqual(len(actual),orbit_count(m,g))
    def test_budget_expansion(self):
        l=self.library([('sin',('*',0,1)),('sin',('*',2,3))]);s=AccuracyLawSpace([str(i) for i in range(32)])
        self.assertEqual(l.candidates(s,budget=600),((),0))
        n,st=compiled_candidates(l,s,budget=600);self.assertEqual((len(n),st.raw_bindings,st.orbit_bindings),(528,1024,528))
        n0,st0=compiled_candidates(l,s,budget=1024,legacy_budget=True);self.assertEqual(n0,l.candidates(s,budget=1024)[0]);self.assertEqual(n,n0)
    def test_replay_signed_and_zero(self):
        l=self.library([('sin',('-',0,1)),('sin',('-',2,3)),('cos',('-',0,1)),('cos',('-',2,3))]);s=AccuracyLawSpace([str(i) for i in range(6)])
        nodes,st=compiled_candidates(l,s);self.assertGreater(st.signed_replays,0)
        x=self.rng.uniform(-2,2,(180,6));x[0]=0; x[1,0]=x[1,1];x[2,0]=-0.;x[2,1]=0.
        H=history_matrix(nodes,x[:120],x[120:],aliases=st.aliases); ref=np.column_stack([_Values(x).get(n) for n in nodes]);np.testing.assert_array_equal(H,ref);np.testing.assert_array_equal(np.signbit(H),np.signbit(ref))
        self.assertIsNone(history_matrix(nodes,x[:120],x[120:],max_bytes=1,aliases=st.aliases))
    def test_invalid_signed_replay(self):
        n=('sin',('-',('log',0),1));m=('sin',('-',1,('log',0)));x=self.rng.normal(size=(100,2)); H=history_matrix((n,m),x[:70],x[70:],aliases=((1,0,-1),));ref=np.column_stack([_Values(x).get(i) for i in (n,m)]);np.testing.assert_array_equal(H,ref)
    def test_shared_scores_and_shadowing(self):
        x=self.rng.normal(size=(120,5));y=x[:,0]*x[:,1];s=AccuracyLawSpace([str(i) for i in range(5)]);X,V=x[:80],x[80:]; state=_state(X,y[:80],V);work={}
        # The target augmentation includes an exact duplicate of a generated
        # pair and an invalid column, both of which must preserve legacy order.
        original=_candidates(s,X,V,state,capture=work);work.update(base_nodes=s.nodes,candidates=original)
        s._nodes=[original[0][-1],('log',0),('sin',3)];H=history_matrix(s.nodes,X,V)
        a=_extend_candidates(s,X,V,state,H,work);b=_candidates(s,X,V,state,history=H)
        self.assertEqual(a[0],b[0]);self.assertEqual(a[1],b[1]);np.testing.assert_allclose(a[2],b[2],rtol=1e-10,atol=1e-10)
    def test_full_reference_and_labels(self):
        l=self.library([('sin',('-',0,1)),('sin',('-',2,3)),('cos',('-',0,1)),('cos',('-',2,3))]);s=AccuracyLawSpace([str(i) for i in range(6)]);x=self.rng.uniform(-2,2,(300,6));y=np.sin(x[:,4]-x[:,5])+.4*np.cos(x[:,1]-x[:,3]);args=x[:140],y[:140],x[140:200],y[140:200]
        a=l.propose(s,*args,reference=True);b=l.propose(s,*args);c=l.propose(s,*args[:3],-args[3]);self.assertEqual(a.route,b.route);self.assertEqual(a.baseline.config,b.baseline.config);self.assertEqual(a.augmented.config,b.augmented.config);np.testing.assert_allclose(a.augmented.fold_sse,b.augmented.fold_sse,rtol=1e-9,atol=1e-9);np.testing.assert_allclose(a.model.predict(x[200:]),b.model.predict(x[200:]),rtol=1e-9,atol=1e-9);np.testing.assert_array_equal(b.model.predict(x[200:]),c.model.predict(x[200:]))
