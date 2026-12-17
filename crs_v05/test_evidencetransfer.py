import unittest
import numpy as np
from . import AccuracyLawSpace,AbstractRelationSpace
from .synth import Model,value
from .evidencetransfer import _weight

class TestEvidenceTransfer(unittest.TestCase):
    def test_weight_matches_constrained_objective(self):
        raw=np.array([1.,0.,2.,3.]);prior=np.array([2.,1.,4.,1.]);y=np.array([1.5,.3,3.5,2.]);t=_weight(raw,prior,y);d=prior-raw;noise=np.mean((y-raw)**2)
        def f(q):return np.sum((y-raw-q*d)**2)+2*noise*q*q
        self.assertTrue(0<=t<=1);self.assertLessEqual(f(t),min(f(q) for q in np.linspace(0,1,1001))+1e-12)
        self.assertEqual(_weight(raw,prior,2*raw-prior),0.)
        self.assertEqual(_weight(raw,raw,raw),0.)
    def test_cold_and_calibration_response(self):
        rng=np.random.default_rng(291);x=rng.normal(size=(320,5));n=('*',0,1);m=Model([n],np.array([1.]),0.,0.);y=m.predict(x);space=AccuracyLawSpace(list(map(str,range(5))));self.assertTrue(space.remember(m,x[:80],y[:80],max_error=.1));lib=AbstractRelationSpace();args=x[80:112],y[80:112],x[112:160];before=space.laws
        a=lib.propose_evidence_transfer(space,*args,y[112:160]);b=lib.propose_evidence_transfer(space,*args,-y[112:160]);c=lib.propose_evidence_transfer(space,*args,y[112:160],use_history=False);cold=lib.propose_compact_joint(space,*args,y[112:160],use_history=False)
        self.assertGreater(a.weight,b.weight);self.assertEqual(c.weight,0.);np.testing.assert_array_equal(c.model.predict(x),cold.model.predict(x));self.assertEqual(space.laws,before)
    def test_shared_atoms_from_distinct_laws(self):
        rng=np.random.default_rng(292);x=rng.normal(size=(320,6));a=('*',0,1);b=('*',2,3);c=('*',4,5);space=AccuracyLawSpace(list(map(str,range(6))));lib=AbstractRelationSpace()
        for nodes in ([a,b],[a,c]):
            m=Model(nodes,np.array([1.,.8]),0.,0.);self.assertTrue(space.remember(m,x[:80],m.predict(x[:80]),max_error=.1))
        y=value(a,x)+.05*rng.normal(size=len(x));args=x[80:112],y[80:112],x[112:160],y[112:160];r=lib.propose_evidence_transfer(space,*args);s=lib.propose_evidence_transfer(space,*args,shared_atoms=False)
        self.assertEqual(r.atoms,1);self.assertEqual(s.atoms,0);self.assertTrue(np.isfinite(r.model.predict(x)).all())
