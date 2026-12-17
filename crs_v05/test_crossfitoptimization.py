import unittest
from dataclasses import dataclass
import numpy as np
from . import crossfitcertificate as new, crossfitcertificate38_reference as old
from .invarianttransfer import MeanHistory,consensus_basis
from .directiontransfer import source_basis
from .multirelation import HistoricalRelations,_candidates

@dataclass
class Constant:
    value:float
    def predict(self,X):return np.full((len(X),1),self.value)

class CrossfitOptimizationTests(unittest.TestCase):
    def test_zero_mass_same_paths(self):
        rng=np.random.default_rng(993)
        for n,p,k in ((12,1,1),(24,8,4),(32,64,16)):
            X=rng.normal(size=(n,p));Y=rng.normal(size=(n,k));A=rng.normal(size=Y.shape);X[:,0]=1
            for a,b in zip(_candidates(X[:n//2],A[:n//2],Y[:n//2],X[n//2:],A[n//2:],masses=(0.,)),new._cold_paths(X[:n//2],A[:n//2],Y[:n//2],X[n//2:],A[n//2:])):
                self.assertEqual(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1]);np.testing.assert_array_equal(a[2],b[2])
    def test_betting_screening(self):
        rng=np.random.default_rng(19)
        for n in (8,32,128):
            for noise in (0,.1,.5):
                y=np.clip(rng.uniform(.5,1.,(n,2))+noise*rng.normal(size=(n,2)),0,1);b=np.full_like(y,.1);p=[np.full_like(y,.9),b.copy(),1-y]
                args=dict(scope='iid',alpha=.05,outcome_range=(0,1))
                self.assertEqual(new.betting_audit(y,b,p,**args),old.betting_audit(y,b,p,**args))
        self.assertIsNone(new.paired_gain_lcb(np.zeros(16),1,.05,_positive_only=True))
        self.assertLess(new.paired_gain_lcb(np.zeros(16),1,.05),0)
    def test_joint_prediction_and_snapshot(self):
        rng=np.random.default_rng(21);x=rng.normal(size=(32,4));y=rng.normal(size=(32,3));hist=MeanHistory(tuple(HistoricalRelations(np.zeros(4),np.ones(4),rng.normal(size=(4,3)),np.zeros(3)) for _ in range(3)));A=np.array([m.predict(x) for m in hist.models]);co=consensus_basis(A);sv=source_basis(A.mean(0));b,p=new.directional_family(hist,sv,co,x[:24],y[:24],seed=2)
        for m,a in zip((b,*p),new._family_predictions((b,*p),x[24:])):np.testing.assert_array_equal(m.predict(x[24:]),a)
        a=new.audit_member(b,p,x[24:],p[2].predict(x[24:]),scope='a');c=old.audit_member(b,p,x[24:],p[2].predict(x[24:]),scope='a');self.assertEqual(a.audit,c.audit);np.testing.assert_array_equal(a.predict(x,scope='a'),c.predict(x,scope='a'))
        self.assertIsNotNone(a.candidate);self.assertFalse(np.shares_memory(a.baseline.state[0],a.candidate.state[0]));base=a.baseline.predict(x).copy();a.candidate.state[0][:]=0;np.testing.assert_array_equal(a.baseline.predict(x),base);np.testing.assert_array_equal(a.predict(x,scope='a'),base)
    def test_generic_fallback(self):
        x=np.arange(16.)[:,None];y=np.ones_like(x);b=Constant(0.);p=[Constant(1.)]
        self.assertEqual(new.audit_member(b,p,x,y,scope='a').audit,old.audit_member(b,p,x,y,scope='a').audit)
        self.assertFalse(new._trusted_family((b,*p)))
