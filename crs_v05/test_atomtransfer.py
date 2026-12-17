import unittest
import numpy as np
from . import AccuracyLawSpace,AbstractRelationSpace
from .synth import Model,value
from .atomtransfer import _metric_paths,_atoms,ATOM_CONFIGS

class TestAtomTransfer(unittest.TestCase):
    def test_metric_primal_dual_reference(self):
        rng=np.random.default_rng(821)
        for n,d,k,p in ((60,6,3,8),(18,12,5,31)):
            B=rng.normal(size=(n+7,d));L=rng.normal(size=(n+7,k));A=rng.normal(size=(n+7,p));A[:,0]=B[:,0];A[:,1]=A[:,0]+1e-7*A[:,1]; y=rng.normal(size=n);weights=np.sqrt(rng.uniform(.2,2,p))
            result=_metric_paths(B[:n],L[:n],A[:n],y,B[n:],L[n:],A[n:],weights,ATOM_CONFIGS,export=True)
            for (mix,ratio,alpha),(pred,w,q,h,bias) in zip(ATOM_CONFIGS,result):
                Z=np.column_stack((B,L,A));M=Z[:n].mean(0);S=Z[:n].std(0);D=np.r_[np.ones(d),np.full(k,np.sqrt(ratio*(1-mix))),np.sqrt(ratio*mix)*weights];U=(Z-M)/S*D
                c=np.linalg.solve(U[:n].T@U[:n]+n*alpha*np.eye(d+k+p),U[:n].T@(y-y.mean()))
                np.testing.assert_allclose(pred,y.mean()+U[n:]@c,rtol=1e-9,atol=1e-10)
                np.testing.assert_allclose(pred,bias+B[n:]@w+L[n:]@q+A[n:]@h,rtol=1e-9,atol=1e-10)
    def test_cross_target_reuses_atom_and_label_isolation(self):
        rng=np.random.default_rng(822);X=rng.normal(size=(320,6));a=('*',0,1);b=('*',2,3);s=AccuracyLawSpace(list(map(str,range(6))));lib=AbstractRelationSpace()
        # Source coefficients oppose the target; reusable atoms are the same.
        m=Model([a,b],np.array([1.,1.]),0.,0.);self.assertTrue(s.remember(m,X[:80],m.predict(X[:80]),max_error=.1))
        y=value(a,X)-value(b,X)+rng.normal(size=len(X))*.01;args=X[80:112],y[80:112],X[112:160];before=s.laws
        r=lib.propose_atom_transfer(s,*args,y[112:160]);r2=lib.propose_atom_transfer(s,*args,-y[112:160]);cold=lib.propose_atom_transfer(s,*args,y[112:160],use_history=False)
        self.assertEqual(r.route,'atom');self.assertEqual(r.config,r2.config);np.testing.assert_array_equal(r.model.weights,r2.model.weights);self.assertEqual(s.laws,before);self.assertEqual(cold.atoms,0);self.assertLess(np.std(r.model.predict(X[160:])-y[160:]),.25)
    def test_cold_matches_compact(self):
        rng=np.random.default_rng(823);X=rng.normal(size=(80,5));y=X[:,0]+rng.normal(size=80);s=AccuracyLawSpace(list(map(str,range(5))));lib=AbstractRelationSpace();args=X[:50],y[:50],X[50:],y[50:]
        a=lib.propose_atom_transfer(s,*args);b=lib.propose_compact_joint(s,*args);self.assertEqual(a.config,b.config);np.testing.assert_array_equal(a.model.predict(X),b.model.predict(X))
    def test_atom_invalid_future_domain(self):
        X=np.arange(1.,9.)[:,None];V=np.array([[-1.],[2.]])
        _,_,nodes,w=_atoms([[(('log',0),1.)]],X,V)
        self.assertEqual(nodes,[]);self.assertEqual(len(w),0)
