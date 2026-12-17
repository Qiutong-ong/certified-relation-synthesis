import unittest
import numpy as np
from .innovation import _path, _moment_cv, PENALTIES, propose_innovation
from .continual import RelationSpace, _fit
from .synth import Model

class InnovationTests(unittest.TestCase):
    def test_path_matches_direct_block_ridge(self):
        rng=np.random.default_rng(45); B=rng.normal(size=(83,4)); A=rng.normal(size=(83,7)); A[:,1]=A[:,0]; A[:,2]=B[:,0]; y=B[:,0]+A[:,3]+rng.normal(size=83)*.1
        t=np.arange(60); v=np.arange(60,83)
        P,w,a,bias=_path(B[t],A[t],y[t],B[v],A[v])
        Z=np.column_stack((B,A)); m=Z[t].mean(0); sd=Z[t].std(0); z=(Z[t]-m)/sd
        for i,p in enumerate(PENALTIES):
            if np.isinf(p):
                ref=_fit(list(range(4)),B[t],y[t]).predict(B[v])
            else:
                D=np.diag(np.r_[np.full(4,.01),np.full(7,p)])*len(t)
                q=np.linalg.solve(z.T@z+D,z.T@(y[t]-y[t].mean()))
                ref=y[t].mean()+((Z[v]-m)/sd)@q
            np.testing.assert_allclose(P[:,i],ref,rtol=1e-10,atol=1e-10)
            np.testing.assert_allclose(P[:,i],B[v]@w[:,i]+A[v]@a[:,i]+bias[i],rtol=1e-10,atol=1e-10)
    def test_independent_external_validation(self):
        rng=np.random.default_rng(57); x=rng.normal(size=(180,3)); y=x[:,0]*x[:,1]+.2*x[:,2]; s=RelationSpace(list('abc')); s._nodes=[('*',0,1)]
        r=propose_innovation(s,x[:120],y[:120],x[120:],y[120:]); q=propose_innovation(s,x[:120],y[:120],x[120:],rng.normal(size=60))
        self.assertEqual(r.penalty,q.penalty); np.testing.assert_array_equal(r.model.weights,q.model.weights); self.assertEqual(r.route,'innovation'); self.assertLess(r.model.validation,.05)
    def test_empty_history_is_raw(self):
        rng=np.random.default_rng(79); x=rng.normal(size=(60,3)); y=rng.normal(size=60); s=RelationSpace(list('abc'))
        r=propose_innovation(s,x[:40],y[:40],x[40:],y[40:]); m=_fit(list(range(3)),x[:40],y[:40]); self.assertEqual(r.route,'raw'); np.testing.assert_array_equal(r.model.weights,m.weights)
    def test_invalid_history_operands_ignored(self):
        rng=np.random.default_rng(79); x=-np.abs(rng.normal(size=(60,2))); y=x[:,0]; s=RelationSpace(list('ab')); s._nodes=[('log',0),('-',0,0)]
        r=propose_innovation(s,x[:40],y[:40],x[40:],y[40:]); self.assertEqual(r.history_columns,0); self.assertEqual(r.route,'raw')

    def test_additive_fold_moments(self):
        rng=np.random.default_rng(88); B=rng.normal(size=(121,5)); A=rng.normal(size=(121,9)); B[:,0]+=1e6; B[:,1]=3.; A[:,0]=A[:,1]; A[:,2]=0.; A[:,3]*=1e-9; y=A[:,4]+.2*B[:,2]+rng.normal(size=121)*.1
        folds=np.array_split(rng.permutation(len(y)),3)
        direct=[]
        for h in folds:
            t=np.setdiff1d(np.arange(len(y)),h); p,*_=_path(B[t],A[t],y[t],B[h],A[h]); direct.append(np.sum((p-y[h,None])**2,axis=0))
        np.testing.assert_allclose(_moment_cv(B,A,y,folds),direct,rtol=1e-8,atol=1e-8)
