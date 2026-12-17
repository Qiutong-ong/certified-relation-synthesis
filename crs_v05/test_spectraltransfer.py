import unittest
from unittest.mock import patch
import numpy as np
from .spectraltransfer import resolvent_family,additive_paths,propose_spectral_transfer
from . import SplitLawSpace
from .synth import Model

class TestSpectralTransfer(unittest.TestCase):
    def test_resolvent_against_direct(self):
        rng=np.random.default_rng(34)
        for n,k in ((8,2),(32,4),(64,1),(96,8),(32,10),(64,0)):
            X=rng.normal(size=(n,12));U=rng.normal(size=(n,k));y=rng.normal(size=n);K=X@X.T/12
            if k>1:U[:,1]=U[:,0]
            shifts=np.array([.01,.1,1.]);masses=(0.,.25,1.,4.)
            a,b,f=resolvent_family(K,U,y,shifts,masses)
            for i,m in enumerate(masses):
                for j,s in enumerate(shifts):
                    z=np.linalg.solve(K+m*U@U.T+s*np.eye(n),y)
                    np.testing.assert_allclose(a[i][:,j],z,atol=1e-8,rtol=1e-9)
                    self.assertLessEqual(np.linalg.norm(a[i][:,j]-z),b[i,j]+1e-8)
    def test_factorization_count(self):
        r=np.random.default_rng(7);X=r.normal(size=(48,10));U=X[:,:3];y=r.normal(size=48)
        with patch('numpy.linalg.eigh',wraps=np.linalg.eigh) as f:
            _,_,fb=resolvent_family(X@X.T,U,y,[.2,1.]);self.assertEqual(f.call_count,1);self.assertEqual(fb,0)
    def test_paths_and_model(self):
        r=np.random.default_rng(9);X=r.normal(size=(120,8));y=X[:,0]*X[:,1]+np.sin(X[:,2]);A=(X[:,0]*X[:,1])[:,None]
        p=additive_paths(X[:80],A[:80],y[:80],X[80:],A[80:],(),transfer=True)[0]
        q=additive_paths(X[:80],A[:80],y[:80],X[80:],A[80:],(),transfer=False)[0]
        np.testing.assert_allclose(p,q,rtol=1e-9,atol=1e-10)
        space=SplitLawSpace(list('abcdefgh'));self.assertTrue(space.remember(Model([('*',0,1)],np.array([1.]),0.,0.),X[:20],A[:20,0],max_error=.01))
        for kw in ({},{'use_history':False},{'chronological':True},{'groups':np.repeat(np.arange(15),4)}):
            a=propose_spectral_transfer(space,X[20:80],y[20:80],**kw);b=propose_spectral_transfer(space,X[20:80],y[20:80],transfer=False,**kw)
            self.assertEqual((a.route,a.config),(b.route,b.config));np.testing.assert_allclose(a.model.predict(X[80:]),b.model.predict(X[80:]),atol=1e-10,rtol=1e-9)
    def test_invalid(self):
        for s in ([0.],[-1.],[np.nan]):
            with self.assertRaises(ValueError):resolvent_family(np.eye(3),np.ones((3,1)),np.ones(3),s)
    def test_residual_fallback(self):
        r=np.random.default_rng(77);X=r.normal(size=(48,10));U=X[:,:3];y=r.normal(size=48)
        original=np.linalg.solve
        def bad(A,b):return np.zeros_like(original(A,b))
        with patch('numpy.linalg.solve',side_effect=bad):
            a,b,fb=resolvent_family(X@X.T,U,y,[.2,1.]);self.assertEqual(fb,3)
        ref,_,_=resolvent_family(X@X.T,U,y,[.2,1.],transfer=False)
        np.testing.assert_allclose(a,ref,rtol=1e-10,atol=1e-10)
