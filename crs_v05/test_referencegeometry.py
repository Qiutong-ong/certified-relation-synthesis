import unittest
import numpy as np
from scipy.optimize import minimize
from .multirelation import learn_historical_relations,propose_multi_relation
from .referencegeometry import simplex_fit,propose_reference_geometry,_refs,_paths

class TestReferenceGeometry(unittest.TestCase):
    def test_simplex_optimum(self):
        rng=np.random.default_rng(35)
        for _ in range(25):
            D=rng.normal(size=(20,2));r=rng.normal(size=20);c=D.T@r;G=D.T@D;w=simplex_fit(c,G)
            f=lambda v: v@G@v-2*c@v
            opt=minimize(f,[.2,.2],bounds=[(0,1)]*2,constraints=[{'type':'ineq','fun':lambda v:1-v.sum()}],tol=1e-11)
            self.assertGreaterEqual(min(w),0);self.assertLessEqual(sum(w),1+1e-12);self.assertLessEqual(f(w),f(opt.x)+1e-7)
    def test_lowrank_multioutput(self):
        rng=np.random.default_rng(7);X=rng.normal(size=(112,9));H=rng.normal(size=(9,3));Y=X@H+np.sin(X[:,[0]])
        hist=learn_historical_relations(X[:32],Y[:32]);A,R=_refs(hist,X,H)
        args=(X[32:96],A[32:96],Y[32:96],R[32:96],X[96:],A[96:],R[96:]);p=list(_paths(*args));q=list(_paths(*args,transfer=False))
        for a,b in zip(p,q):
            self.assertEqual(a[0],b[0]);np.testing.assert_allclose(a[1],b[1],atol=1e-9,rtol=1e-9);np.testing.assert_allclose(a[2],b[2],atol=1e-9,rtol=1e-9)
    def test_model_groups_and_single_reference(self):
        rng=np.random.default_rng(6);X=rng.normal(size=(96,8));H=rng.normal(size=(8,2));Y=X@H+.1*rng.normal(size=(96,2));hist=learn_historical_relations(X[:24],Y[:24]);t=X[24:72];y=Y[24:72]
        for ref in (H,None):
            a=propose_reference_geometry(hist,t,y,reference=ref,groups=np.repeat(np.arange(4),12));b=propose_reference_geometry(hist,t,y,reference=ref,groups=np.repeat(np.arange(4),12),transfer=False)
            self.assertEqual(a.config,b.config);np.testing.assert_allclose(a.predict(X[72:]),b.predict(X[72:]),atol=1e-9,rtol=1e-9)
            self.assertEqual(a.predict(X[:0]).shape,(0,2))
    def test_exact_reference(self):
        rng=np.random.default_rng(4);X=rng.normal(size=(64,6));H=rng.normal(size=(6,2));Y=X@H;hist=learn_historical_relations(X[:16],Y[:16]+rng.normal(size=(16,2)))
        m=propose_reference_geometry(hist,X[16:48],Y[16:48],reference=H)
        np.testing.assert_allclose(m.predict(X[48:]),Y[48:],atol=1e-8)
    def test_cold_and_constant_column(self):
        rng=np.random.default_rng(5);X=rng.normal(size=(48,4));X[:,0]=1;Y=X[:,1:3];m=propose_multi_relation(None,X[:32],Y[:32],mode='cold');X[32:,0]=100
        self.assertTrue(np.isfinite(m.predict(X[32:])).all())
    def test_invalid_reference(self):
        X=np.arange(64.).reshape(16,4);Y=X[:,:2];h=learn_historical_relations(X,Y)
        with self.assertRaises(ValueError):propose_reference_geometry(h,X,Y,reference=np.ones((4,3)))
    def test_compiled_biharmonic(self):
        from .referencegeometry import compile_biharmonic,learn_reference_residual
        from skimage.restoration import inpaint_biharmonic
        rng=np.random.default_rng(77);mask=np.zeros((12,12),bool);mask[4:8,4:8]=True;mask[3,5]=True
        H=compile_biharmonic(mask);X=rng.random((32,(~mask).sum()));Y=X@H
        for i,x in enumerate(X[:8]):
            a=np.zeros(mask.shape);a[~mask]=x
            np.testing.assert_allclose(np.clip(Y[i],x.min(),x.max()),inpaint_biharmonic(a,mask)[mask],atol=1e-12)
        h=learn_reference_residual(X,Y,H);np.testing.assert_allclose(h.predict(X),Y,atol=1e-12)
        with self.assertRaises(ValueError):compile_biharmonic(np.ones((12,12),bool))
    def test_guard_exact(self):
        rng=np.random.default_rng(44);X=rng.normal(size=(64,6));H=rng.normal(size=(6,3));Y=X@H;h=learn_historical_relations(X[:16],Y[:16]);m=propose_reference_geometry(h,X[16:48],Y[16:48],reference=H,guard_reference=True)
        self.assertIsNone(m.config);np.testing.assert_array_equal(m.weights,[0.,1.]);np.testing.assert_allclose(m.predict(X[48:]),Y[48:])
