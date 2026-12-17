import unittest
import numpy as np
from .predictiveledger import (fit_source,learn_gain_ledger,fit_gain_predictors,compile_reference,portfolio,audit_gain_predictors,_source_kernel,_gain,_correction)

class PredictiveLedgerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(48);cls.X=rng.uniform(-1,1,(160,3));x=cls.X
        cls.Y=np.column_stack((x[:,0]*x[:,1],x[:,2]+.2*x[:,0]**2))
        cls.ledger=learn_gain_ledger(x[:120],cls.Y[:120],np.array_split(np.arange(120),3),seed=48)
        cls.models=fit_gain_predictors(cls.ledger,x[120:144],cls.Y[120:144],seed=48)
    def test_source_psd(self):
        for f in ('linear','quadratic','radial'):
            K=_source_kernel(self.X[:40],self.X[:40],f)
            self.assertGreater(np.linalg.eigvalsh(K).min(),-1e-10)
    def test_shared_compile(self):
        source=self.ledger.source;w=np.arange(1,7)/30
        np.testing.assert_allclose(compile_reference(source,w).predict(self.X),source.predict(self.X)@w,atol=1e-11)
    def test_directional_compile(self):
        source=self.ledger.source;w=np.array([[.1,.2,.3,0,0,0],[0,0,.2,.3,.1,.2]])
        np.testing.assert_allclose(compile_reference(source,w).predict(self.X),np.einsum('nqi,qi->nq',source.predict(self.X),w),atol=1e-11)
    def test_quadratic_anchor_fallback(self):
        rng=np.random.default_rng(7);X=rng.normal(size=(20,96));Y=rng.normal(size=(20,3));s=fit_source(X,Y);w=np.array([0.,0.,.3,.5,0.,0.]);r=compile_reference(s,w)
        self.assertIsNone(r.quadratic);self.assertIsNotNone(r.quad_x);self.assertIsNone(r.radial_x)
        np.testing.assert_allclose(r.predict(X),s.predict(X)@w,atol=1e-11,rtol=1e-11)
    def test_fused_residual_equivalence(self):
        X,Y=self.X,self.Y;source=self.ledger.source;t=slice(120,144);h=slice(144,None);R,S=source.predict(X[t]),source.predict(X[h])
        for k,m in self.models.items():
            b,d=_correction(X[t],Y[t],R,X[h],S,m.cold.config)
            corr=d@m.weights if m.weights.ndim==1 else np.einsum('nqi,qi->nq',d,m.weights)
            np.testing.assert_allclose(m.predict(X[h]),b+corr,atol=1e-10,rtol=1e-10)
            self.assertGreaterEqual(m.weights.min(),0);self.assertLessEqual(np.max(m.weights.sum(axis=-1)),1+1e-12)
    def test_gain_identity(self):
        rng=np.random.default_rng(2);y,b=rng.normal(size=(2,32,2));d=rng.normal(size=(32,2,6));w=portfolio(np.ones(6),np.eye(6))
        e,c,G=_gain(y,b,d);direct=np.sum((y-b-d@w)**2)
        self.assertAlmostEqual(e-2*c@w+w@G@w,direct,places=10)
    def test_disjoint_environments(self):
        with self.assertRaises(ValueError):learn_gain_ledger(self.X,self.Y,[np.arange(40),np.arange(30,80)])
    def test_nonlinear_transfer(self):
        cold=self.models['cold'].predict(self.X[144:]);p=self.models['meta'].predict(self.X[144:])
        self.assertLess(np.mean((p-self.Y[144:])**2),np.mean((cold-self.Y[144:])**2))
    def test_certificate_scope_and_fallback(self):
        b=self.models['cold'];p=self.models['meta'];x=self.X[144:];y=np.clip(b.predict(x),-3,3)
        q=audit_gain_predictors(b,[p],x,y,scope='test',outcome_range=(-3,3))
        self.assertEqual(q.audit.selected,-1);np.testing.assert_array_equal(q.predict(x,scope='test'),y)
        with self.assertRaises(ValueError):q.predict(x,scope='other')
    def test_certificate_admission(self):
        rng=np.random.default_rng(480);X=rng.uniform(-1,1,(3000,2));Y=(.5+.5*X[:,0]*X[:,1])[:,None]
        l=learn_gain_ledger(X[:192],Y[:192],[np.arange(96),np.arange(96,192)],seed=48)
        p=fit_gain_predictors(l,X[192:204],Y[192:204],seed=48)
        q=audit_gain_predictors(p['cold'],[p['meta']],X[204:2204],Y[204:2204],scope='bounded',outcome_range=(0,1))
        self.assertGreaterEqual(q.audit.selected,0);self.assertGreater(q.audit.lower_bound,0)
        self.assertLess(np.mean((q.predict(X[2204:],scope='bounded')-Y[2204:])**2),np.mean((p['cold'].predict(X[2204:])-Y[2204:])**2))

if __name__=='__main__':unittest.main()
