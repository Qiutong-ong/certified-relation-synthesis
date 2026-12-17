import unittest
import numpy as np
from . import AbstractRelationSpace,AccuracyLawSpace
from .synth import Model,value
from .jointcompile import pivot_path,_dense,_models
from .compactjoint import _paths,fold_predictions,CONFIGS

class TestJointCompile(unittest.TestCase):
    def setUp(self): self.rng=np.random.default_rng(71211)
    def test_conditional_pivots_against_direct_refit(self):
        n,d,p=76,7,23; b=self.rng.normal(size=(n,d)); a=self.rng.normal(size=(n,p)); a[:,1]=a[:,0]+1e-6*a[:,1]; a[:,4]=b[:,2]+1e-4*a[:,4]
        b-=b.mean(0); b/=b.std(0); a-=a.mean(0); a/=a.std(0); r=a[:,3]+a[:,7]+.1*self.rng.normal(size=n);r-=r.mean()
        order=pivot_path(b,a,r,10); selected=[]
        def loss(ids):
            Z=np.column_stack((b,a[:,ids])); penalty=n*np.r_[np.full(d,.01),np.full(len(ids),.05)]; v=np.linalg.solve(Z.T@Z+np.diag(penalty),Z.T@r); return np.sum((Z@v-r)**2)+penalty@(v*v)
        for i in order:
            j=min((k for k in range(p) if k not in selected),key=lambda k:loss(selected+[k])); self.assertEqual(i,j);selected.append(i)
        self.assertEqual(len(order),10)
    def test_dense_primal_and_dual(self):
        for n,p in [(100,9),(25,71)]:
            b=self.rng.normal(size=(n,5)); a=self.rng.normal(size=(n,p));r=self.rng.normal(size=n); bv=self.rng.normal(size=(7,5));av=self.rng.normal(size=(7,p));Z=np.column_stack((b,a)); V=np.column_stack((bv,av)); lam=.1
            p1,w=_dense(b,a,r,bv,av,lam); w2=np.linalg.solve(Z.T@Z+n*np.diag(np.r_[np.full(5,.01),np.full(p,lam)]),Z.T@r)
            np.testing.assert_allclose(w,w2,rtol=1e-10,atol=1e-10);np.testing.assert_allclose(p1,V@w2,rtol=1e-10,atol=1e-10)
    def test_batched_spectrum_reference(self):
        for d,k in [(1,0),(10,3),(32,12)]:
            b=self.rng.normal(size=(64,d));a=self.rng.normal(size=(64,k));y=self.rng.normal(size=64)
            if k: a[:,0]=b[:,0];a[:,1]=a[:,0]+1e-8*a[:,1]
            out=_paths(b[:50],a[:50],y[:50],b[50:],a[50:],CONFIGS);p=fold_predictions(b[:50],a[:50],y[:50],b[50:],a[50:],CONFIGS)
            np.testing.assert_allclose(p,np.column_stack([out[c][0] for c in CONFIGS]),rtol=1e-9,atol=1e-10)
    def test_joint_label_isolation(self):
        x=self.rng.normal(size=(240,6));y=x[:,0]*x[:,1]+x[:,4]**2+.1*self.rng.normal(size=240)
        lib=AbstractRelationSpace();space=AccuracyLawSpace(list(map(str,range(6))));args=x[:120],y[:120],x[120:180]
        a=lib.propose_joint(space,*args,y[120:180]);b=lib.propose_joint(space,*args,-y[120:180]);self.assertEqual(a.config,b.config);np.testing.assert_array_equal(a.model.weights,b.model.weights);self.assertLess(np.std(a.model.predict(x[180:])-y[180:])/np.std(y[180:]),.2)
    def test_compact_joint_transfer_and_cold_ablation(self):
        x=self.rng.normal(size=(300,8));node=('*',0,1);y=2*value(node,x)+.2*x[:,4]+.02*self.rng.normal(size=300)
        lib=AbstractRelationSpace();space=AccuracyLawSpace(list(map(str,range(8))));model=Model([node,4],np.array([2.,.2]),0.,0.)
        self.assertTrue(space.remember(model,x[:80],y[:80],max_error=.1)); before=space.laws
        args=x[80:112],y[80:112],x[112:160];a=lib.propose_compact_joint(space,*args,y[112:160]);b=lib.propose_compact_joint(space,*args,-y[112:160]);c=lib.propose_compact_joint(space,*args,y[112:160],use_history=False)
        self.assertEqual(a.route,'prior');self.assertEqual(a.config,b.config);np.testing.assert_array_equal(a.model.weights,b.model.weights);self.assertEqual(c.laws,0);self.assertEqual(space.laws,before);self.assertLess(np.std(a.model.predict(x[160:])-y[160:]),.1)
    def test_prediction_export_matches_training_path(self):
        x=self.rng.normal(size=(120,5));y=x[:,0]*x[:,1]+.2*x[:,4];space=AccuracyLawSpace(list(map(str,range(5)))); configs=(('raw',0,.1),('joint',4,.01),('dense',0,.1))
        a,_,_=_models(space,[],x[:90],y[:90],x[90:],configs);b,_,_=_models(space,[],x[:90],y[:90],x[90:],configs,export=False)
        for c in configs:np.testing.assert_allclose(a[c][0].predict(x[90:]),b[c][0],rtol=1e-10,atol=1e-10)

    def test_nonfinite_fold_statistics_rejected(self):
        b=np.full((40,2),1e308);a=np.empty((40,0));y=np.arange(40.)
        with np.errstate(all='ignore'):
            with self.assertRaisesRegex(ValueError,'unsupported fold statistics'):
                fold_predictions(b,a,y,b[:3],a[:3],CONFIGS)
