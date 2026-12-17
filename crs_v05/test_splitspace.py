import tempfile, unittest
from pathlib import Path
import numpy as np
from .splitspace import split_paths,SplitLawSpace,propose_split,use_split
from .compactjoint import CONFIGS,_paths,fold_predictions
from .invariantspace import propose_conditional
from .synth import Model

class TestRelationSplit(unittest.TestCase):
    def test_all_paths(self):
        r=np.random.default_rng(812)
        for n,p,k in [(12,128,0),(16,128,4),(32,256,9),(32,8,2)]:
            B=r.normal(size=(n,p)); A=r.normal(size=(n,k)); V=r.normal(size=(8,p));W=r.normal(size=(8,k));y=r.normal(size=n)
            z=split_paths(B,A,y,V,W,CONFIGS); ref=fold_predictions(B,A,y,V,W,CONFIGS)
            np.testing.assert_allclose(z,ref,atol=1e-10,rtol=1e-10)
    def test_direct_objective_and_replay(self):
        r=np.random.default_rng(11);n=16;p=128;k=3;B=r.normal(size=(n,p));A=r.normal(size=(n,k));V=r.normal(size=(6,p));W=r.normal(size=(6,k));y=r.normal(size=n)
        A[:,1]=A[:,0]; B[:,2]=B[:,1];B[:,3]=1.
        cfg=((.01,.001),(.1,1.),(.01,np.inf)); a=split_paths(B,A,y,V,W,cfg,coefficients=True); b=_paths(B,A,y,V,W,cfg)
        for c in cfg:
            pred,u,v,bias=a[c];np.testing.assert_allclose(pred,V@u+W@v+bias,atol=1e-10);np.testing.assert_allclose(pred,b[c][0],atol=1e-10)
            np.testing.assert_allclose(u,b[c][1],atol=1e-10);np.testing.assert_allclose(v,b[c][2],atol=1e-10)
    def test_wide_port_and_persistence(self):
        rng=np.random.default_rng(3);X=rng.normal(size=(80,128));y=X[:,120]*X[:,91];space=SplitLawSpace([str(i) for i in range(128)])
        m=Model([('*',0,1)],np.array([1.]),0.,0.)
        self.assertTrue(space.remember_ports(m,(120,91),X[:30],y[:30],max_error=.01))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'bank.json';space.save(path);new=SplitLawSpace.load(path);self.assertEqual(space.laws,new.laws)
        before=space.laws;a=propose_split(space,X[30:54],y[30:54]);b=propose_conditional(space,X[30:54],y[30:54]);self.assertEqual(a.config,b.config);self.assertEqual(before,space.laws)
        np.testing.assert_allclose(a.model.predict(X[54:]),b.model.predict(X[54:]),atol=1e-10)
    def test_bad_ports(self):
        space=SplitLawSpace(['a','b']);m=Model([0],np.array([1.]),0.,0.)
        for ports in [(0,0),(2,),(-1,),()]:
            with self.assertRaises(ValueError):space.remember_ports(m,ports,np.zeros((3,2)),np.ones(3),max_error=1.)
    def test_dispatch(self):
        self.assertFalse(use_split(64,16));self.assertFalse(use_split(96,64));self.assertTrue(use_split(128,32))
    def test_legacy_low_dim(self):
        r=np.random.default_rng(5);x=r.normal(size=(40,4));y=x[:,0];s=SplitLawSpace(list('abcd'));a=propose_split(s,x[:24],y[:24]);b=propose_conditional(s,x[:24],y[:24]);np.testing.assert_array_equal(a.model.predict(x[24:]),b.model.predict(x[24:]))
