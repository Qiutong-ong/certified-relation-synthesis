import unittest
import numpy as np
from .placedkernel import gates,placed_kernel,placed_paths,PlacedModel,propose_placed
from .metricspace import parts,standard,center,PENALTIES,propose_metric
from .splitspace import SplitLawSpace
from .synth import Model

class TestPlacedKernel(unittest.TestCase):
    def test_psd_and_explicit_tensor(self):
        rng=np.random.default_rng(7)
        for p,k in [(1,1),(8,3),(64,6)]:
            z=rng.normal(size=(28,p));a=rng.normal(size=(28,k));s=gates(a)
            np.testing.assert_allclose(np.sum(s*s,axis=1),1.)
            l,d=parts(z,z);h,_=parts(a,a);K=placed_kernel((l,d),(h,None),a,a,2.)
            F=np.einsum('ni,nj->nij',s,z/np.sqrt(p)).reshape(len(z),-1)
            R=np.exp(-d/2.)
            np.testing.assert_allclose(K,l+h+R+s@s.T+F@F.T+(s@s.T)*R,atol=1e-12)
            self.assertGreater(np.linalg.eigvalsh(K).min(),-1e-10)
    def test_dual_direct_and_replay(self):
        rng=np.random.default_rng(17);X=rng.normal(size=(32,5));V=rng.normal(size=(12,5));A=X[:,0:1]**2;W=V[:,0:1]**2;y=rng.normal(size=32)
        p,states=placed_paths(X,A,y,V,W,(((('*',0,0),1.),),),((1.,.5),),fit=True)
        z,v,*_=standard(X,V);a,w,*_=standard(A,W);K=placed_kernel(parts(z,z),parts(a,a),a,a,.5);T=placed_kernel(parts(v,z),parts(w,a),w,a,.5);K,T=center(K,T)
        ref=np.column_stack([y.mean()+T@np.linalg.solve(K+len(y)*l*np.eye(len(y)),y-y.mean()) for l in PENALTIES]);np.testing.assert_allclose(p,ref,atol=1e-10)
        base=Model([0],np.array([.2]),.1,np.inf);model=PlacedModel(base,states[0],2,.7)
        np.testing.assert_allclose(model.predict(V),.3*base.predict(V)+.7*p[:,2],atol=1e-10)
        np.testing.assert_allclose(model.predict(V[:1]),model.predict(V)[:1],atol=1e-10)
    def test_legacy_and_frozen(self):
        rng=np.random.default_rng(3);X=rng.normal(size=(80,5));y=X[:,0]*X[:,1];space=SplitLawSpace(list('abcde'))
        self.assertTrue(space.remember(Model([('*',0,1)],np.array([1.]),0.,0.),X[:20],y[:20],max_error=.01));before=space.laws
        a=propose_metric(space,X[20:52],y[20:52]);b=propose_placed(space,X[20:52],y[20:52],include_placed=False)
        np.testing.assert_array_equal(a.model.predict(X[52:]),b.model.predict(X[52:]));self.assertEqual(a.config,b.config)
        c=propose_placed(space,X[20:52],y[20:52]);self.assertTrue(np.isfinite(c.model.predict(X[52:])).all());self.assertEqual(before,space.laws)
    def test_nonfinite_row(self):
        X=np.arange(1.,25.)[:,None];A=np.log(X);y=A[:,0];law=((('log',0),1.),);base=Model([0],np.array([.2]),.1,np.inf)
        _,states=placed_paths(X,A,y,X[:0],A[:0],(law,),((1.,2.),),fit=True);m=PlacedModel(base,states[0],2,.7);V=np.array([[-1.],[5.],[10.]])
        p=m.predict(V);self.assertEqual(p[0],base.predict(V)[0]);np.testing.assert_allclose(p[1:],m.predict(V[1:]),atol=1e-10)
    def test_shared_paths(self):
        from .placedkernel import joint_paths
        from .metricspace import paths,GEOMETRIES
        rng=np.random.default_rng(72)
        for p in (4,64,560):
            X=rng.normal(size=(24,p));V=rng.normal(size=(8,p));A=X[:,:2]**2;W=V[:,:2]**2;y=rng.normal(size=24)
            args=(X,A,y,V,W,())
            for local in (False,True):
                ref=np.column_stack((paths(*args,GEOMETRIES),placed_paths(*args,localized=local)))
                np.testing.assert_array_equal(joint_paths(*args,GEOMETRIES,localized=local),ref)
    def test_local_metric_derivative(self):
        from scipy.special import expit
        # analytic pullback along a direction for z=x, a=(x0*x1, x1^2)
        x=np.array([.4,-.7]);v=np.array([.3,.9]);radius=2.;p=k=2
        def law(x):return np.array([x[0]*x[1],x[1]**2])
        a=law(x);da=np.array([v[0]*x[1]+x[0]*v[1],2*x[1]*v[1]])
        s=expit(a);raw=(1+2/radius)*(v@v)/p
        expected=2*raw+da@da/k+(2+x@x/p)*np.sum(s*(1-s)*da**2)/(4*k)
        Z=np.stack((x,x+1e-4*v));A=np.stack([law(q) for q in Z]);K=placed_kernel(parts(Z,Z),parts(A,A),A,A,radius)
        self.assertAlmostEqual((K[0,0]+K[1,1]-2*K[0,1])/1e-8,expected,delta=3e-4)
