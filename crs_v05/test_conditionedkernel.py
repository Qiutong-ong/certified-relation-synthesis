import unittest
import numpy as np
from .conditionedkernel import (port_bank,prior_weights,expanded,overlap,port_weights,conditioned_paths,ConditionedModel,propose_conditioned)
from .metricspace import parts,standard,center,PENALTIES,propose_metric
from .placedkernel import placed_kernel,placed_paths,gates
from .splitspace import SplitLawSpace
from .synth import Model

class TestConditionedKernel(unittest.TestCase):
    def test_psd_and_unit_diagonal(self):
        rng=np.random.default_rng(815)
        for k in (1,3,12):
            a=rng.normal(size=(32,k));G=port_bank(a);z=rng.normal(size=(32,4));l,d=parts(z,z);r=l+np.exp(-d/2);B=r+parts(a,a)[0]
            for learned in (True,False):
                w=port_weights(1+r,B,G,rng.normal(size=32),learned);S=overlap(G,G,w);K=B+(1+r)*S
                self.assertAlmostEqual(w.sum(),1.);self.assertTrue((w>0).all());np.testing.assert_allclose(S.diagonal(),1.,atol=1e-14);self.assertGreater(np.linalg.eigvalsh(K).min(),-1e-10)
                F=G*np.sqrt(expanded(w));np.testing.assert_allclose(S,F@F.T,atol=1e-14)
    def test_entropy_update(self):
        rng=np.random.default_rng(82);a=rng.normal(size=(30,2));G=port_bank(a);z=rng.normal(size=(30,4));l,d=parts(z,z);r=l+np.exp(-d/2);P=1+r;B=r+parts(a,a)[0];y=rng.normal(size=30);w0=prior_weights(2)
        K=B+P*overlap(G,G,w0);Kc,_=center(K,K);alpha=np.linalg.solve(Kc+3*np.eye(30),y-y.mean());v=G*alpha[:,None];q=np.sum(v*(P@v),0);q=np.r_[q[0],q[1:].reshape(-1,2).sum(1)];scale=w0@abs(q)
        w=port_weights(P,B,G,y);score=lambda w:q@w-scale*np.sum(w*np.log(w/w0))
        self.assertGreaterEqual(score(w),score(w0)-1e-12)
        # gradient of centered regularized dual objective
        direction=w-w0;eps=1e-5
        def obj(w):
            K=B+P*overlap(G,G,w);Kc,_=center(K,K);r=y-y.mean();return r@np.linalg.solve(Kc+3*np.eye(30),r)
        self.assertAlmostEqual((obj(w0+eps*direction)-obj(w0-eps*direction))/(2*eps),-q@direction,delta=1e-7)
    def test_replay_and_query_isolation(self):
        rng=np.random.default_rng(86);X=rng.normal(size=(32,4));V=rng.normal(size=(13,4));A=X[:,0:1]**2;W=V[:,0:1]**2;y=X[:,0]**2+rng.normal(size=32)*.1;law=((('*',0,0),1.),)
        p,states=conditioned_paths(X,A,y,V,W,(law,),geoms=((1.,2.),),fit=True)
        _,empty=conditioned_paths(X,A,y,X[:0],A[:0],(law,),geoms=((1.,2.),),fit=True)
        np.testing.assert_array_equal(states[0][-2],empty[0][-2]);np.testing.assert_array_equal(states[0][-3],empty[0][-3]);np.testing.assert_array_equal(states[0][-4],empty[0][-4])
        m=ConditionedModel(Model([0],np.array([0.]),0.,0.),states[0],1,1.)
        np.testing.assert_allclose(p[:,1],m.predict(V),atol=1e-10);np.testing.assert_allclose(m.predict(V[:1]),m.predict(V)[:1],atol=1e-10)
        x,a,m0,s,am,ass,laws,g,c,b,coef,ym,w,G=states[0];l,d=parts(x,x);r=l+np.exp(-d/2);K=r+parts(a,a)[0]+(1+r)*overlap(G,G,w);v=(V-m0)/s;av=(W-am)/ass;l,d=parts(v,x);r=l+np.exp(-d/2);T=r+parts(av,a)[0]+(1+r)*overlap(port_bank(av),G,w);K,T=center(K,T)
        ref=np.column_stack([y.mean()+T@np.linalg.solve(K+len(y)*q*np.eye(len(y)),y-y.mean()) for q in PENALTIES]);np.testing.assert_allclose(p,ref,atol=1e-10)
    def test_legacy_without_history(self):
        rng=np.random.default_rng(99);X=rng.normal(size=(40,4));y=X[:,0]**2;space=SplitLawSpace(list('abcd'))
        a=propose_metric(space,X[:24],y[:24]);b=propose_conditioned(space,X[:24],y[:24]);np.testing.assert_array_equal(a.model.predict(X[24:]),b.model.predict(X[24:]));self.assertEqual(a.config,b.config)
    def test_placed_cache_and_radius(self):
        rng=np.random.default_rng(88);x=rng.normal(size=(22,4));a=rng.normal(size=(22,2));l,d=parts(x,x);h,e=parts(a,a);S=gates(a)@gates(a).T
        for r in (.5,2.):np.testing.assert_array_equal(placed_kernel((l,d),(h,e),a,a,r,overlap=S),l+h+np.exp(-d/r)+S*(1+l+np.exp(-d/r)))
        for r in (0.,-1.,np.nan,np.inf):
            with self.assertRaises(ValueError):placed_kernel((l,d),(h,e),a,a,r)
