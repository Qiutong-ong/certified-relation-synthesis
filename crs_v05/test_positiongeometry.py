import unittest
import numpy as np
from .positiongeometry import local_weight,cross_gate,propose_position,PositionModel,fold_distances
from .metricspace import parts,paths,MetricModel
from .splitspace import SplitLawSpace
from .synth import Model

class TestPositionGeometry(unittest.TestCase):
    def test_closed_form(self):
        rng=np.random.default_rng(24);D=rng.uniform(0,4,(9,14));d=rng.normal(size=(14,3));r=rng.normal(size=(14,1));c=d*r;q=d*d
        w=local_weight(D,c,q)
        self.assertTrue(((w>=0)&(w<=1)).all())
        for i,dist in enumerate(D):
            a=np.exp(-(dist-dist.min())/np.partition(dist,7)[7]);a*=8/a.sum();g=np.clip(c.sum(0)/q.sum(0),0,1)
            def loss(t):return (a[:,None]*(q*t*t-2*c*t)).sum(0)+4*q.mean(0)*(t-g)**2
            for t in np.linspace(0,1,101):self.assertTrue(np.all(loss(w[i])<=loss(t)+1e-12))
    def test_exclusion(self):
        f=np.repeat(np.arange(4),6);rng=np.random.default_rng(5);z=rng.normal(size=(24,3));dist=parts(z,z)[1];c=rng.normal(size=(24,2));q=np.ones_like(c)
        a,b=cross_gate(dist,c,q,f);v=c.copy();v[f==2]+=1000;u,w=cross_gate(dist,v,q,f)
        np.testing.assert_array_equal(a[f==2],u[f==2]);np.testing.assert_array_equal(b[f==2],w[f==2])
        a,b=cross_gate(dist,c,q,f,True);v[f==3]+=100;u,w=cross_gate(dist,v,q,f,True)
        np.testing.assert_array_equal(a[f<2],u[f<2]);np.testing.assert_array_equal(b[f<2],w[f<2]);self.assertTrue(np.all(a[f==0]==0))
    def test_two_regimes(self):
        z=np.r_[np.linspace(-4,-2,24),np.linspace(2,4,24)][:,None];r=(z[:,0]>0).astype(float);c=r[:,None];q=np.ones_like(c);f=np.arange(len(z))%4
        l,b=cross_gate(parts(z,z)[1],c,q,f)
        self.assertLess(np.mean((l[:,0]-r)**2),.5*np.mean((b[:,0]-r)**2))
    def test_replay_and_domain(self):
        X=np.arange(1.,25.)[:,None];A=np.log(X);y=np.log(X[:,0]);law=((('log',0),1.),)
        base=Model([0],np.array([.2]),.1,np.inf);_,states=paths(X,A,y,X[:0],A[:0],(law,),((1.,2.),),fit=True)
        m=PositionModel(MetricModel(base,states[0],2,1.),states[0][0],states[0][1],np.ones((24,1)),np.ones((24,1)))
        V=np.array([[-1.],[5.],[10.]]);p=m.predict(V);self.assertEqual(p[0],base.predict(V)[0]);np.testing.assert_allclose(p[1:],m.predict(V[1:]),atol=1e-10)
        np.testing.assert_allclose(m.weights(V[1:]),1.)
    def test_empty_bank_and_determinism(self):
        r=np.random.default_rng(7);X=r.normal(size=(50,6));y=np.sin(X[:,0]);s=SplitLawSpace(list('abcdef'))
        a=propose_position(s,X[:32],y[:32]);b=propose_position(s,X[:32],y[:32],use_history=False)
        np.testing.assert_array_equal(a.model.predict(X[32:]),b.model.predict(X[32:]));self.assertTrue(np.isfinite(a.model.predict(X[32:])).all())

    def test_shared_prediction(self):
        r=np.random.default_rng(71);X=r.normal(size=(40,20));A=X[:,:1]**2;y=A[:,0]+X[:,1];V=r.normal(size=(19,20));law=((('*',0,0),1.),)
        base=Model([1],np.array([.2]),.1,np.inf);_,states=paths(X,A,y,X[:0],A[:0],(law,),((1.,2.),),fit=True);state=states[0]
        idx=np.arange(0,len(X),2);c=r.normal(size=(len(idx),1));q=np.ones_like(c)
        m=PositionModel(MetricModel(base,state,2,1.),state[0][idx],state[1][idx],c,q,.6)
        n=PositionModel(m.metric,m.ref,m.ref_law,c,q,.6,idx)
        np.testing.assert_allclose(m.predict(V),n.predict(V),rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(n.predict(V[:1]),n.predict(V)[:1],atol=1e-12)
    def test_chronological_scaling(self):
        r=np.random.default_rng(17);X=r.normal(size=(24,5));A=X[:,:1]**2;f=np.repeat(np.arange(4),6)
        a=fold_distances(X,A,f,1.,True);X[f==3]*=1000;A[f==3]*=1000;b=fold_distances(X,A,f,1.,True)
        np.testing.assert_array_equal(a[f<3],b[f<3])
    def test_guarded_replay(self):
        from .metricspace import propose_metric
        r=np.random.default_rng(19);X=r.normal(size=(48,6));y=r.normal(size=48);s=SplitLawSpace(list('abcdef'))
        a=propose_metric(s,X[:32],y[:32]);b=propose_position(s,X[:32],y[:32],mode='guarded')
        if b.route!='local':np.testing.assert_allclose(a.model.predict(X[32:]),b.model.predict(X[32:]),atol=1e-12)
