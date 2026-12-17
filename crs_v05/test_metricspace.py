import unittest
import numpy as np
from .metricspace import paths,standard,parts,kernel,center,propose_metric,MetricModel,PENALTIES
from .splitspace import SplitLawSpace
from .synth import Model

class TestMetricSpace(unittest.TestCase):
    def test_direct_dual(self):
        r=np.random.default_rng(33);X=r.normal(size=(30,128));V=r.normal(size=(12,128));A=X[:,0:2]**2;W=V[:,0:2]**2;y=r.normal(size=30)
        x,v,*_=standard(X,V);a,w,*_=standard(A,W);g=(1.,.5)
        K=kernel(parts(x,x),parts(a,a),g);T=kernel(parts(v,x),parts(w,a),g);K,T=center(K,T)
        self.assertGreater(np.linalg.eigvalsh(K).min(),-1e-10)
        ref=np.column_stack([y.mean()+T@np.linalg.solve(K+len(y)*p*np.eye(len(y)),y-y.mean()) for p in PENALTIES])
        np.testing.assert_allclose(paths(X,A,y,V,W,(),(g,)),ref,atol=1e-10,rtol=1e-10)
    def test_model_replay(self):
        r=np.random.default_rng(89);X=r.normal(size=(30,5));V=r.normal(size=(10,5));A=X[:,0:1]**2;W=V[:,0:1]**2;y=X[:,0]**2
        law=((('*',0,0),1.),)
        base=Model([0],np.array([.2]),.1,np.inf)
        p,states=paths(X,A,y,V,W,(law,),((1.,2.),),fit=True)
        model=MetricModel(base,states[0],2,.7)
        np.testing.assert_allclose(model.predict(V),.3*base.predict(V)+.7*p[:,2],atol=1e-10)
        np.testing.assert_allclose(model.predict(V[:1]),model.predict(V)[:1],atol=1e-10)
    def test_empty_bank_and_repeat(self):
        r=np.random.default_rng(9);X=r.normal(size=(50,6));y=np.sin(X[:,0]);s=SplitLawSpace(list('abcdef'))
        a=propose_metric(s,X[:32],y[:32]);b=propose_metric(s,X[:32],y[:32],use_history=False)
        np.testing.assert_array_equal(a.model.predict(X[32:]),b.model.predict(X[32:]));self.assertTrue(np.isfinite(a.model.predict(X[32:])).all())
    def test_history_frozen(self):
        r=np.random.default_rng(12);X=r.normal(size=(70,8));y=X[:,0]*X[:,1];s=SplitLawSpace([str(i) for i in range(8)])
        self.assertTrue(s.remember(Model([('*',0,1)],np.array([1.]),0.,0.),X[:20],y[:20],max_error=.01));before=s.laws
        a=propose_metric(s,X[20:52],y[20:52]);self.assertEqual(before,s.laws);self.assertTrue(np.isfinite(a.model.predict(X[52:])).all())

    def test_invalid_law_row_fallback(self):
        X=np.arange(1.,25.)[:,None];A=np.log(X);y=np.log(X[:,0]);law=((('log',0),1.),)
        base=Model([0],np.array([.2]),.1,np.inf)
        _,states=paths(X,A,y,X[:0],A[:0],(law,),((1.,2.),),fit=True)
        model=MetricModel(base,states[0],2,.7)
        V=np.array([[-1.],[5.],[10.]])
        p=model.predict(V);self.assertEqual(p[0],base.predict(V)[0]);np.testing.assert_allclose(p[1:],model.predict(V[1:]),atol=1e-10)
