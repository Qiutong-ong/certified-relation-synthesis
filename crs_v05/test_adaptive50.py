import unittest
import numpy as np
from .adaptive50 import weights,predict
from .spatial50 import spatial_predict,operators

class TestAdaptive(unittest.TestCase):
    def test_shift(self):
        rng=np.random.default_rng(50)
        b=rng.normal(size=(62,6,6))
        mask=operators(6)[0]
        x,y=b[:,~mask],b[:,mask]
        def fit(x,y):return spatial_predict(x[:30],y[:30],x[30:46],y[30:46],x[46:],6)
        p,w,_=fit(x,y)
        self.assertAlmostEqual(sum(w),1)
        self.assertGreaterEqual(w.min(),0)
        np.testing.assert_allclose(fit(x+7,y+7)[0],p+7,atol=1e-8)
    def test_constant(self):
        x=np.ones((36,32))
        y=np.ones((36,4))
        p,w,Q=spatial_predict(x[:16],y[:16],x[16:32],y[16:32],x[32:],6)
        np.testing.assert_allclose(Q,1,atol=1e-10)
    def test_gain(self):
        y=np.ones((16,1))
        self.assertGreater(weights(np.stack((y,0*y),-1),y,[.5,.5])[0],.9)
    def test_no_query_influence(self):
        r=np.random.default_rng(1)
        x=r.normal(size=(66,3))
        y=x[:,:1]**2
        f=lambda v:predict(x[:40],y[:40],x[40:60],y[40:60],v)
        p,w=f(x[60:])
        a,v=f(x[60:61])
        np.testing.assert_allclose(a,p[:1])
        np.testing.assert_allclose(w,v)
    def test_invalid(self):
        with self.assertRaises(ValueError):operators(4)
    def test_rolling(self):
        from .errorforecast50 import next_mae
        y,w=next_mae(np.ones(65))
        self.assertAlmostEqual(y,1.)
        self.assertAlmostEqual(w.sum(),1.)
        with self.assertRaises(ValueError):next_mae(np.ones(25))
    def test_causal(self):
        from .errorforecast50 import stream
        a=np.random.default_rng(0).random(70)
        b=a.copy()
        b[58:]=100
        np.testing.assert_allclose([z[0] for z in stream(a,40)][:19],[z[0] for z in stream(b,40)][:19])
