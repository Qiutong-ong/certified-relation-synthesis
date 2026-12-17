import unittest
import numpy as np
from .localtransfer import audit,bounded_step,approve,predict
class TestLocal(unittest.TestCase):
 def test_bound(self):
  r=np.random.default_rng(9)
  b,p=r.random((2,200,16))
  z=bounded_step(b,p,.02)
  self.assertTrue(np.all(np.maximum(z*z-b*b,(1-z)**2-(1-b)**2).mean(1)<=.02+1e-14))
 def test_audit(self):
  y=np.ones((40,2))
  self.assertTrue(audit(y,0*y,y,.02)['mse_pass'])
  self.assertFalse(audit(y,y,0*y,.02)['mse_pass'])
  self.assertFalse(audit(y,y,y,.02)['mse_pass'])
 def test_budget(self):
  self.assertFalse(approve([[4,4,4,4]]))
  self.assertTrue(approve([[3,3,3,3],[2,2,2,2]]))
  with self.assertRaises(ValueError):approve([[np.nan]])
 def test_prediction(self):
  r=np.random.default_rng(3)
  X=r.normal(size=(70,3))
  for q in (1,2):
   Y=X[:,:q]
   f=lambda v:predict(X[:40],Y[:40],X[40:60],Y[40:60],v)
   np.testing.assert_allclose(f(X[60:])[:1],f(X[60:61]),atol=1e-10)
 def test_invalid(self):
  y=np.ones((12,2))
  with self.assertRaises(ValueError):audit(2*y,y,y)
