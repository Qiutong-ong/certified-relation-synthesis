import unittest
import numpy as np
from .basiscompile import BasisBank
from .basisguard import fit_guarded_basis_transfer

class TestBasisGuard(unittest.TestCase):
    def test_outside_never_evaluates_polynomial(self):
        # x^8 would overflow; outside gate must not evaluate the polynomial.
        p=(('x',),('y',));b=BasisBank(scope='s',ports=p,max_degree=8);b.append([(0,)*8],[[1.]],source_id='a',scope='s',ports=p)
        X=np.linspace(-1,1,20)[:,None];Y=X**8
        m=fit_guarded_basis_transfer(b.snapshot(),(np.zeros((1,1)),np.zeros(1)),X[:12],Y[:12],X[12:],Y[12:],scope='s')
        x=np.array([[1e50],[2.],[-3.]])
        c=m.corrections(x,scope='s');np.testing.assert_array_equal(c[:,:,0],c[:,:,1]);self.assertTrue(np.isfinite(m.predict(x,scope='s')).all())
    def test_all_outside_and_scope(self):
        p=(('x',),('y',));b=BasisBank(scope='s',ports=p);b.append([(0,0)],[[1.]],source_id='a',scope='s',ports=p)
        X=np.linspace(2,4,20)[:,None];Y=2*X
        m=fit_guarded_basis_transfer(b.snapshot(),(np.array([[2.]]),np.zeros(1)),X[:12],Y[:12],X[12:],Y[12:],scope='s')
        self.assertIsNone(m.delta_fit);self.assertTrue(np.isfinite(m.predict(X,scope='s')).all());self.assertFalse(m.affine[0].flags.writeable)
        with self.assertRaises(ValueError):m.predict(X,scope='other')
