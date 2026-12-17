import unittest
from itertools import combinations_with_replacement

import numpy as np
from .stable import feature_matrix, _NestedFit
from .synth import Search, value, solve
from .scale import exponent_lattice


class Learning(unittest.TestCase):
    def test_shared_ast_does_not_alias_numeric_literals(self):
        x = np.arange(12.).reshape(6, 2) + 1
        shared = ('+', 0, 1.0)
        nodes = [shared, ('*', shared, shared), ('+', 0.0, 1), ('+', 0, 1)]
        expected = np.stack([value(t, x) for t in nodes])
        np.testing.assert_array_equal(feature_matrix(nodes, x), expected)

    def test_lattice_exact_old_enumeration(self):
        for d, k in ((1, 5), (3, 5), (7, 3)):
            E = set()
            for j in range(1, k+1):
                for terms in combinations_with_replacement(range(2*d), j):
                    q = np.bincount(terms, minlength=2*d)
                    e = q[:d] - q[d:]
                    if abs(e).sum() == j and abs(e).max() <= 3:
                        E.add(tuple(e))
            self.assertEqual(exponent_lattice(d, k, 3), tuple(sorted(E)))

    def test_nested_fit_replay_and_rank_deficiency(self):
        rng = np.random.default_rng(92)
        x = rng.normal(size=(64, 5))
        x[:, 4] = x[:, 0] + x[:, 1]
        y = 2*x[:, 0] - 1.5*x[:, 1] + x[:, 2] + rng.normal(size=64)*0.2
        a = Search(x[:44], y[:44], x[44:], y[44:])
        b = Search(x[:44], y[:44], x[44:], y[44:])
        fit = _NestedFit(a)
        nodes = [0,1,2,4,3]
        for j, i in enumerate(nodes):
            fit.append(i,x[:,i]); b.pick(nodes[:j+1],x[:,nodes[:j+1]].T)
            self.assertAlmostEqual(a.best[1].validation,b.best[1].validation,places=10)
        self.assertTrue(fit.disabled)

    def test_adaptive_exact_and_nonfinite_rejection(self):
        rng=np.random.default_rng(102)
        x=rng.normal(size=(100,3)); y=3*x[:,0]-2*x[:,1]
        m=solve(x[:60],y[:60],x[60:80],y[60:80],mode='adaptive')
        np.testing.assert_allclose(m.predict(x[80:]),y[80:],atol=1e-8)
        self.assertTrue(np.isfinite(m.validation))
        with self.assertRaises(ValueError):
            solve(x[:60],y[:60],x[60:80],np.full(20,np.nan),mode='adaptive')

    def test_rank_one_moment_identity(self):
        rng=np.random.default_rng(571)
        A=rng.normal(size=(30,45)); y=rng.normal(size=45)
        q=A[4]/np.linalg.norm(A[4]); p=A@q; t=q@y
        for g in range(3):
            b,r,h=A[:,g::3],y[g::3],q[g::3]
            u=b@h; a=h@h
            cross=b@r-p*(h@r)-t*u+p*t*a
            energy=np.einsum('ij,ij->i',b,b)-2*p*u+p*p*a
            z=b-p[:,None]*h; v=r-t*h
            np.testing.assert_allclose(cross,z@v,atol=1e-12)
            np.testing.assert_allclose(energy,np.einsum('ij,ij->i',z,z),atol=1e-12)
