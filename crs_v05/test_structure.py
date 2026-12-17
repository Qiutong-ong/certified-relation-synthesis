import unittest
import numpy as np
from .synth import Search, solve, value
from .structure import _axis, _directions, evolve
from .regions import gates, repeated, fit_regions
from .stable import feature_matrix

class StructureTests(unittest.TestCase):
    def test_axis_export(self):
        rng=np.random.default_rng(23); x=rng.normal(size=(60,5)); ids=np.array([0,2,4]); a=np.array([.3,-.8,1.2]); mean=x[:,ids].mean(0); scale=x[:,ids].std(0)
        np.testing.assert_allclose(value(_axis(ids,mean,scale,a),x),((x[:,ids]-mean)/scale)@a,atol=1e-12)

    def test_directions_normalized_rank_deficient(self):
        rng=np.random.default_rng(31); x=rng.normal(size=(80,3)); x[:,2]=x[:,0]+x[:,1]; x-=x.mean(0); y=(x[:,0]-x[:,1])**2
        axes=_directions(x,y,y)
        self.assertTrue(axes)
        for a in axes:
            self.assertAlmostEqual(np.linalg.norm(x@a)/np.sqrt(len(x)),1.)
            self.assertTrue(np.isfinite(a).all())

    def test_exact_model_unchanged(self):
        rng=np.random.default_rng(39); x=rng.normal(size=(100,3)); y=2*x[:,0]+x[:,1]
        m=solve(x[:60],y[:60],x[60:80],y[60:80],mode='structural')
        np.testing.assert_allclose(m.predict(x[80:]),y[80:],atol=1e-8)

    def test_evolve_keeps_incumbent_or_clears_validation(self):
        rng=np.random.default_rng(19); x=rng.normal(size=(180,3)); y=(x[:,0]+x[:,1])**2+.1*rng.normal(size=180)
        s=Search(x[:100],y[:100],x[100:140],y[100:140]); s.pick([0],x[:140,0][None]); old=s.best[1].validation
        evolve(s)
        self.assertLessEqual(s.best[1].validation,old)
        self.assertTrue(np.isfinite(s.best[1].predict(x[140:])).all())
        actual=np.linalg.norm(s.best[1].predict(s.X[s.n:])-s.v)/s.scale/np.sqrt(len(s.v))
        self.assertAlmostEqual(actual,s.best[1].validation)

    def test_gate_products_exact(self):
        rng=np.random.default_rng(53); x=rng.normal(size=(90,3)); groups=gates(x); a,b=groups[:2]
        raw=feature_matrix(a+b,x)
        products=(raw[:len(a),None,:]*raw[None,len(a):,:]).reshape(len(a)*len(b),len(x))
        expected=feature_matrix([('*',p,q) for p in a for q in b],x)
        np.testing.assert_array_equal(products,expected)

    def test_cell_counts_preserve_missing_cells(self):
        x=np.array([[0,1],[0,3],[2,1],[2,3]]).repeat([3,4,5,2],axis=0)
        for rows in (x,x[x[:,0]==0],x[~((x[:,0]==2)&(x[:,1]==3))]):
            a,i=np.unique(rows[:,0],return_inverse=True); b,j=np.unique(rows[:,1],return_inverse=True)
            cells=np.bincount(i*len(b)+j,minlength=len(a)*len(b))
            prev=np.unique(rows,axis=0,return_counts=True)[1]
            self.assertEqual(bool(cells.min()>=3),bool(len(prev)==len(a)*len(b) and prev.min()>=3))
