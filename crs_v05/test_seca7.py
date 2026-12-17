"""Regression tests for sufficient-statistic fitting and compact proposals."""
import unittest
from unittest.mock import patch
import numpy as np
from .synth import Search,solve,value
from .stable import _NestedFit
from .compact import _sparse_directions,_transfer,evolve_compact
from .regions import interaction_moments


class Seca7Tests(unittest.TestCase):
    def test_interaction_moments_match_explicit_pairs(self):
        rng=np.random.default_rng(608)
        raw=np.tanh(rng.normal(size=(16,193))); residual=rng.normal(size=193); reg=.002*len(residual)
        fast=interaction_moments(raw,residual,reg)
        expected=np.empty_like(fast)
        for i in range(len(raw)):
            for j in range(len(raw)):
                z=raw[i]*raw[j]; z-=z.mean()
                slopes=[(z[h::2]@residual[h::2])/np.sqrt((z[h::2]**2).sum()+reg) for h in (0,1)]
                expected[i,j]=slopes[0]*slopes[1]
        np.testing.assert_allclose(fast,expected,rtol=1e-12,atol=1e-12)

    def test_grouped_matches_original_objective(self):
        rng=np.random.default_rng(91)
        x=rng.normal(size=(50,9)); x=np.repeat(x,6,axis=0); rng.shuffle(x)
        y=x@rng.normal(size=9)+rng.normal(size=len(x))
        v=rng.normal(size=(40,9)); target=v@rng.normal(size=9)
        a=Search(x,y,v,target); b=Search(x,y,v,target)
        b._grouped_checked=True
        nodes=list(range(9)); z=np.vstack((x,v)).T
        a.pick(nodes,z); b.pick(nodes,z)
        self.assertIsNotNone(a._grouped_fit)
        # Compare explicit compressed and uncompressed fit independent of
        # whether the validation target selects either candidate.
        first,inv,root,t=a._grouped_fit
        m=x.mean(0)
        w=np.linalg.lstsq((x[first]-m)*root[:,None],t,rcond=1e-11)[0]
        ref=np.linalg.lstsq(x-m,y-y.mean(),rcond=1e-11)[0]
        np.testing.assert_allclose(w,ref,rtol=1e-11,atol=1e-11)
        np.testing.assert_allclose(a.best[1].predict(v),b.best[1].predict(v),atol=1e-10)

    def test_nonfunctional_features_fall_back(self):
        rng=np.random.default_rng(92)
        x=np.repeat(rng.normal(size=(30,8)),8,axis=0); y=rng.normal(size=len(x)); v=rng.normal(size=(30,8))
        z=np.vstack([x,v]).T.copy(); z[0,0]+=1
        val=rng.normal(size=len(v)); a=Search(x,y,v,val); b=Search(x,y,v,val); b._grouped_checked=True
        a.pick(list(range(8)),z); b.pick(list(range(8)),z)
        self.assertIsNotNone(a._grouped_fit)
        self.assertEqual(a.best[1].validation,b.best[1].validation)

    def test_factor_acceptance_matches_full_least_squares(self):
        rng=np.random.default_rng(940)
        x=rng.normal(size=(250,6)); y=x@np.arange(1.,7.)+.03*rng.normal(size=len(x))
        a=Search(x[:180],y[:180],x[180:],y[180:]); b=Search(x[:180],y[:180],x[180:],y[180:]); f=_NestedFit(a)
        with patch.object(a,'pick', wraps=a.pick) as full:
            for j in range(6):
                f.append(j,x[:,j]); b.pick(list(range(j+1)),x[:,:j+1].T)
                np.testing.assert_allclose(a.best[1].predict(x),b.best[1].predict(x),atol=1e-10)
            self.assertLess(full.call_count,6)

    def test_factor_rank_deficiency_falls_back(self):
        rng=np.random.default_rng(117); x=rng.normal(size=(80,3)); x[:,2]=x[:,0]+x[:,1]; y=x[:,0]+x[:,1]
        a=Search(x[:60],y[:60],x[60:],y[60:]); f=_NestedFit(a)
        for j in range(3): f.append(j,x[:,j])
        self.assertTrue(f.disabled)
        np.testing.assert_allclose(a.best[1].predict(x),y,atol=1e-10)

    def test_sparse_directions_and_transfer(self):
        rng=np.random.default_rng(82); z=rng.normal(size=(100,12)); y=(z[:,0]+z[:,1])**2
        a=np.arange(0,100,2); b=np.arange(1,100,2)
        directions=_sparse_directions(z[a],y[a]); self.assertTrue(directions)
        for d in directions:
            self.assertLessEqual(np.count_nonzero(d),4)
            self.assertAlmostEqual(np.linalg.norm(z[a]@d)/np.sqrt(len(a)),1)
        self.assertGreater(_transfer(y,y,a,b),0)
        opposite=y.copy(); opposite[b]*=-1
        self.assertEqual(_transfer(y,opposite,a,b),-np.inf)

    def test_compact_exact_fit_preserved_and_guard(self):
        rng=np.random.default_rng(101); x=rng.normal(size=(160,4)); y=2*x[:,0]+x[:,1]
        m=solve(x[:100],y[:100],x[100:130],y[100:130],mode='compact')
        np.testing.assert_allclose(m.predict(x[130:]),y[130:],atol=1e-8)
        y=(x[:,0]+x[:,1])**2+.02*rng.normal(size=len(x)); s=Search(x[:100],y[:100],x[100:130],y[100:130]); s.pick([0],x[:130,0][None]); base=s.best[1]
        evolve_compact(s); self.assertLessEqual(s.best[1].validation,base.validation); self.assertLessEqual(len(s.best[1].nodes)-len(base.nodes),1)
        self.assertTrue(np.isfinite(s.best[1].predict(x[130:])).all())
