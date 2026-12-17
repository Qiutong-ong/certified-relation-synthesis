import unittest
import numpy as np
from .observationquotient import compile_observations, reference_weights, learned_relation_geometry


class ObservationQuotientTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(91)
        A=self.rng.normal(size=(12,12)); self.C=A@A.T+.2*np.eye(12); self.T=np.array([2,8,11])

    def test_prefix_and_order_equivalence(self):
        for budget in (0,1,5,9):
            p=compile_observations(self.C,self.T,budget)
            q=compile_observations(self.C,self.T,budget,order=p.order)
            o=self.rng.normal(size=(17,budget)); b=tuple(range(budget,-1,-1))+(0,)
            ref=np.stack([o[:,:j]@w for j,w in zip(b,reference_weights(self.C,self.T,p.order,b))],axis=1)
            np.testing.assert_allclose(p.predict(o,b),ref,atol=2e-12,rtol=1e-12)
            np.testing.assert_allclose(q.predict(o,b),ref,atol=2e-12,rtol=1e-12)
            np.testing.assert_allclose(q.variance,p.variance,atol=2e-12)

    def test_greedy_maximum_trace_gain(self):
        p=compile_observations(self.C,self.T,9); cov=self.C.copy(); pool=set(range(12))-set(self.T)
        for i,j in enumerate(p.order):
            gain={k:np.sum(cov[self.T,k]**2)/cov[k,k] for k in pool}
            self.assertAlmostEqual(gain[j],max(gain.values()),places=10)
            cov-=np.outer(cov[:,j],cov[j,:])/cov[j,j]; pool.remove(j)
            np.testing.assert_allclose(p.variance[i+1],np.diag(cov)[self.T],atol=1e-11)

    def test_conditional_ellipsoid_bound_and_attainment(self):
        C=self.C; T=self.T; p=compile_observations(C,T,5); L=np.linalg.cholesky(C)
        u=self.rng.normal(size=(200,12)); u/=np.linalg.norm(u,axis=1)[:,None]; z=u@L.T
        for m in (0,1,3,5):
            lo,hi=p.ellipsoid_interval(z[:,p.order[:m]],1.00000001)
            self.assertTrue(np.all(z[:,T]>=lo-1e-12));self.assertTrue(np.all(z[:,T]<=hi+1e-12))
        # Construct a point attaining the exact single-target support bound.
        S=p.order; x=z[0,S]; B=C[np.ix_(S,S)]; v=np.linalg.solve(B,x)
        center=C[:,S]@v; res=C-C[:,S]@np.linalg.solve(B,C[S,:]); energy=x@v
        for t in T:
            extremal=center+np.sqrt((1-energy)/res[t,t])*res[:,t]
            self.assertAlmostEqual(extremal@np.linalg.solve(C,extremal),1,places=10)
            lo,hi=p.ellipsoid_interval(x[None,:],1.)
            self.assertAlmostEqual(extremal[t],hi[0,list(T).index(t)],places=10)

    def test_conformal_rank(self):
        p=compile_observations(self.C,self.T,4); o=self.rng.normal(size=(19,4)); y=self.rng.normal(size=(19,3)); b=(1,2,4)
        scores=np.max(np.abs(y[:,None,:]-p.predict(o,b))/np.sqrt(p.variance[list(b)])[None,:,:],axis=(1,2))
        self.assertEqual(p.calibrate(o,y,b,.1),np.sort(scores)[17])
        self.assertTrue(np.isinf(p.calibrate(o[:1],y[:1],b,.1)))

    def test_reject_invalid(self):
        with self.assertRaises(ValueError): compile_observations(self.C,self.T,2,order=[2,1])
        with self.assertRaises(ValueError): compile_observations(self.C,self.T,2,order=[1,1])
        with self.assertRaises(np.linalg.LinAlgError): compile_observations(-self.C,self.T,2)
        p=compile_observations(self.C,self.T,2)
        with self.assertRaises(ValueError): p.predict([[np.nan,1]],(2,))
        with self.assertRaises(ValueError): p.ellipsoid_interval([[100.,100.]],1.)
        with self.assertRaises(ValueError): p.order[0]=4

    def test_relation_geometry(self):
        x=self.rng.normal(size=(50,15)); x[:,0]=0; x[:,1]=x[:,2]
        C=learned_relation_geometry(x)
        np.testing.assert_allclose(C,C.T,atol=1e-12);np.testing.assert_allclose(np.diag(C),1.,atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(C).min(),0)
        p=compile_observations(C,[0,1],3); self.assertTrue(np.isfinite(p.predict(x[:,p.order],(3,))).all())


class ObservationOptimizationTests(unittest.TestCase):
    def test_reference_geometry_and_path(self):
        from crs_next import observation_reference27 as old
        rng=np.random.default_rng(2801)
        for p,n,k in ((8,16,2),(17,80,8),(64,130,12)):
            z=rng.normal(size=(n,p))
            z[:,0]=0;z[:,1]=z[:,2];z[:,3]=z[:,2]+1e-9*rng.normal(size=n)
            a=old.learned_relation_geometry(z,k);b=learned_relation_geometry(z,k)
            np.testing.assert_allclose(a,b,atol=2e-12,rtol=2e-12)
            T=np.arange(min(3,p-1));m=min(10,p-len(T))
            u=old.compile_observations(a,T,m);v=compile_observations(b,T,m)
            np.testing.assert_array_equal(u.order,v.order)
            np.testing.assert_allclose(u.variance,v.variance,atol=2e-12)
            o=z[:,u.order];budgets=tuple(range(m+1))
            np.testing.assert_allclose(u.predict(o,budgets),v.predict(o,budgets),atol=3e-12)

    def test_exact_tie_and_tiny_scores(self):
        from crs_next import observation_reference27 as old
        for eps in (0.,1e-14,1e-8):
            C=np.eye(5);C[0,1:]=eps;C[1:,0]=eps
            a=old.compile_observations(C,[0],4);b=compile_observations(C,[0],4)
            np.testing.assert_array_equal(a.order,b.order)
            np.testing.assert_array_equal(a.variance,b.variance)

    def test_sparse_checkpoint_suffix(self):
        from crs_next import observation_reference27 as old
        rng=np.random.default_rng(2802);A=rng.normal(size=(32,32));C=A@A.T+.1*np.eye(32)
        p=compile_observations(C,[0,1,2],24);q=old.compile_observations(C,[0,1,2],24,order=p.order)
        o=rng.normal(size=(55,24));budgets=(0,2,0,7,2)
        np.testing.assert_allclose(p.predict(o,budgets),q.predict(o,budgets),atol=2e-12)
        np.testing.assert_allclose(p.predict(o,budgets),p.predict(o[:,:7],budgets),atol=2e-12)
        np.testing.assert_array_equal(p.predict(o,(0,)),np.zeros((55,1,3)))
        with self.assertRaises(ValueError):p.predict(o,(25,))
        o[0,-1]=np.nan
        with self.assertRaises(ValueError):p.predict(o,(2,))

    def test_nonfinite_moments_and_bad_neighbor_count(self):
        with np.errstate(over='ignore',invalid='ignore'):
            with self.assertRaises(ValueError):learned_relation_geometry(np.full((5,3),1e200))
        with self.assertRaises(ValueError):learned_relation_geometry(np.ones((5,3)),1.5)

    def test_unresolved_direction_rejection(self):
        C=np.ones((3,3))+1e-14*np.eye(3)
        with self.assertRaises(ValueError):compile_observations(C,[0],2)
        with self.assertRaises(ValueError):compile_observations(C,[0],2,order=[1,2])
