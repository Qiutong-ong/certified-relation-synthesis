import unittest
from fractions import Fraction
import numpy as np
from . import (CertifiedWide, CertifiedArgmax, PeriodicWide, Evidence,
               Obligation, compose, audit_fixed_policy)


class LedgerTests(unittest.TestCase):
    def test_type_and_scope(self):
        args=dict(reference='model',metric='error',scope='input',tolerance=.2)
        exact=Obligation('model','error','input',Evidence.EXACT,0)
        self.assertTrue(exact.permits(**args))
        empirical=Obligation('model','error','input',Evidence.EMPIRICAL,0)
        self.assertFalse(empirical.permits(**args))
        self.assertFalse(exact.permits(**dict(args,scope='changed')))
        self.assertFalse(exact.permits(**dict(args,reference='refit')))
        with self.assertRaises(ValueError): Obligation('m','e','s',Evidence.EXACT,.1)
        with self.assertRaises(ValueError): Obligation('m','e','s',Evidence.STATISTICAL,.1,.05)
        with self.assertRaises(ValueError): exact.permits(**dict(args,tolerance=float('nan')))

    def test_composition(self):
        a=Obligation('a','e','s',Evidence.BOUNDED,.1)
        b=Obligation('b','e','s',Evidence.STATISTICAL,.2,.05,('iid',))
        c=compose([a,b],reference='out',metric='e',scope='s',gains=[2,3],proof='hybrid telescope')
        self.assertGreaterEqual(c.bound,.8);self.assertGreaterEqual(c.failure,.05)
        self.assertEqual(c.kind,Evidence.STATISTICAL)
        self.assertFalse(c.permits(reference='out',metric='e',scope='s',tolerance=1,failure=.06))
        self.assertTrue(c.permits(reference='out',metric='e',scope='s',tolerance=1,failure=.06,accepted_assumptions=c.assumptions))
        self.assertEqual(compose([a,Obligation('b','e','s',Evidence.EMPIRICAL,0)],reference='out',metric='e',scope='s',gains=[1,0],proof='test').kind,Evidence.EMPIRICAL)
        with self.assertRaises(ValueError): compose([a],reference='out',metric='e',scope='wrong',gains=[1],proof='proof')

    def test_transport(self):
        a=Obligation('m','e','old',Evidence.EXACT,0)
        b=a.transport(scope='new',radius=.2,sensitivity=3)
        self.assertGreaterEqual(b.bound,.6);self.assertEqual(b.scope,'new')
        self.assertFalse(b.permits(reference='m',metric='e',scope='new',tolerance=1))
        self.assertTrue(b.permits(reference='m',metric='e',scope='new',tolerance=1,accepted_assumptions=b.assumptions))

    def test_statistical_adapter(self):
        p=np.full(400,.01);g=np.repeat([1,2],200);y=np.zeros(400,int)
        a,u,n=audit_fixed_policy(p,g,y,{1:.1,2:.1},model_id='m',population_id='pop')
        self.assertEqual(a.kind,Evidence.STATISTICAL);self.assertEqual(n,{1:200,2:200})
        self.assertFalse(a.permits(reference=a.reference,metric=a.metric,scope='pop',tolerance=.1))
        self.assertTrue(a.permits(reference=a.reference,metric=a.metric,scope='pop',tolerance=.1,failure=.05,accepted_assumptions=a.assumptions))
        b,_,_=audit_fixed_policy(p,g,y,{1:.1,2:.1,3:.1},model_id='m',population_id='pop')
        self.assertEqual(b.bound,1.)


class ArgmaxTests(unittest.TestCase):
    @staticmethod
    def independent(w,x):
        xs=[Fraction(float(a)) for a in x]
        return max(range(len(w)),key=lambda i:(sum(Fraction(float(a))*b for a,b in zip(w[i],xs)),-i))

    def test_random_and_shift(self):
        r=np.random.default_rng(22);w=r.normal(size=(97,19)).astype('f');a=r.normal(size=19).astype('f');c=CertifiedArgmax(w,a,block=7)
        for s in [0,1e-5,.001,.01,.1,1,10,100]:
            x=a+s*r.normal(size=19).astype('f');i,rec=c.predict(x)
            self.assertEqual(i,self.independent(w,x));self.assertEqual(rec.obligation.kind,Evidence.EXACT)
        self.assertLess(c.predict(a)[1].evaluated_rows,len(w))

    def test_subspace_transport(self):
        r=np.random.default_rng(71);w=r.normal(size=(193,24)).astype('f')
        B=np.linalg.qr(r.normal(size=(24,3)))[0].astype('f')
        a=r.normal(size=24).astype('f');history=a+r.normal(size=(40,3))@B.T
        c=CertifiedArgmax.from_queries(w,history,rank=3,block=8)
        plain=CertifiedArgmax(w,a,block=8)
        used=[];old=[]
        for noise in [0,.001,.01,.1,1,10]:
            x=(a+10*B@r.normal(size=3)+noise*r.normal(size=24)).astype('f')
            i,rec=c.predict(x);self.assertEqual(i,self.independent(w,x))
            used.append(rec.evaluated_rows);old.append(plain.predict(x)[1].evaluated_rows)
        self.assertLess(sum(used),sum(old))

    def test_adversarial_basis_and_scales(self):
        r=np.random.default_rng(819)
        for case in range(36):
            w=np.ldexp(r.uniform(-1,1,(31,12)),r.integers(-140,125,(31,12))).astype('f')
            a=np.ldexp(r.uniform(-1,1,12),r.integers(-140,125,12)).astype('f')
            b=r.uniform(-1,1,(12,3)).astype('f') # need not be orthogonal
            c=CertifiedArgmax(w,a,basis=b,block=5)
            for x in [a, np.zeros(12,'f'), np.ldexp(r.uniform(-1,1,12),r.integers(-140,125,12)).astype('f')]:
                self.assertEqual(c.predict(x)[0],self.independent(w,x))

    def test_exact_ties_and_cancellation(self):
        w=np.array([[1e20,1,-1e20],[1e20,2,-1e20],[1e20,2,-1e20]],'f');x=np.ones(3,'f')
        c=CertifiedArgmax(w,x,block=1);i,r=c.predict(x)
        self.assertEqual(i,1);self.assertGreater(r.rational_rows,0)
        self.assertEqual(c.full(x),1)
        self.assertEqual(c.predict(np.zeros(3,'f'))[0],0)

    def test_extreme_and_frozen(self):
        f=np.finfo('f');r=np.random.default_rng(8);w=r.choice([-f.max,f.max,f.smallest_subnormal,0],(25,8)).astype('f');a=r.choice([-f.max,0,f.max],8).astype('f')
        c=CertifiedArgmax(w,a,block=4);expected=self.independent(w,a)
        w[:]=0;self.assertEqual(c.predict(a)[0],expected)
        with self.assertRaises(ValueError): c.w.setflags(write=True)
        with self.assertRaises(ValueError): c.predict(np.full(8,np.nan))


class WideCertificateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r=np.random.default_rng(123);x=r.normal(size=(2200,12)).astype('f');x[:,2]+=np.roll(x[:,0],5)
        cls.m=PeriodicWide().fit(x[:1100],x[1100:1700]);cls.c=CertifiedWide(cls.m)
        cls.t=np.arange(1700,2100,96);cls.z=x[cls.t[:,None]+np.arange(-336,0)]

    def test_budgets_shifts_horizons(self):
        nskip=0
        for h in [1,23,24,25,65,96]:
            for s in [1,5,100]:
                z=self.z.copy();z[:,:,0]*=s;z[:,:,1]+=s-1
                f=self.c.full(z,self.t,h)
                for e in [0,1e-15,.01,.2,1,5,100]:
                    y,r=self.c.predict(z,self.t,h,tolerance=e)
                    self.assertLessEqual(np.max(abs(y-f)),r.obligation.bound)
                    self.assertLessEqual(r.obligation.bound,e)
                    self.assertLessEqual(r.skipped,r.tiles);nskip+=r.skipped
        self.assertGreater(nskip,0)

    def test_legacy_and_snapshot(self):
        f=self.c.full(self.z,self.t)
        old=PeriodicWide.rollout(self.m,self.z,self.t)
        np.testing.assert_allclose(f,old,atol=3e-6,rtol=3e-6)
        m=CertifiedWide(self.m);self.assertEqual(m.model_id,self.c.model_id)
        with self.assertRaises(ValueError): m.net.setflags(write=True)
        y,r=m.predict(self.z,self.t,tolerance=1)
        z=self.z.copy();z[0,0,0]+=1
        self.assertNotEqual(r.query_id,m.predict(z,self.t,tolerance=1)[1].query_id)
        with self.assertRaises(ValueError): m.predict(self.z,self.t,97,tolerance=1)
        with self.assertRaises(ValueError): m.predict(self.z*1e20,self.t,tolerance=1)
