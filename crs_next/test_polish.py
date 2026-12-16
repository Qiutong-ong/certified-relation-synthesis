"""Dev8 adversarial and regression checks independent of the fast certificate."""
import unittest
from dataclasses import replace
from fractions import Fraction
from unittest.mock import patch
import numpy as np
from .certified_argmax import CertifiedArgmax, _dyadic
from .certified_wide import CertifiedWide
from .risk import certify, LadderGate
from .wide import PeriodicWide
from crs_v05 import Model, Bank


def oracle(w,x):
    xx=list(map(lambda a:Fraction(float(a)),x))
    return max(range(len(w)),key=lambda i:(sum(Fraction(float(a))*b for a,b in zip(w[i],xx)),-i))


class PolishTests(unittest.TestCase):
    def test_common_mode_exact_transform(self):
        r=np.random.default_rng(501); w=(1000+r.normal(size=(257,24))).astype('f');x=r.normal(size=24).astype('f')
        c=CertifiedArgmax(w,x)
        self.assertGreater(np.count_nonzero(c.gauge),0)
        for i,j in [(0,0),(7,12),(100,23)]:
            self.assertEqual(Fraction(float(w[i,j])),Fraction(float(c.w[i,j]))+Fraction(float(c.gauge[j])))
        self.assertEqual(c.predict(x)[0],oracle(w,x))
        self.assertLessEqual(c.w.nbytes,w.nbytes)

    def test_unsafe_shift_rejected(self):
        w=np.array([[1e30,1],[1e30,2],[1e-30,3]],'f');x=np.array([1,1],'f');c=CertifiedArgmax(w,x)
        for i in range(len(w)):
            for j in range(w.shape[1]):
                self.assertEqual(Fraction(float(w[i,j])),Fraction(float(c.w[i,j]))+Fraction(float(c.gauge[j])))
        self.assertEqual(c.predict(x)[0],oracle(w,x))

    def test_cascade_and_extreme(self):
        r=np.random.default_rng(90); f=np.finfo('f')
        for mode in range(5):
            w=r.normal(size=(257,17)).astype('f');x=r.normal(size=17).astype('f')
            if mode==1: w*=f.tiny; x*=f.tiny
            if mode==2: w*=1e36;x*=1e36
            if mode==3: w[:,0]=1e20;w[:,1]=-1e20;x[:2]=1
            if mode==4: w=np.ldexp(w,r.integers(-140,100,w.shape)).astype('f');x=np.ldexp(x,r.integers(-140,100,x.shape)).astype('f')
            c=CertifiedArgmax(w,np.zeros(17,'f'),basis=r.uniform(-1,1,(17,3)).astype('f'))
            for v in [x,-x,np.zeros_like(x)]:
                expect=oracle(w,v); self.assertEqual(c.predict(v)[0],expect); self.assertEqual(c.full(v),expect)

    def test_dyadic(self):
        r=np.random.default_rng(23); bits=r.integers(0,2**32,2000,dtype='uint32');v=bits.view('f')
        for x,b in zip(v,bits):
            if np.isfinite(x): self.assertEqual(Fraction(_dyadic(b),2**149),Fraction(float(x)))

    def test_receipt_and_mutation(self):
        w=np.eye(3,dtype='f');x=np.array([1,2,3],'f');c=CertifiedArgmax(w,x);i,t=c.predict(x)
        self.assertTrue(c.verify_receipt(x,i,t));self.assertFalse(c.verify_receipt(x+1,i,t));self.assertFalse(c.verify_receipt(x,0,t))
        self.assertFalse(c.verify_receipt(x,i,replace(t,winner=0)))
        with self.assertRaises(AttributeError): c.w=np.zeros_like(w)
        with self.assertRaises(AttributeError): del c.model_id
        with self.assertRaises(ValueError): c.starts.setflags(write=True)

    def test_wide_receipt_and_plan(self):
        x=np.random.default_rng(25).normal(size=(1600,3)).astype('f');m=PeriodicWide().fit(x[:800],x[800:1200]);c=CertifiedWide(m)
        t=np.array([1200]);z=x[864:1200][None];y,receipt=c.predict(z,t,17,tolerance=.5)
        self.assertTrue(c.verify_receipt(z,t,y,receipt,17));self.assertFalse(c.verify_receipt(z,t,y+.01,receipt,17))
        with self.assertRaises(AttributeError): c.scale=np.ones(3)
        with self.assertRaises(ValueError): m.core.net.setflags(write=True)
        plan=m.core.compile_leads(np.ones((3,4),bool));m.core.links=m.core.links.copy()
        with self.assertRaises(ValueError): m.rollout(z,t,relation_gate=plan)

    def test_statistical_nan_fails_closed(self):
        p=np.full(100,.01);g=np.zeros(100,int);y=np.zeros(100,int)
        with patch('crs_next.risk.beta.isf',return_value=float('nan')):
            self.assertEqual(certify(p,g,y,{0:.1},.1),({0:1.0},False))
            gate=LadderGate(p,g,'m');self.assertFalse(gate.audit(p,g,y)[1])
        with self.assertRaises(ValueError): certify(p,g,y,{0.0:.1},.1)

    def test_model_and_library(self):
        np.testing.assert_array_equal(Model([0],np.array([.5]),0,0).predict([[2]]),[1])
        with self.assertRaises(ValueError): Model([0],np.array([]),0,0).predict([[2]])
        b=Bank();b.rules={'c':{'dependencies':['b']},'b':{'dependencies':['a']}}
        self.assertEqual(b.invalidate('a'),['a','b','c']);self.assertFalse(b.rules)
        b.rules={'a':{'columns':['b'],'nodes':[0]},'b':{'columns':['a'],'nodes':[0]}}
        with self.assertRaisesRegex(ValueError,'cyclic'): b.predict('a',{})
