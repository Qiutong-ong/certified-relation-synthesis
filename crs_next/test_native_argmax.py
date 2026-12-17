import unittest
from dataclasses import replace
from fractions import Fraction
from unittest.mock import patch
import numpy as np
from .certified_argmax import CertifiedArgmax
from .native_argmax import NativeCoordinateArgmax, NativeFullArgmax, TimedCoordinateArgmax
from .coordinate_argmax import coordinate_order


def exact(w,x):
    vals=[sum(Fraction(float(a))*Fraction(float(b)) for a,b in zip(row,x,strict=True)) for row in w]
    return vals.index(max(vals))


class NativeTests(unittest.TestCase):
    def test_independent_dyadic(self):
        rng=np.random.default_rng(25)
        for quotient in (False,True):
            # Finite random bit patterns cover normal/subnormal and extreme dynamic ranges.
            bits=rng.integers(0,2**32,size=(141,11),dtype='uint32')
            bits[(bits&0x7f800000)==0x7f800000] &= np.uint32(0x807fffff)
            w=bits.view('f')
            w[1]=w[0]
            qbits=rng.integers(0,2**32,size=(14,11),dtype='uint32')
            qbits[(qbits&0x7f800000)==0x7f800000] &= np.uint32(0x807fffff)
            qs=np.vstack((qbits.view('f'),np.zeros(11,'f'),np.full(11,np.finfo('f').max,'f'),np.full(11,np.finfo('f').smallest_subnormal,'f')))
            model=CertifiedArgmax(w,np.zeros(11),quotient=quotient)
            p=NativeCoordinateArgmax(model,np.arange(11),5,groups=3)
            f=NativeFullArgmax(model)
            expected=[exact(w,x) for x in qs]
            for result in (p.predict_batch(qs),f.predict_batch(qs),[p.predict(q) for q in qs]):
                self.assertEqual([i for i,_ in result],expected)
                for x,(i,r) in zip(qs,result):
                    self.assertTrue(model.verify_receipt(x,i,r))
                    self.assertTrue(p.verify_screened(x,i,r)[0])

    def test_first_tie_and_fused_frontier(self):
        w=np.zeros((512,8),'f'); w[3:5,0]=5; w[200,0]=4
        m=CertifiedArgmax(w,np.zeros(8),quotient=False)
        p=NativeCoordinateArgmax(m,np.arange(8),2,groups=2)
        x=np.ones(8,'f'); winner,r=p.predict(x)
        self.assertEqual(winner,3)
        self.assertLess(r.evaluated_rows,m.n)
        self.assertTrue(p.verify_screened(x,winner,r)[0])
        self.assertFalse(p.verify_screened(x,4,replace(r,winner=4))[0])
        self.assertFalse(p.verify_screened(x*2,winner,r)[0])

    def test_batch_and_permutation(self):
        rng=np.random.default_rng(42);w=rng.normal(size=(259,31)).astype('f');q=rng.normal(size=(67,31)).astype('f')
        m=CertifiedArgmax(w,np.zeros(31));p=NativeCoordinateArgmax(m,rng.permutation(31),13,groups=4)
        expected=[i for i,_ in m.predict_full_batch(q)]
        self.assertEqual([i for i,_ in p.predict_batch(q[::-1])],expected[::-1])
        self.assertEqual([i for i,_ in NativeFullArgmax(m).predict_batch(q)],expected)
        self.assertEqual(p.predict_batch(q[:0]),[])
        self.assertEqual(NativeFullArgmax(m).predict_batch(q[:0]),[])
        with self.assertRaises(ValueError):p.predict_batch([[np.nan]*31])
        with self.assertRaises(ValueError):NativeFullArgmax(m).predict_batch([[np.inf]*31])

    def test_compile_fallback(self):
        m=CertifiedArgmax(np.eye(4),np.zeros(4))
        with patch('crs_next.native_argmax._native',side_effect=OSError):
            p=NativeCoordinateArgmax(m,np.arange(4),2);f=NativeFullArgmax(m)
        q=np.eye(4)
        self.assertEqual([i for i,_ in p.predict_batch(q)],list(range(4)))
        self.assertEqual([i for i,_ in f.predict_batch(q)],list(range(4)))

    def test_timing_gate_short_lifetime(self):
        rng=np.random.default_rng(27);m=CertifiedArgmax(rng.normal(size=(140,10)),np.zeros(10));q=rng.normal(size=(20,10))
        p=TimedCoordinateArgmax(m,q[:10],q[10:],prefixes=(4,),lifetime=1)
        self.assertIsNone(p.plan)
        self.assertEqual([i for i,_ in p.predict_batch(q)],[i for i,_ in m.predict_full_batch(q)])

    def test_margin_nonnegative_total(self):
        # First coordinate is the sole winner/rival separator.
        w=np.array([[1,0,0],[-1,0,0],[0,0,0]],'f')
        m=CertifiedArgmax(w,np.zeros(3),quotient=False)
        q=np.array([[1,2,3],[-1,2,3]],'f')
        self.assertEqual(coordinate_order(m,q,objective='margin')[0],0)
