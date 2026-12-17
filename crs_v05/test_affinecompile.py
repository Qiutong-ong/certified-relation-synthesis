import unittest
from fractions import Fraction as F
from dataclasses import FrozenInstanceError
import numpy as np
from .affinecompile import AffineAccumulator,compile_affine_history
from .multirelation import HistoricalRelations
from .invarianttransfer import MeanHistory

class AffineCompileTests(unittest.TestCase):
    def setUp(self):
        self.ports=(('x','z'),('y','u'));self.scope='domain';self.rng=np.random.default_rng(11)
    def acc(self,bounds=True):return AffineAccumulator(scope=self.scope,ports=self.ports,bounds=bounds)
    def add(self,a,A,b,i):return a.append(A,b,source_id=str(i),scope=self.scope,ports=self.ports)
    def test_incremental_and_snapshot(self):
        a=self.acc();M=[];x=self.rng.normal(size=(50,2))
        for i in range(50):
            A=self.rng.normal(size=(2,2));b=self.rng.normal(size=2);M.append(x@A+b);self.add(a,A,b,i)
            s=a.snapshot();np.testing.assert_allclose(s.predict(x),np.mean(M,0),atol=2e-14);self.assertEqual(s.count,i+1)
            if i==0:old=s;old_y=s.predict(x)
        np.testing.assert_array_equal(old.predict(x),old_y)
        with self.assertRaises(ValueError):old.A[0,0]=1
        with self.assertRaises(FrozenInstanceError):old.scope='other'
    def test_schema_and_atomicity(self):
        a=self.acc();self.add(a,np.eye(2),np.zeros(2),0);old=a.snapshot()
        for kwargs in [dict(source_id='0',scope=self.scope,ports=self.ports),dict(source_id='1',scope='other',ports=self.ports),dict(source_id='1',scope=self.scope,ports=(('z','x'),('y','u')))]:
            with self.assertRaises(ValueError):a.append(np.eye(2),np.zeros(2),**kwargs)
        self.assertEqual(old,a.snapshot())
        with self.assertRaises(ValueError):old.predict([[1,2]],scope='other')
        with self.assertRaises(ValueError):old.predict([[np.nan,0]])
    def test_exact_rational_enclosure(self):
        models=[];a=self.acc();x=self.rng.normal(size=(5,2))
        for i in range(17):
            m=HistoricalRelations(self.rng.normal(size=2),np.array([self.rng.uniform(.01,2),np.inf if i%3==0 else self.rng.uniform(.01,2)]),self.rng.normal(size=(2,2)),self.rng.normal(size=2));models.append(m);a.append_history(m,source_id=str(i),scope=self.scope,ports=self.ports)
        s=a.snapshot();p,e=s.predict_checked(x,scope=self.scope);radius=np.max(np.abs(x),axis=0);ob=s.coefficient_obligation(radius)
        for i,row in enumerate(x):
            for j in range(2):
                exact=sum((F(float(m.offset[j]))+sum((F(float(row[k]))-F(float(m.mean[k])))*F(float(m.coef[k,j]))/F(float(m.scale[k])) for k in range(2) if np.isfinite(m.scale[k]))) for m in models)/len(models)
                self.assertLessEqual(abs(F(float(p[i,j]))-exact),F(float(e[i,j])))
                represented=F(float(s.b[j]))+sum(F(float(row[k]))*F(float(s.A[k,j])) for k in range(2));self.assertLessEqual(abs(represented-exact),F(ob.bound))
        self.assertEqual(ob.metric,'affine_real_max_abs');self.assertEqual(ob.failure,0)
    def test_protocol_and_no_implicit_certificate(self):
        m=HistoricalRelations(np.zeros(2),np.ones(2),np.eye(2),np.zeros(2));s=compile_affine_history(MeanHistory((m,)),scope=self.scope,ports=self.ports,source_ids=['a'])
        np.testing.assert_array_equal(s.predict([[2,4]]),[[2,4]])
        with self.assertRaises(ValueError):s.coefficient_obligation([1,1])
        with self.assertRaises(TypeError):self.acc().append_history(object(),source_id='x',scope=self.scope,ports=self.ports)
    def test_overflow_reject(self):
        a=self.acc();self.add(a,np.full((2,2),1e308),np.zeros(2),0);s=a.snapshot()
        with self.assertRaises(ValueError):s.predict([[2,2]])
        old=a.snapshot()
        with self.assertRaises(ValueError):self.add(a,np.full((2,2),1e308),np.zeros(2),1)
        self.assertEqual(a.snapshot(),old)

    def test_checked_admission_and_override(self):
        m=HistoricalRelations(np.ones(2),np.ones(2),np.eye(2),np.zeros(2));a=self.acc();a.append_history(m,source_id='a',scope=self.scope,ports=self.ports);s=a.snapshot()
        p,e=s.predict_certified([[1.,2.]],scope=self.scope,tolerance=1e-12);np.testing.assert_array_equal(p,[[0.,1.]])
        with self.assertRaises(ValueError):s.predict_certified([[1.,2.]],scope=self.scope,tolerance=0.)
        m.predict=lambda x:np.zeros((len(x),2))
        with self.assertRaises(TypeError):a.append_history(m,source_id='b',scope=self.scope,ports=self.ports)
