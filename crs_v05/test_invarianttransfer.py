import unittest
import numpy as np
from .invarianttransfer import consensus_basis,audit_transfer,apply_audit,MeanHistory

class InvariantTransferTests(unittest.TestCase):
    def test_hidden_subspace(self):
        rng=np.random.default_rng(19); Q=np.linalg.qr(rng.normal(size=(8,8)))[0]; A=rng.normal(size=(100,8)); s=np.r_[np.ones(3),-np.ones(5)]; c=consensus_basis(np.array([A@Q.T,(A*s)@Q.T]));np.testing.assert_allclose(c.basis.T@c.basis,np.eye(8),atol=1e-12);np.testing.assert_allclose(c.stability[:3],1,atol=1e-12);np.testing.assert_allclose(c.stability[3:],0,atol=1e-12);np.testing.assert_allclose(c.basis[:,:3]@c.basis[:,:3].T,Q[:,:3]@Q[:,:3].T,atol=1e-12)
    def test_group_guard(self):
        y=np.ones((20,2)); b=np.zeros_like(y); p=np.ones_like(y);p[-5:]=-1;g=np.r_[np.zeros(15),np.ones(5)]; a=audit_transfer(y,b,[p],groups=g,scope='test');self.assertEqual(a.selected,-1);np.testing.assert_array_equal(apply_audit(b,[p],a),b)
    def test_empirical_gain(self):
        y=np.ones((20,2)); b=np.zeros_like(y); p=np.full_like(y,2);a=audit_transfer(y,b,[p],scope='test');self.assertEqual(a.scale,.5);self.assertEqual(a.empirical_gain,1);np.testing.assert_allclose(apply_audit(b,[p],a),y);self.assertEqual(a.kind,'empirical');self.assertIsNone(a.lower_bound)
    def test_statistical_gate(self):
        y=np.ones((200,2));b=np.zeros_like(y);p=y.copy();a=audit_transfer(y,b,[p],scope='iid',alpha=.05,outcome_range=(0,1));self.assertEqual(a.kind,'statistical');self.assertGreater(a.lower_bound,0);self.assertEqual(a.scale,1);a=audit_transfer(y[:2],b[:2],[p[:2]],scope='iid-small',alpha=.05,outcome_range=(0,1));self.assertEqual(a.selected,-1)
        with self.assertRaises(ValueError):audit_transfer(y,b,[2*p],scope='iid',alpha=.05,outcome_range=(0,1))
    def test_invalid(self):
        with self.assertRaises(ValueError):consensus_basis(np.ones((1,8,3)))
        with self.assertRaises(ValueError):audit_transfer(np.ones((3,2)),np.zeros((3,2)),[np.zeros((3,2))],scope='x',scales=(2,))

    def test_policy_scope_and_mutation(self):
        from .invarianttransfer import audit_policy
        from .multirelation import HistoricalRelations
        from crs_next.certificate import Evidence
        b=HistoricalRelations(np.zeros(1),np.ones(1),np.zeros((1,1)),np.zeros(1));p=HistoricalRelations(np.zeros(1),np.ones(1),np.ones((1,1)),np.zeros(1));x=np.ones((200,1));y=x.copy()
        a=audit_policy(b,[p],x,y,scope='domain',alpha=.05,outcome_range=(0,1));self.assertEqual(a.obligation().kind,Evidence.STATISTICAL);self.assertTrue(a.obligation().permits(reference=a.obligation().reference,metric='excess_row_mse',scope='domain',tolerance=0,failure=.05,accepted_assumptions=a.audit.assumptions));np.testing.assert_allclose(a.predict(x,scope='domain'),y)
        with self.assertRaises(ValueError):a.predict(x,scope='other')
        p.coef[:]=8;np.testing.assert_allclose(a.predict(x,scope='domain'),y);a.candidate.coef[:]=2;np.testing.assert_array_equal(a.predict(x,scope='domain'),np.zeros_like(y));a.baseline.coef[:]=1
        with self.assertRaises(ValueError):a.predict(x,scope='domain')
