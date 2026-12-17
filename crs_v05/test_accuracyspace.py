import unittest
import numpy as np
from .accuracyspace import AccuracyLawSpace, _rank, _dictionary, CONFIGS, _paths

class TestAccuracyLawSpace(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(9918)
        self.x=rng.normal(size=(320,6)); x=self.x
        self.y=x[:,0]*x[:,1]-.7*x[:,2]*x[:,3]+.4*x[:,4]**2+rng.normal(size=len(x))*.08
        self.space=AccuracyLawSpace([str(i) for i in range(6)])
    def propose(self):
        return self.space.propose_accuracy(self.x[:200],self.y[:200],self.x[200:260],self.y[200:260])
    def test_multiple_relations(self):
        p=self.propose(); T=self.x[260:]; u=self.y[260:]
        self.assertLess(np.mean((p.model.predict(T)-u)**2),.25*np.mean((p.baseline.predict(T)-u)**2))
    def test_external_labels_do_not_select(self):
        a=self.propose(); b=self.space.propose_accuracy(self.x[:200],self.y[:200],self.x[200:260],-100*self.y[200:260])
        self.assertEqual(a.config,b.config); self.assertEqual(a.model.nodes,b.model.nodes)
        np.testing.assert_array_equal(a.model.weights,b.model.weights)
        np.testing.assert_array_equal(a.fold_sse,b.fold_sse)
        self.assertNotEqual(a.model.validation,b.model.validation)
    def test_no_mutation(self):
        before=(self.space.nodes,self.space.laws); self.propose(); self.assertEqual(before,(self.space.nodes,self.space.laws))
    def test_short_training(self):
        a=self.space.propose_accuracy(self.x[:20],self.y[:20],self.x[200:260],self.y[200:260]); self.assertEqual(a.route,'baseline')
        np.testing.assert_array_equal(a.model.predict(self.x[260:]),a.baseline.predict(self.x[260:]))
    def test_constant(self):
        x=np.zeros((100,6)); y=np.arange(100,dtype=float)
        a=self.space.propose_accuracy(x[:80],y[:80],x[80:],y[80:]); self.assertTrue(np.isfinite(a.model.predict(x)).all())
    def test_conditional_rank_matches_joint_ridge(self):
        B=self.x[:70]; y=self.y[:70]; A=np.column_stack((B[:,0]*B[:,1],B[:,2]**2,B[:,3]))
        s=_rank(B,A,y); n=len(B); yc=y-y.mean(); z=(B-B.mean(0))/B.std(0)
        def objective(M):
            w=np.linalg.solve(M.T@M+.01*n*np.eye(M.shape[1]),M.T@yc)
            return np.sum((yc-M@w)**2)+.01*n*(w@w)
        expected=[objective(z)-objective(np.column_stack((z,(a-a.mean())/a.std()))) for a in A.T]
        np.testing.assert_allclose(s,expected,rtol=1e-9,atol=1e-10)
    def test_exported_predictions(self):
        p,m=_paths(self.space,self.x[:200],self.y[:200],self.x[200:])
        for c in CONFIGS: np.testing.assert_allclose(p[c],m[c].predict(self.x[200:]),rtol=1e-8,atol=1e-8)
    def test_schema(self):
        with self.assertRaises(ValueError): AccuracyLawSpace(['a','b']).propose_accuracy(self.x[:200],self.y[:200],self.x[200:],self.y[200:])
