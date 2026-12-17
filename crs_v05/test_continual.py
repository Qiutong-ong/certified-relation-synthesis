import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from .continual import RelationSpace, conditional_gain, _fit, _key, _Values, _FoldState
from .synth import Model, value


class ContinualTests(unittest.TestCase):
    def test_conditional_gain_matches_independent_refits(self):
        rng=np.random.default_rng(54); B=rng.normal(size=(96,3)); A=rng.normal(size=(96,7)); A[:,0]=B[:,0]; y=B[:,0]+A[:,1]+rng.normal(size=96)*.1
        folds=np.array_split(rng.permutation(len(y)),3); g=conditional_gain(B,A,y,folds)
        for i,h in enumerate(folds):
            t=np.setdiff1d(np.arange(len(y)),h)
            base=_fit(list(range(3)),B[t],y[t]).predict(B[h]); before=np.sum((y[h]-base)**2)
            for j in range(A.shape[1]):
                Z=np.column_stack((B,A[:,j])); p=_fit(list(range(4)),Z[t],y[t]).predict(Z[h]); after=np.sum((y[h]-p)**2)
                self.assertAlmostEqual(g[i,j],before-after,places=10)

    def test_empty_basis(self):
        rng=np.random.default_rng(90); x=rng.normal(size=(60,4)); y=x[:,1]+rng.normal(size=60)*.01; folds=np.array_split(np.arange(60),3)
        g=conditional_gain(np.empty((60,0)),x,y,folds)
        self.assertTrue(np.all(np.argmax(g,axis=1)==1))

    def test_schema_typed_dag(self):
        x=np.arange(24.).reshape(12,2); c=_Values(x)
        self.assertNotEqual(_key(0),_key(0.0)); np.testing.assert_array_equal(c.get(0),x[:,0]); np.testing.assert_array_equal(c.get(0.0),np.zeros(len(x)))
        n=('+',0,1.0); np.testing.assert_array_equal(c.get(n),value(n,x)); self.assertIs(c.get(n),c.get(tuple(list(n))))

    def test_history_and_recursive_operands(self):
        rng=np.random.default_rng(43); x=rng.uniform(-2,2,(300,3)); base=('*',0,1); source=x[:,0]*x[:,1]; space=RelationSpace(['a','b','c']); m=Model([base],np.array([1.]),0.,0.)
        self.assertTrue(space.remember(m,x[:60],source[:60],max_error=.01)); self.assertEqual(space.nodes,(base,))
        y=source+.7*source**2
        r=space.propose(x[60:210],y[60:210],x[210:250],y[210:250]); self.assertGreaterEqual(r.inherited,1); self.assertGreaterEqual(r.generated,1)
        self.assertLess(np.linalg.norm(r.model.predict(x[250:])-y[250:])/np.linalg.norm(y[250:]-y[250:].mean()),.1)
        self.assertEqual(space.nodes,(base,))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'space.json'; space.save(p); s=RelationSpace.load(p); self.assertEqual(s.columns,space.columns); self.assertEqual(s.nodes,space.nodes)
            r2=s.propose(x[60:210],y[60:210],x[210:250],y[210:250]); np.testing.assert_array_equal(r.model.predict(x[250:]),r2.model.predict(x[250:]))

    def test_validation_labels_do_not_select_proposal(self):
        rng=np.random.default_rng(11); x=rng.normal(size=(120,4)); y=x[:,0]+x[:,1]**2; s=RelationSpace(list('abcd'))
        a=s.propose(x[:80],y[:80],x[80:],y[80:]); b=s.propose(x[:80],y[:80],x[80:],rng.normal(size=40))
        self.assertEqual(a.selected,b.selected); np.testing.assert_array_equal(a.model.weights,b.model.weights)
        self.assertNotEqual(a.model.validation,b.model.validation)

    def test_reject_and_fallback(self):
        rng=np.random.default_rng(38); x=rng.normal(size=(110,2)); y=x[:,0]+.1*rng.normal(size=len(x)); s=RelationSpace(['a','b']); bad=Model([('^',0,2.0)],np.array([1.]),0.,0.)
        self.assertFalse(s.remember(bad,x[:30],y[:30],max_error=.01)); self.assertEqual(s.nodes,())
        with patch('crs_v05.continual.solve', wraps=__import__('crs_v05').solve) as cold:
            a=s.learn(x[:70],y[:70],x[70:],y[70:],max_validation=10.); self.assertEqual(a.route,'warm'); cold.assert_not_called()
            b=s.learn(x[:70],y[:70],x[70:],y[70:]); cold.assert_called_once(); self.assertLessEqual(b.model.validation,b.proposed.validation)

    def test_incremental_schur_replays_dynamic_candidates(self):
        rng=np.random.default_rng(91); X=rng.normal(size=(120,12)); X[:,2]=X[:,0]; y=X[:,0]+X[:,3]**2+.2*X[:,4]; h=np.arange(0,120,3)
        state=_FoldState(y,h); state.add(X[:,:5]); selected=[]; visible=5
        for j in (0,3,7,9):
            if j>=visible:
                state.add(X[:,visible:j+2]); visible=j+2
            ref=conditional_gain(X[:,selected],X[:,:visible],y,[h])[0]
            active=np.setdiff1d(np.arange(visible),selected)
            np.testing.assert_allclose(state.scores()[active],ref[active],rtol=1e-10,atol=1e-10)
            state.accept(j); selected.append(j)
        self.assertTrue(np.all(np.isneginf(state.scores()[selected])))
