import tempfile,unittest
from pathlib import Path
import numpy as np
from . import Model,LawSpace,QuotientLawSpace,ResidualLawSpace
from .quotientspace import _factor,_quotient_cv,_quotient_fit
from .innovation import _moment_cv,_path,PENALTIES

class QuotientTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(606);self.X=self.rng.normal(size=(240,4));self.a,self.b,self.c=np.split(self.X,3)
        self.nodes=[('sin',0),('*',1,2),('^',3,2.)]
        self.old=LawSpace(list('abcd'));self.new=QuotientLawSpace(list('abcd'))
        for w in ([1.,2.,0.],[0.,1.,2.],[1.,3.,2.],[2.,5.,2.]):
            m=Model(self.nodes,np.array(w),0.,0.)
            for space in (self.old,self.new): self.assertTrue(space.remember(m,self.a,m.predict(self.a),max_error=0.))
        self.target=Model(self.nodes,np.array([1.,4.,4.]),0.,0.)
    def test_fold_path_equivalence(self):
        rng=self.rng; B=rng.normal(size=(103,5)); H=rng.normal(size=(103,3)); R=rng.normal(size=(3,21)); y=rng.normal(size=103); folds=np.array_split(rng.permutation(len(y)),3)
        p=_quotient_cv(B,H,R,y,folds); q=_moment_cv(B,H@R,y,folds)
        np.testing.assert_allclose(p,q,rtol=1e-11,atol=1e-10)
        BV=rng.normal(size=(40,5)); HV=rng.normal(size=(40,3))
        for lam in PENALTIES:
            pp,*_=_quotient_fit(B,H,R,y,BV,HV,lam); qq,*_=_path(B,H@R,y,BV,HV@R,(lam,))
            np.testing.assert_allclose(pp,qq[:,0],rtol=1e-11,atol=1e-10)
    def test_rank_and_prediction(self):
        a=self.old.propose_law(self.b,self.target.predict(self.b),self.c,self.target.predict(self.c)); b=self.new.propose_quotient(self.b,self.target.predict(self.b),self.c,self.target.predict(self.c))
        self.assertEqual(b.route,'quotient'); self.assertEqual(b.penalty,a.penalty);self.assertEqual(b.fitted_dimension,6)
        np.testing.assert_allclose(a.model.predict(self.c),b.model.predict(self.c),atol=1e-10,rtol=1e-10)
        np.testing.assert_allclose(a.fold_sse,b.fold_sse,atol=1e-9,rtol=1e-9)
    def test_full_rank_fallback(self):
        q=QuotientLawSpace(list('abcd'));m=self.target;q.remember(m,self.a,m.predict(self.a),max_error=0.)
        a=q.propose_law(self.b,m.predict(self.b),self.c,m.predict(self.c));b=q.propose_quotient(self.b,m.predict(self.b),self.c,m.predict(self.c))
        np.testing.assert_array_equal(a.model.weights,b.model.weights)
    def test_labels_and_save(self):
        m=self.target; a=self.new.propose_quotient(self.b,m.predict(self.b),self.c,m.predict(self.c))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'space.json';self.new.save(path);q=QuotientLawSpace.load(path)
            b=q.propose_quotient(self.b,m.predict(self.b),self.c,self.rng.normal(size=len(self.c)))
        np.testing.assert_array_equal(a.model.weights,b.model.weights)
    def test_invalid_law_fallback(self):
        x=np.abs(self.a)+1; m=Model([('log',0)],np.array([1.]),0.,0.)
        self.new.remember(m,x,m.predict(x),max_error=0.);self.old.remember(m,x,m.predict(x),max_error=0.)
        x=-np.abs(self.b);v=-np.abs(self.c);y=self.target.predict(x)
        a=self.old.propose_law(x,y,v,self.target.predict(v)); b=self.new.propose_quotient(x,y,v,self.target.predict(v))
        np.testing.assert_allclose(a.model.predict(v),b.model.predict(v),atol=1e-10,rtol=1e-10)
    def test_no_approximate_small_direction(self):
        self.assertIsNone(_factor(np.array([[1.,1.],[0.,1e-10]])))
    def test_penalty_not_naively_deduplicated(self):
        rng=self.rng; B=rng.normal(size=(100,2));H=rng.normal(size=(100,1));y=H[:,0]+rng.normal(size=100)*.1
        R=np.ones((1,20));p,*_=_quotient_fit(B,H,R,y,B,H,1.)
        full,*_=_path(B,H@R,y,B,H@R,(1.,)); naive,*_=_path(B,H,y,B,H,(1.,))
        np.testing.assert_allclose(p,full[:,0],atol=1e-10); self.assertGreater(np.max(abs(p-naive[:,0])),.1)
    def test_residual_label_isolation(self):
        q=ResidualLawSpace(list('abcd'));m=self.target;q.remember(m,self.a,m.predict(self.a),max_error=0.)
        a=q.propose_residual(self.b,m.predict(self.b),self.c,m.predict(self.c));b=q.propose_residual(self.b,m.predict(self.b),self.c,self.rng.normal(size=len(self.c)))
        np.testing.assert_array_equal(a.model.weights,b.model.weights)
