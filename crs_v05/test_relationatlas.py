import unittest
import numpy as np
from .relationatlas import build_relation_atlas,fit_relation_atlas,learn_relation_atlas
from .knowledgeposterior import compile_source_information,fit_information_family,_raw
from .patchrelations import _perms,learn_patch_basis,patch_weights

class RelationAtlasTests(unittest.TestCase):
    def test_cancelling_relations_remain_coordinates(self):
        rng=np.random.default_rng(47);X=rng.uniform(-1,1,(256,2));Y=(X[:,0]*X[:,1])[:,None]
        terms=((0,1),);models=[(terms,np.array([[1.]]),1.),(terms,np.array([[-1.]]),1.)];lin=[(np.zeros((2,1)),np.zeros(1),1.)]*2
        a=build_relation_atlas(models,lin,[0,1],X[32:]);A,D,U,V=a.evaluate(X);np.testing.assert_allclose(A,0);np.testing.assert_allclose(D,0);self.assertGreater(np.linalg.norm(V),1.);np.testing.assert_allclose(V[:,0],-V[:,1]);
        cold=fit_relation_atlas(a,X[:24],Y[:24],mode='cold',seed=47);rich=fit_relation_atlas(a,X[:24],Y[:24],mode='atlas',seed=47)
        ec=np.mean((cold.predict(X[24:])-Y[24:])**2);er=np.mean((rich.predict(X[24:])-Y[24:])**2);self.assertLess(er,ec)
    def test_atlas_domain_guard(self):
        a=build_relation_atlas([(((0,0),),np.array([[2.]]),1.)],[(np.ones((1,1)),np.zeros(1),1.)],[0],np.linspace(-1,1,20)[:,None]);_,D,_,V=a.evaluate(np.array([[2.],[-2.]]));np.testing.assert_array_equal(D,0);np.testing.assert_array_equal(V,0)
    def test_learned_atlas_shapes(self):
        rng=np.random.default_rng(2);X=rng.uniform(-1,1,(60,2));Y=np.column_stack((X[:,0]**2,X[:,0]*X[:,1]));a=learn_relation_atlas(X,Y,[np.arange(20),np.arange(20,40)],seed=3);p=fit_relation_atlas(a,X[40:56],Y[40:56],mode='rich');self.assertEqual(p.predict(X[56:]).shape,(4,2));self.assertLessEqual(sum(p.weight),1+1e-12)
    def test_posterior_psd_and_attenuation(self):
        rng=np.random.default_rng(8);X=rng.normal(size=(42,4));Y=rng.normal(size=(42,2));src=compile_source_information(X[:24],Y[:24],np.repeat(np.arange(3),8),radius=.5);z,f,a=src.features(X[24:]);K=_raw(z,z,.5)
        for r in (0,.5,1):self.assertGreaterEqual(np.linalg.eigvalsh(K-r*f@f.T).min(),-1e-11)
        p=fit_information_family([src],X[24:38],Y[24:38],mode='full',seed=8);self.assertEqual(p.predict(X[38:]).shape,(4,2))
    def test_patch_symmetry(self):
        rng=np.random.default_rng(9);k,h=6,2;m,perms=_perms(k,h);a=rng.uniform(size=(42,k,k));X=a[:,~m];Y=a[:,m];groups=np.repeat(np.arange(3),14);p=learn_patch_basis(X[:36],Y[:36],groups[:36],k=k,h=h,seed=3);V=X[36:];base=p.candidates(V)
        for i,j in perms:
            q=p.candidates(V[:,i]);
            for u,v in zip(base,q):np.testing.assert_allclose(u[:,j],v,atol=1e-10,rtol=1e-10)
    def test_patch_weights(self):
        z=np.zeros((4,2));a=np.ones_like(z);b=-a;w=patch_weights(z,[a,b],.6*a);np.testing.assert_allclose(w[0]-w[1],.6);self.assertLessEqual(w.sum(),1+1e-12)
