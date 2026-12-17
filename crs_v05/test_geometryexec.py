import unittest
import numpy as np
from .geometryexec import law_values,paired_parts
from .metricspace import paths,MetricModel
from .placedkernel import placed_paths,PlacedModel
from .conditionedkernel import conditioned_paths,ConditionedModel
from .synth import Model
from crs_next.metricspace_reference28 import paths as old_paths,parts as old_parts

class TestGeometryExec(unittest.TestCase):
    def test_shared_expressions_and_typed_nodes(self):
        X=np.array([[1.,2.],[-1.,3.],[0.,5.],[4.,-1.]])
        shared=('*',0,1);laws=(((shared,2.),(('sin',shared),.7),(0.,1.)),((('sin',shared),1.),(0,3.),(-0.,2.)),((('log',0),1.),))
        expected=np.column_stack([Model([n for n,_ in law],np.array([w for _,w in law]),0.,0.).predict(X) for law in laws])
        np.testing.assert_array_equal(law_values(X,laws),expected)
        self.assertEqual(law_values(X,()).shape,(4,0))
        self.assertEqual(law_values(X[:0],laws).shape,(0,3))
        np.testing.assert_array_equal(law_values(X+2,laws),np.column_stack([Model([n for n,_ in law],np.array([w for _,w in law]),0.,0.).predict(X+2) for law in laws]))
    def test_paired_parts(self):
        rng=np.random.default_rng(42)
        for n,p,q in [(32,0,9),(32,1,0),(32,64,9),(64,560,17)]:
            x=rng.normal(size=(n,p));v=rng.normal(size=(q,p));a,b=paired_parts(x,v)
            for got,ref in [(a,old_parts(x,x)),(b,old_parts(v,x))]:
                for u,w in zip(got,ref):np.testing.assert_array_equal(u,w)
    def test_generator_and_raw_only(self):
        rng=np.random.default_rng(14);X=rng.normal(size=(32,8));V=rng.normal(size=(9,8));y=rng.normal(size=32);A=np.empty((32,0));W=np.empty((9,0));g=((0.,.5),(0.,2.))
        np.testing.assert_array_equal(paths(X,A,y,V,W,(),iter(g)),old_paths(X,A,y,V,W,(),g))
    def test_shared_law_domain_and_empty_queries(self):
        X=np.linspace(.5,2.,32)[:,None];laws=(((('log',0),1.),),((('log',0),.5),(('*',0,0),1.)))
        A=law_values(X,laws);base=Model([0],np.array([.2]),.1,np.inf);y=np.log(X[:,0]);V=np.array([[-1.],[.9],[1.1]])
        for fn,cls,kw in [(paths,MetricModel,{}),(placed_paths,PlacedModel,{}),(conditioned_paths,ConditionedModel,{})]:
            _,state=fn(X,A,y,X[:0],A[:0],laws,geoms=((1.,2.),),fit=True,**kw)
            model=cls(base,state[0],1,.5);p=model.predict(V)
            self.assertEqual(p[0],base.predict(V)[0]);np.testing.assert_allclose(p[1:],model.predict(V[1:]),atol=1e-10)
            self.assertEqual(model.predict(V[:0]).shape,(0,))
