import unittest
from unittest.mock import patch
import numpy as np
from . import SplitLawSpace,propose_geometry_family,propose_metric,propose_placed,propose_conditioned,propose_position
from .synth import Model
from . import relationir

class TestRelationIR(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(916);self.X=rng.normal(size=(112,8));x=self.X
        self.y=x[:,0]*x[:,1]+np.sin(x[:,2]);self.space=SplitLawSpace(list('abcdefgh'))
        self.assertTrue(self.space.remember(Model([('*',0,1)],np.array([1.]),0.,0.),x[:20],x[:20,0]*x[:20,1],max_error=.01))
    def test_all_paths(self):
        x,y=self.X[20:80],self.y[20:80];v=self.X[80:]
        for kw in ({},{'use_history':False},{'chronological':True},{'groups':np.repeat(np.arange(15),4)}):
            family=propose_geometry_family(self.space,x,y,**kw)
            for key,fn in zip(family,(propose_metric,propose_placed,propose_conditioned,propose_position)):
                a,b=fn(self.space,x,y,**kw),family[key]
                self.assertEqual((a.route,a.config,a.weight),(b.route,b.config,b.weight))
                np.testing.assert_array_equal(a.model.predict(v),b.model.predict(v))
    def test_task_scope_and_independence(self):
        with patch.object(relationir,'propose_conditional',wraps=relationir.propose_conditional) as f:
            r=propose_geometry_family(self.space,self.X[20:80],self.y[20:80]);self.assertEqual(f.call_count,1)
            q=propose_geometry_family(self.space,self.X[21:81],self.y[21:81]);self.assertEqual(f.call_count,2)
        self.assertIsNot(r['metric'].anchor.model,r['placed'].anchor.model)
        self.assertIsNot(r['metric'].anchor.model,q['metric'].anchor.model)
    def test_method_validation_and_single(self):
        x,y=self.X[20:80],self.y[20:80]
        for m in ((),('metric','metric'),('unknown',)):
            with self.assertRaises(ValueError):propose_geometry_family(self.space,x,y,methods=m)
        a=propose_geometry_family(self.space,x,y,methods=('metric',))['metric']
        b=propose_metric(self.space,x,y)
        np.testing.assert_array_equal(a.model.predict(self.X[80:]),b.model.predict(self.X[80:]))
    def test_refit_cache_and_model_independence(self):
        from . import predict_geometry_family
        x,y=self.X[20:80],self.y[20:80];v=self.X[80:]
        task=relationir._TaskGeometry(self.space,x,y,dict(seed=431,groups=None,chronological=False,use_history=True))
        with patch.object(relationir,'paths',wraps=relationir.paths) as f:
            a=task.refit('metric',(0.,.5));b=task.refit('metric',(0.,.5))
            self.assertIs(a,b);self.assertEqual(f.call_count,1)
        r=propose_geometry_family(self.space,x,y)
        def check(v):
            p=predict_geometry_family(r,v)
            for name,z in p.items():np.testing.assert_array_equal(z,r[name].model.predict(v))
            return p
        check(v);check(v[:0]);q=check(v)
        q['metric'][:]=999
        self.assertFalse(np.any(q['placed']==999))
        r['metric'].anchor.model.bias+=.2
        check(v)
        r['placed'].anchor.model.weights[0]+=.3
        check(v)
        self.assertFalse(relationir._same(np.array([0.]),np.array([-0.])))

    def test_family_prediction_all_supported_routes(self):
        from . import predict_geometry_family
        from .metricspace import MetricModel,MetricResult
        from .placedkernel import PlacedModel,placed_paths
        from .conditionedkernel import ConditionedModel,conditioned_paths
        from .positiongeometry import PositionModel
        from copy import deepcopy
        X,y=self.X[20:80],self.y[20:80];V=self.X[80:]
        t=relationir._TaskGeometry(self.space,X,y,dict(seed=431,groups=None,chronological=False,use_history=True))
        a=t.anchor;state=t.refit('metric',(1.,.5));idx=np.arange(20)
        m=MetricModel(deepcopy(a.model),deepcopy(state),0,.7)
        pos=PositionModel(MetricModel(deepcopy(a.model),deepcopy(state),0,1.),state[0][idx],state[1][idx],np.ones((20,1)),np.ones((20,1)),None,idx)
        placed=PlacedModel(deepcopy(a.model),t.refit('placed',(1.,.5)),0,.6)
        cond=ConditionedModel(deepcopy(a.model),t.refit('conditioned',(1.,.5)),0,.5)
        results={k:MetricResult(v,k,.5,(),a) for k,v in dict(metric=m,position=pos,placed=placed,conditioned=cond,anchor=a.model).items()}
        for query in (V,V[:0],np.vstack([V,np.full((1,V.shape[1]),1e100)])):
            p=predict_geometry_family(results,query)
            for k in results:np.testing.assert_array_equal(p[k],results[k].model.predict(query))
            shared=predict_geometry_family(results,query,share_query=True)
            for k in results:np.testing.assert_array_equal(shared[k],p[k])
        results['placed'].model.state[2][0]+=.05
        p=predict_geometry_family(results,V,share_query=True)
        for k in results:np.testing.assert_array_equal(p[k],results[k].model.predict(V))
