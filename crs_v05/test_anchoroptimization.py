"""SECA.30 optimized anchor paths, checked against frozen SECA.29."""
import unittest
import numpy as np
from .compactjoint import _paths,CONFIGS
from .splitspace import split_paths
from .foldcompile import compiled_predictions
from crs_next.compactjoint_reference29 import _paths as old_paths
from crs_next.splitspace_reference29 import split_paths as old_split
from crs_next.foldcompile_reference29 import compiled_predictions as old_compile

class TestAnchorOptimization(unittest.TestCase):
    def test_raw_infinite_penalty(self):
        rng=np.random.default_rng(121);B=rng.normal(size=(32,8));B[:,0]=1;A=rng.normal(size=(32,4));A[:,1]=A[:,0];y=rng.normal(size=32)
        for configs in (((.01,np.inf),),((.01,np.inf),(.01,.1)),((.01,np.inf),(.1,np.inf))):
            a=old_paths(B,A,y,B[:7],A[:7],configs);b=_paths(B,A,y,B[:7],A[:7],configs)
            for c in configs:
                for x,z in zip(a[c],b[c]):np.testing.assert_array_equal(x,z)
    def test_large_compiled_reuse(self):
        rng=np.random.default_rng(122);B=rng.normal(size=(128,22));A=rng.normal(size=(128,18));A[:,1]=A[:,0]+1e-9*A[:,1];y=rng.normal(size=128);folds=np.array_split(rng.permutation(128),4)
        np.testing.assert_array_equal(compiled_predictions(B,A,y,folds,CONFIGS),old_compile(B,A,y,folds,CONFIGS))
    def test_dual_coefficient_reconstruction(self):
        rng=np.random.default_rng(123);B=rng.normal(size=(32,560));A=rng.normal(size=(32,4));A[:,1]=A[:,0];B[:,1]=B[:,0];B[:,2]=1.;y=rng.normal(size=32);V=rng.normal(size=(17,560));W=rng.normal(size=(17,4))
        for cfg in (((.001,np.inf),),((.01,np.inf),(.1,.01)),CONFIGS):
            a=old_split(B,A,y,V,W,cfg,coefficients=True);b=split_paths(B,A,y,V,W,cfg,coefficients=True)
            for c in cfg:
                for u,v in zip(a[c],b[c]):np.testing.assert_allclose(u,v,atol=1e-10,rtol=1e-10)
                pred,u,v,bias=b[c];np.testing.assert_allclose(pred,V@u+W@v+bias,atol=1e-10,rtol=1e-10)
