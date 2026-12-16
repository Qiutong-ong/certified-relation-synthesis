"""Independent-process peak RSS test for shared statistics only."""
import json
import resource
import sys
from time import perf_counter
import numpy as np
from .wide import _shared_statistics


def run(batch):
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(5000,64)).astype('f')
    t = rng.integers(336,len(x)-95,100000)
    j = rng.integers(0,64,len(t))
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tic = perf_counter()
    a,b = _shared_statistics(x,t,j,batch)
    elapsed = perf_counter()-tic
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(dict(batch=batch, seconds=elapsed, peak_MiB=after/1024,
                          initial_peak_MiB=before/1024,
                          gram_trace=float(np.trace(a)), cross_norm=float(np.linalg.norm(b)))))

if __name__=='__main__':
    run(None if sys.argv[1]=='full' else int(sys.argv[1]))
