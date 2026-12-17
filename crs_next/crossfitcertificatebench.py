"""Isolate certificate screening; fixed bounded synthetic calibration gains.
Not a real-data accuracy test. Match all selected audits and lower bounds.
"""
import json,time,sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from crs_v05 import crossfitcertificate38_reference as old,crossfitcertificate as new

def run():
    rng=np.random.default_rng(3921);rows=[]
    for n in (16,64,256):
        for case in ('reject','mixed','accept'):
            y=np.full((n,4),.9);b=np.full_like(y,.1)
            p=np.stack([np.full_like(y,x) for x in ({'reject':(.1,.09,.05),'mixed':(.9,.1,.05),'accept':(.9,.8,.7)}[case])]);times=[[],[]];ans=[None,None]
            for repeat in range(7):
                for j in rng.permutation(2):
                    start=time.perf_counter();ans[j]=(old,new)[j].betting_audit(y,b,p,scope='bench',alpha=.05,outcome_range=(0,1));times[j].append(time.perf_counter()-start)
                assert ans[0]==ans[1]
            rows.append(dict(n=n,case=case,selected=ans[0].selected,lower=ans[0].lower_bound,seconds=[float(np.median(t)) for t in times],raw_times=times))
    return rows
if __name__=='__main__':
    with threadpool_limits(limits=1):Path(sys.argv[1]).write_text(json.dumps(run(),indent=2))
