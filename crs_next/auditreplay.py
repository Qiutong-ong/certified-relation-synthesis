"""Re-run archived SECA.15 panels on final SECA.16 code, same data seeds.

These are regression replays, not new statistical confirmation samples.
"""
import json,sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .orbitbench import controlled,signed,wide,natural

if __name__=='__main__':
    out=Path(sys.argv[1]); result={}
    jobs=[('controlled',controlled((31501,31502,31503))),('signed',signed((31531,31532,31533))),('wide_full',wide((31511,31512,31513),1024)),('natural',natural((31521,31522)))]
    with threadpool_limits(limits=1):
        for name,rows in jobs:
            archived=json.loads(Path('results',f'seca15_{name}.json').read_text()); new=[]
            for old,r in zip(archived,rows,strict=True):
                key='family' if 'family' in old else 'd' if 'd' in old else 'name'
                assert (old['seed'],old[key])==(r['seed'],r[key]);r['archive_error_diff']=abs(r['new']-old['new']);r['archive_route_equal']=r['new_route']==old['new_route'];r['archive_candidates_equal']=r['new_n']==old['new_n'];new.append(r)
                print(name,len(new),r['archive_error_diff'],r['archive_route_equal'],flush=True)
                result[name]=new;out.write_text(json.dumps(result,indent=2,allow_nan=False))
            assert all(r['archive_error_diff']<1e-9 and r['archive_route_equal'] and r['archive_candidates_equal'] for r in new)
