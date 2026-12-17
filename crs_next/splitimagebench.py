"""Nonoverlapping patches from bundled, real photographs. No synthetic features."""
import json,sys,time
from pathlib import Path
import numpy as np
from sklearn.datasets import load_sample_images
from threadpoolctl import threadpool_limits
from crs_next.splitbench import stream

def tasks():
    for i,image in enumerate(load_sample_images().images):
        # 16x16 or 24x24 disjoint patches. Predict a withheld central 4x4
        # region's actual mean R/G/B intensities from other grayscale pixels.
        for side in (16,24):
            a=np.asarray(image,float)/255.; patches=np.stack([a[r:r+side,c:c+side] for r in range(0,a.shape[0]-side+1,side) for c in range(0,a.shape[1]-side+1,side)])
            m=side//2;mask=np.ones((side,side),bool);mask[m-2:m+2,m-2:m+2]=False
            x=patches.mean(3)[:,mask];y=patches[:,m-2:m+2,m-2:m+2,:].mean((1,2))
            yield f'photo{i}_{side}_cross',x,[y[:,0],y[:,1],y[:,2]],None,False
            yield f'photo{i}_{side}_same',x,[y[:,1]]*3,None,False

if __name__=='__main__':
    p=Path(sys.argv[1]);r=json.loads(p.read_text()) if p.exists() else [];done={(v['name'],v['seed']) for v in r}
    with threadpool_limits(limits=1):
        for name,x,ys,g,c in tasks():
            for seed in map(int,sys.argv[2:]):
                if (name,seed) in done:continue
                o=stream(name,x,ys,g,c,seed);r.append(o);p.write_text(json.dumps(r,indent=2,allow_nan=False));rs=o['rows'];print(name,seed,len(rs),o['source_laws'],sum(q['dev12']['seconds'] for q in rs)/sum(q['split']['seconds'] for q in rs),max(q['maxdiff'] for q in rs),flush=True)
