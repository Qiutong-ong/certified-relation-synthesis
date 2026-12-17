import csv,json
import numpy as np
from pathlib import Path
from crs_v05.errorforecast50 import candidates,next_mae
out=[]
for name in ('beijing','electricity','pems04','pems08','solar','traffic'):
    rows=[r for r in csv.DictReader(open('results/real/'+name+'_ridge.csv')) if r['horizon']=='24']
    a=np.array([float(r['mae']) for r in rows])
    assert np.min(np.diff([int(r['origin']) for r in rows]))>=24
    pred=[]
    for i,r in enumerate(rows):
        if r['part']!='test':continue
        p,w=next_mae(a[:i])
        pred.append(dict(origin=r['origin'],actual=a[i],models=[*candidates(a[:i]),p],weights=w.tolist()))
    err=np.array([np.array(r['models'])-r['actual'] for r in pred])
    scores=np.sqrt(np.mean(err**2,0))
    print(name,len(pred),np.round(scores/scores[-1],3))
    out.append(dict(name=name,rmse=scores.tolist(),predictions=pred))
Path('results/seca50/rolling.json').write_text(json.dumps(out,indent=2))
