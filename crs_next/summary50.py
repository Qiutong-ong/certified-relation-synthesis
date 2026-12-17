import json,numpy as np
from pathlib import Path
def load(p):return json.loads(Path('results/'+p+'.json').read_text())
a=load('seca50/final')
b=load('seca49/final')
assert len(a)==len(b)==106
for x,y in zip(a,b):assert all(x[k]==y[k] for k in ('name','n','seed','kind'))
for f in ('all','confirm','new','fresh','wine_alcohol','4981'):
 r=[(x['score'],y['score']) for x,y in zip(a,b) if (x['seed']==4981 if f=='4981' else x['seed']!=4981 and (f=='all' or x['kind']==f or x['name'].startswith(f)))]
 print(f,len(r),np.mean(r,0),sum(i<j for i,j in r))
t=load('seca50/terrain')
print(len(t))
for k in (0,1):
 for c in (False,True):
  r=[x for x in t if x['map']==k and x['cross']==c]
  if not r:continue
  d=np.array([[z['rmse'][j] for j in t[0]['rmse']] for z in r])
  print(k,c,len(r),sum(i['test'] for i in r),np.round(d.mean(0),4),np.sum(d>d[:,[-1]],0))
for file in ['verifyterrain','photos']:
 for regime in ['held','dev']:
  if file=='photos' and regime=='dev':continue
  for k in (0,1):
   for c in (False,True):
    r=[x for x in load('seca50/'+file) if x['map']==k and x['cross']==c and (file=='photos' or (x['k'] in (6,8))==(regime=='dev'))]
    if not r:continue
    d=np.array([list(z['rmse'].values()) for z in r])
    print(file,regime,k,c,len(r),sum(i['test'] for i in r),np.round(d.mean(0),4),np.sum(d>d[:,[-1]],0))
