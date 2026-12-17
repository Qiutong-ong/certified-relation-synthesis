import json,numpy as np
from pathlib import Path
root=Path('results/seca49')
def load(name):return json.loads((root/(name+'.json')).read_text())
a=load('final')
key=lambda r:(r['name'],r['n'])
def compare(rows,ref,k):
 d={key(x):x for x in ref}
 v=np.array([(r['score'],d[key(r)][k]) for r in rows if key(r) in d])
 print(k,len(v),v.mean(0),round(100*(1-v[:,0].mean()/v[:,1].mean()),3),int(sum(v[:,0]<v[:,1])))
print(len(a))
for s in (4863,4981):
 r=[x for x in a if x['seed']==s]
 print(s,len(r))
 if s==4863:
  for k in ('CRS48','sklearn_transfer_KRR','v08_source_pooled'):
   compare(r,[dict(**x['nrmse'],name=x['name'],n=x['n']) for x in load('reference')['v08_symbolic' if k.startswith('v08') else 'transfer']],k)
 for k in ('trees','ridge'):compare(r,[x for x in load('external') if x['seed']==s],k)
r=[x for x in a if x['seed']!=4981]
old=[dict(**x['nrmse'],name=x['name'],n=x['n']) for f in ('directional_confirm','directional_new','fresh') for x in json.load(open('results/seca48/'+f+'.json'))]
for k in ('directional','dev39_affine','dev27','cold'):compare(r,old,k)
for i in (0,1):
 z=[load('cross'+str(s))[i] for s in (4987,4993,4999)]
 print('audit',sum(x['passed'] for x in z),np.mean([[r[k] for k in ('full','candidate','baseline')] for x in z for r in x['records']],0))
