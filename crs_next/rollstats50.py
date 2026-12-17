import json,numpy as np
a=json.load(open('results/seca50/rolling2.json'))
for m in ['ridge','weekly_ridge','calendar_ridge','held']:
 r=[i for i in a if (i['method']!='ridge' if m=='held' else i['method']==m) and i['name']!='solar']
 d=np.array([i['rmse'] for i in r])
 print(m,len(r),sum(len(i['predictions']) for i in r),np.round(100*(1-d[:,[-1]]/d).mean(0),2),np.sum(d>d[:,[-1]],0))
 print([(i['name'],round(100*(1-i['rmse'][-1]/i['rmse'][5]),2)) for i in r])
for r in a:
 if r['method']=='ridge' or r['name']=='solar':continue
 p=np.array([x['models'] for x in r['predictions']])
 y=np.array([x['actual'] for x in r['predictions']])
 print(r['method'],r['name'],'gain vs mean of nine',100*(1-r['rmse'][-1]/np.sqrt(np.mean((p[:,7:16].mean(1)-y)**2))))
