"""Give any six fixed temperatures (decimal or fractions) and see two explanations."""
import sys
from design import F,check,line,q,U,D,P
from crs55 import point,issue
from audit import verify
def example(vals):
    s=sorted(map(F,vals))
    if len(s)!=6 or not 0<=s[0]<=s[-1]<=200:raise ValueError('six temperatures in [0,200] required')
    if s[3]<=130:spans=[(0,130)]
    elif s[2]>=70:spans=[(70,200)]
    else:
        spans=[(5*(i//5),min(200,5*(j//5+1))) for i in s[:3] for j in s[3:]]
    for a,b in spans:
        m,h=line(a,b)
        cells=[]
        for t in s:
            x=(95*q(0,t-U)-D)/(1+P),(95*q(0,t+U)+D)/(1-P)
            y=(m*(t-U)+h-D)/(1+P),(m*(t+U)+h+D)/(1-P)
            ceil=lambda z:F(-(-100*z//1),100)
            r=ceil(max(x[0],y[0]))
            cells.append(r if r<=min(x[1],y[1]) else (ceil(x[0]),ceil(y[0])))
        if sum(isinstance(r,tuple) for r in cells)<=2:break
    else:raise ArithmeticError('missing conflict')
    bad=iter([0,1])
    readings=[v[next(bad)] if isinstance(v,tuple) else v for v in cells]
    check(sum(abs(r-95*q(0,t))<=D+P*r or
              (95*q(0,t-U)<=r+D+P*r and 95*q(0,t+U)>=r-D-P*r)
              for t,r in zip(s,readings))>=5)
    check(sum(abs(r-m*t-h)<=D+P*r+m*U for t,r in zip(s,readings))>=5)
    req=dict(rows=[point(t,U,r,P*r+D) for t,r in zip(s,readings)],faults=1,queries=[['120','120']])
    rec=issue(req)
    check({'PT385','affine'}<=set(rec['families']) and verify(req,rec))
    return dict(temperatures=list(map(str,s)),displays=[f'{float(r):.2f}' for r in readings],
                pt385_gain=95,slope=str(m),intercept=str(h),status=rec['status'])
if __name__=='__main__':
    print(example(sys.argv[1:] or [0,20,40,160,180,200]))
