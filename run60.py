import json
from fieldtest import test
from original60 import results
from check60 import check
from fielddata import runs,Q
from audit import need
if __name__=='__main__':
    # Published coefficients serve only as a consistency witness after scoring.
    def fit(x):
        return Q('.000673565789473684')+Q('.000000732059160401003')*x-Q('3.16081871345029e-15')*x*x
    r=test()
    r['seca59']=results()
    r['curvature']=check()
    err=max(abs(y-fit(i*150000)) for run in runs for i,y in enumerate(run,1))
    need(err<=Q('.0005'))
    r['published_fit_max_abs']=float(err)
    print(json.dumps(r,indent=2))
