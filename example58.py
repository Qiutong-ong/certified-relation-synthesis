"""Replace read with an instrument callback accepting an exact rational setpoint."""
from fractions import Fraction as F
from polynomial import solve,T
from audit58 import check
import json

if __name__=='__main__':
    trace=[]
    def read(x):
        # A synthetic sensor with lower powers, an eighth-order component,
        # and three faulty readings. No random or external data are needed.
        y=2+3*x-x*x+T(8,x)
        if len(trace) in (0,9,13):y+=200
        trace.append([x,y])
        return y
    rec=solve(8,3,read)
    from polynomial import nodes
    trusted=[[nodes(8).index(x),str(y)] for x,y in trace]
    if not check(rec,trusted):raise ArithmeticError('failed replay')
    print(json.dumps(rec,indent=2))
