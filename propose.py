import numpy as np,itertools as it
from scipy.optimize import differential_evolution
u=.04
p=.00015;f=.05
def q(t):return 95*(1+.0039083*t-.0000005775*t*t- 4.183e-12*np.minimum(0,t)**3*(t-100))
ids=np.array(list(it.combinations(range(7),5)))
i,j=np.triu_indices(5,1)
I=ids[:,i];J=ids[:,j]
def gap(x):
 t=np.array([0]+sorted(x)+[200])
 if np.diff(t).min()<.5:return 1
 L=(q(t-u)-f)*(1-p)/(1+p)-f
 H=(q(t+u)+f)*(1+p)/(1-p)+f
 lower=(L[J]-H[I])/(t[J]-t[I]+2*u)
 upper=(H[J]-L[I])/(t[J]-t[I]-2*u)
 return -(lower.max(1)-upper.min(1)).min()
for u in [.04]:
 res=differential_evolution(gap,[(1,50),(20,80),(65,135),(120,180),(150,199)],seed=552,maxiter=200,popsize=8)
 print(u,res.x,res.fun,np.round(res.x,1),gap(np.round(res.x,1)))
