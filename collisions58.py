from polynomial import *
for n in range(2,9):
 for k in range(4):
    for fixed in (True,False):
        i,h=defeat(n,k,lambda h:F((len(h)*71+(0 if fixed or not h else int(h[-1][1]*100)))%201-100,100),fixed)
        need(len(h)==(n+1)*((2 if fixed else 1)*k+1)+(0 if fixed else k)-1)
print('56 collisions')
