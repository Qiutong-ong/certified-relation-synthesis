import unittest
from fractions import Fraction as F
import numpy as np
from .weightedaffine import WeightedAffineBank,fit_group_corrections
from .multirelation import HistoricalRelations

class WeightedAffineTests(unittest.TestCase):
    def bank(self,bounds=True):return WeightedAffineBank(scope='domain',ports=(('x','z'),('y','u')),bounds=bounds)
    def add(self,b,A,c,i,w=1):return b.append(A,c,source_id=str(i),scope=b.scope,ports=b.ports,weight=w)
    def test_random_updates_and_exact_intervals(self):
        rng=np.random.default_rng(41);b=self.bank();data={};x=rng.normal(size=(5,2));old=None
        for i in range(35):
            A=rng.normal(size=(2,2));c=rng.normal(size=2);w=float(rng.uniform(.1,4));self.add(b,A,c,i,w);data[str(i)]=(A,c,w)
            if i==4:old=b.snapshot();pred=old.predict(x)
            if i>3 and i%3==0:
                j=next(iter(data));b.revoke(j);del data[j]
            if i>2:
                j=next(iter(data));a,c,_=data[j];w=float(rng.uniform(.1,5));b.reweight(j,w);data[j]=(a,c,w)
            s=b.snapshot();p,e=s.predict_checked(x,scope=b.scope);self.assertEqual(s.count,len(data))
            for u,row in enumerate(x):
                for v in range(2):
                    exact=sum(F(w)*(sum(F(float(xx))*F(float(aa)) for xx,aa in zip(row,A[:,v]))+F(float(c[v]))) for A,c,w in data.values())/sum(F(w) for A,c,w in data.values())
                    self.assertLessEqual(abs(F(float(p[u,v]))-exact),F(float(e[u,v])))
        np.testing.assert_array_equal(old.predict(x),pred)
    def test_atomicity_scope_and_revoke(self):
        b=self.bank();self.add(b,np.eye(2),np.zeros(2),1);s=b.snapshot()
        for w in (0,-1,float('inf'),float('nan')):
            with self.assertRaises(ValueError):b.reweight('1',w)
            self.assertEqual(b.snapshot(),s)
        with self.assertRaises(ValueError):self.add(b,np.full((2,2),1e308),np.zeros(2),2,1e308)
        self.assertEqual(b.snapshot(),s)
        with self.assertRaises(ValueError):b.append(np.eye(2),np.zeros(2),source_id='2',scope='other',ports=b.ports)
        self.assertTrue(b.is_current(s));b.revoke('1');self.assertFalse(b.is_current(s))
        with self.assertRaises(ValueError):b.snapshot()
        with self.assertRaises(ValueError):self.add(b,np.eye(2),np.zeros(2),1)
        with self.assertRaises(ValueError):b.reweight('1',1)
        self.add(b,np.eye(2),np.ones(2),2);np.testing.assert_array_equal(b.snapshot().predict([[2,3]]),[[3,4]])
    def test_nested_history_exact(self):
        rng=np.random.default_rng(42);outer=self.bank();models=[]
        for i in range(3):
            group=self.bank();ms=[]
            for j in range(4):
                m=HistoricalRelations(rng.normal(size=2),np.array([.3,np.inf if j==2 else 2.3]),rng.normal(size=(2,2)),rng.normal(size=2));group.append_history(m,source_id=str(j),scope=group.scope,ports=group.ports,weight=j+1);ms.append(m)
            outer.append_snapshot(group.snapshot(),source_id=str(i),weight=i+1);models.append(ms)
        s=outer.snapshot();x=rng.normal(size=(4,2));p,e=s.predict_checked(x,scope=outer.scope)
        for u,row in enumerate(x):
            for v in range(2):
                exact=sum(F(i+1)*sum(F(j+1)*(F(float(m.offset[v]))+sum((F(float(row[k]))-F(float(m.mean[k])))*F(float(m.coef[k,v]))/F(float(m.scale[k])) for k in range(2) if np.isfinite(m.scale[k]))) for j,m in enumerate(ms))/10 for i,ms in enumerate(models))/6
                self.assertLessEqual(abs(F(float(p[u,v]))-exact),F(float(e[u,v])))
    def test_group_selection_and_frozen_compression(self):
        rng=np.random.default_rng(12);x=rng.normal(size=(64,2));y=x.copy();a=self.bank();b=self.bank();self.add(a,np.eye(2),np.zeros(2),1);self.add(b,-np.eye(2),np.zeros(2),2)
        cold,glob,group,w=fit_group_corrections([a.snapshot(),b.snapshot()],x[:32],y[:32]);self.assertGreater(w[0],w[1]);self.assertLess(np.mean((group.predict(x[32:])-y[32:])**2),np.mean((glob.predict(x[32:])-y[32:])**2));self.assertIsNotNone(group.history.lower)
        p=group.predict(x);a.revoke('1');np.testing.assert_array_equal(group.predict(x),p)
    def test_no_bounds_no_cert(self):
        b=self.bank(False);self.add(b,np.eye(2),np.zeros(2),1)
        with self.assertRaises(ValueError):b.snapshot().predict_checked([[0.,1.]],scope=b.scope)
        with self.assertRaises(ValueError):self.bank().append_snapshot(b.snapshot(),source_id='x')

    def test_group_compression_matches_explicit(self):
        from .metricspace import parts,kernel,center
        from .multirelation import standard
        rng=np.random.default_rng(18);x=rng.normal(size=(40,2));y=x+.1*rng.normal(size=x.shape);gs=[]
        for i,A in enumerate((np.eye(2),.5*np.eye(2),-np.eye(2))):
            b=self.bank();self.add(b,A,np.zeros(2),i);gs.append(b.snapshot())
        _,_,m,w=fit_group_corrections(gs,x[:28],y[:28]);self.assertGreater(w.sum(),0.)
        z,v,*_=standard(x[:28],x[28:]);K=kernel(parts(z,z),None,(0.,m.state[-2]));T=kernel(parts(v,z),None,(0.,m.state[-2]));E,G=center(K,T)
        # Recover chosen lambda by repeating the fold cold criterion independently.
        from .invariantspace import splits
        from .crossfitcertificate import _cold_paths
        loss={};a=np.concatenate([g.predict(x[:28]) for g in gs],1)
        for t,h in splits(28):
            for cfg,b,_,_ in _cold_paths(x[t],a[t],y[t],x[h],a[h]):loss[cfg]=loss.get(cfg,0.)+np.sum((y[h]-b)**2)
        cfg=min(loss,key=loss.get);H=np.linalg.solve(E+28*cfg[2]*np.eye(28),G.T).T
        def fit(q):return q.mean(0)+H@(q-q.mean(0))
        ref=fit(y[:28])+sum(ww*(g.predict(x[28:])-fit(g.predict(x[:28]))) for ww,g in zip(w,gs))
        np.testing.assert_allclose(m.predict(x[28:]),ref,rtol=1e-10,atol=1e-10)

    def test_audited_group_mutation_and_typed_obligation(self):
        from .weightedaffine import audit_group_corrections
        from crs_next.certificate import Evidence
        rng=np.random.default_rng(41);x=rng.normal(size=(90,2));y=x.copy();a=self.bank();b=self.bank();self.add(a,np.eye(2),np.zeros(2),1);self.add(b,-np.eye(2),np.zeros(2),2)
        args=([a.snapshot(),b.snapshot()],x[:30],y[:30],x[30:60],y[30:60])
        p,w=audit_group_corrections(*args,scope=a.scope)
        self.assertIsNotNone(p.candidate);self.assertEqual(p.obligation().kind,Evidence.EMPIRICAL)
        p.candidate.state[0][0,0]+=1.
        np.testing.assert_array_equal(p.predict(x[60:],scope=a.scope),p.baseline.predict(x[60:]))
        with self.assertRaises(ValueError):p.obligation()
        with self.assertRaises(ValueError):p.predict(x[60:],scope='other')
        with self.assertRaises(ValueError):audit_group_corrections(*args,scope='other')
