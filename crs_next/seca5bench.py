"""Paired real-data learning comparison. Pass a verified v0.5 source directory.

Fixed seeds, paired identical data and separate train/validation/test rows.
Earlier runs on the development panel informed the implementation; the second
panel contains four additional datasets and new splits on five existing ones.
Grouped Grunfeld holdout by firm; macrodata chronological.
"""
import json, sys, time
from pathlib import Path
from statistics import median
import numpy as np
from sklearn.datasets import load_diabetes, load_linnerud
import statsmodels.api as sm
from threadpoolctl import threadpool_limits
from crs_v05 import solve
from crs_v05.synth import cost


def data():
    x, y = load_diabetes(return_X_y=True)
    yield 'diabetes', x, y, None
    x, y = load_linnerud(return_X_y=True)
    yield 'linnerud_weight', x, y[:, 0], None
    for name in ('fair','engel','statecrime','stackloss'):
        d = getattr(sm.datasets, name).load_pandas()
        yield name, np.asarray(d.exog, float), np.asarray(d.endog, float), None
    d = sm.datasets.grunfeld.load_pandas().data
    yield 'grunfeld', d[['value','capital','year']].to_numpy(float), d['invest'].to_numpy(float), d['firm'].to_numpy()
    d = sm.datasets.macrodata.load_pandas().data
    yield 'macrodata', d[['realgdp','realinv','realgovt','realdpi','unemp','infl','realint']].to_numpy(float), d['realcons'].to_numpy(float), 'time'


def splits(x, y, group, seed):
    if isinstance(group, str):
        # Three strictly chronological cutoffs. Never use future rows to fit.
        n = len(y); a = int(n * (0.50 + 0.05*(seed-811))); b = int(n*(0.70+0.05*(seed-811)))
        return np.arange(a), np.arange(a,b), np.arange(b,n)
    rng = np.random.default_rng(seed)
    if group is not None:
        levels = np.unique(group); order = rng.permutation(levels); a,b = int(len(order)*.6),int(len(order)*.8)
        return tuple(np.flatnonzero(np.isin(group, g)) for g in np.split(order,[a,b]))
    order = rng.permutation(len(y)); a,b = max(8,int(len(y)*.6)),int(len(y)*.8)
    return np.split(order,[a,b])


def confirm_data():
    for name in ('copper','longley','scotland','randhie'):
        d = getattr(sm.datasets,name).load_pandas()
        yield name, np.asarray(d.exog,float), np.asarray(d.endog,float), None
    for name,x,y,g in data():
        if name in ('linnerud_weight','stackloss','statecrime','engel','grunfeld'):
            yield name,x,y,g


# Official tag v0.5, verified against GitHub blob hashes in the audit.
REFERENCE_BLOBS = {
    'synth.py':'554037b777aa76565b69996741f9eb2c192dd0dd',
    'stable.py':'c58832da290988a224a598f3b27ae905916b0b4e',
    'regions.py':'78c8a5d90d2aa765b57ce6ab526a4c17b9c49d25',
    'balance.py':'c1aded7f207d1fc7fb9172709f818da890d564cf',
    'constants.py':'ca1aa11a006c42270f6b3728849b8ad2c1e61035',
    'scale.py':'ab5c13e4e8a756702f8d4c1f25936412ec65b283',
    'growth.py':'2af68b5b73c75eebcb3a48a3bb31cdf65fdfa420',
    'fast.py':'49939be87e0ba298b73e14aa2240d796227ef882',
    'tolerant.py':'b675302e52c60f0e2169b54b8bb34ab6b51abc85',
    'calibration.py':'f393053814f97b6aae41a061e120ef0f264c8f63',
    'bank.py':'468c9cba703bbbe95b3017d2fbf63253ba5131ed',
    '__init__.py':'a972d98b6034669f092479769024ee22a7540658',
}


def load_reference(refdir):
    """Load the actual release code under an isolated package name."""
    import hashlib
    import importlib.util
    root = Path(refdir)
    options = (root / 'v05_reference', root / 'crs_v05', root)
    source = next((p for p in options if (p/'synth.py').is_file()), None)
    if source is None:
        raise ValueError('provide a v0.5 checkout or directory containing v05_reference')
    for name, expected in REFERENCE_BLOBS.items():
        b = (source/name).read_bytes()
        actual = hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()
        if actual != expected:
            raise ValueError(f'v0.5 source mismatch: {name}')
    spec = importlib.util.spec_from_file_location('v05_reference', source/'__init__.py', submodule_search_locations=[str(source)])
    module = importlib.util.module_from_spec(spec)
    sys.modules['v05_reference'] = module
    spec.loader.exec_module(module)
    return module.solve


def main(out, refdir, panel='development', repeats='3'):
    repeats = int(repeats)
    if panel not in ('development','confirmation','symbolic') or repeats<1:
        raise ValueError('unknown panel or invalid repeats')
    original = load_reference(refdir)
    records = []
    with threadpool_limits(limits=1):
        panels = {'development': (data(), (811,812,813)),
                  'confirmation': (confirm_data(), (901,902,903)),
                  'symbolic': ((r for r in data() if r[0] in ('engel','grunfeld','stackloss','statecrime')), (821,822,823))}
        datasets, seeds = panels[panel]
        for name,x,y,group in datasets:
            for seed in seeds:
                a,b,c = splits(x,y,group,seed)
                methods = {'v05':lambda:original(x[a],y[a],x[b],y[b],mode='stable'),
                           'new_stable':lambda:solve(x[a],y[a],x[b],y[b],mode='stable'),
                           'new_adaptive':lambda:solve(x[a],y[a],x[b],y[b],mode='adaptive')}
                if panel == 'symbolic':
                    methods = {'v05': lambda:original(x[a],y[a],x[b],y[b],mode='auto'),
                               'new_auto': lambda:solve(x[a],y[a],x[b],y[b],mode='auto')}
                row={'data':name,'seed':seed,'sizes':[len(a),len(b),len(c)],'outcomes':{}}
                for rep in range(repeats):
                    for key in np.random.default_rng(seed+rep).permutation(list(methods)):
                        start=time.perf_counter(); m=methods[key](); p=m.predict(x[c]); elapsed=time.perf_counter()-start
                        rmse=float(np.sqrt(np.mean((p-y[c])**2))); nrmse=rmse/max(float(y[c].std()),1e-15)
                        vpred=m.predict(x[b]); val=float(np.sqrt(np.mean((vpred-y[b])**2))/max(float(y[a].std()),1e-15))
                        dest=row['outcomes'].setdefault(key,dict(nrmse=nrmse,validation=val,complexity=sum(map(cost,m.nodes))+2*len(m.nodes),times=[]))
                        dest['times'].append(elapsed)
                for dest in row['outcomes'].values(): dest['seconds']=median(dest['times'])
                records.append(row); Path(out).write_text(json.dumps(records,indent=2)); print(name,seed,[(k,round(v['nrmse'],4),round(v['seconds'],4)) for k,v in row['outcomes'].items()],flush=True)

if __name__=='__main__': main(*sys.argv[1:])
