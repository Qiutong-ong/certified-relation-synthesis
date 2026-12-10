"""Check correctness counts, independently of machine-specific timings."""
import pandas as pd
from pathlib import Path
R = Path(__file__).parent

def main():
    a = pd.read_csv(R/'audit.csv'); assert len(a)==432 and a.accept_equal.all()
    r = pd.read_csv(R/'replay.csv'); assert len(r)==120 and r.passed.all()
    c = pd.read_csv(R/'cross_audit.csv'); assert c.n.sum()==120000 and (c.n==c.cross_pass).all()
    n = pd.read_csv(R/'noise.csv'); assert len(n)==144 and n.feasible.sum()==881 and n.missed.sum()==0 and n.true_retained.all()
    s = pd.read_csv(R/'join_audit.csv'); assert s.cases.sum()==1200 and s.true_retained.sum()==1200 and s.feasible.sum()==9657 and s.missed.sum()==0
    f = pd.read_csv(R/'fair_audit.csv'); assert len(f)==16 and f.accept_equal.all()
    print('All recorded correctness checks passed.')
if __name__=='__main__': main()
