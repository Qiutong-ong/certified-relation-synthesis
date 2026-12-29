"""A common policy for any nonempty finite number of labels and any fault budget."""
def budget(k):
    if type(k)!=int or k<0:raise ValueError("expected nonnegative integer")
    return k

def choose(peaks,sizes,k):
    """peaks[f][i] = largest supported deletion count in group i (including padding)."""
    budget(k)
    if not peaks:raise ValueError('no feasible explanation')
    if len(peaks)==1:return None
    if any(s<=k for s in sizes):raise ValueError('incomplete first pass')
    m=[max(v[i] for v in peaks.values()) for i in range(len(sizes))]
    j=m.index(max(m))
    # Two different labels must account for every extra visit, and
    # every cross-label pair must have at least one more deletion here.
    for i,s in enumerate(sizes):
        a,b=sorted(v[i] for v in peaks.values())[:2]
        # Maxima need not be attained by the same branch. This check
        # is necessary only. Soundness follows from the theorem.
        if a+b<s-k-1+(i==j):raise ArithmeticError('violated separation invariant')
    return j
