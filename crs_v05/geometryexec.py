"""Shared query and fold geometry operations (SECA.29).
No persistent cache of mutable model arrays: reuse is confined to one call.
"""
import numpy as np
from .continual import _key
from .synth import OPS


def law_values(X, laws):
    """Evaluate shared expression nodes once, preserving each law's sum order.

    Invalid values are deliberately retained for the caller's row guard.
    Unlike training-library evaluation, this never drops an entire law.
    """
    memo={}
    def evaluate(node):
        key=_key(node)
        if key not in memo:
            if type(node) is int: v=X[:,node]
            elif type(node) is float: v=node
            else: v=OPS[node[0]](*(evaluate(t) for t in node[1:]))
            memo[key]=v
        return memo[key]
    out=np.empty((len(X),len(laws)))
    with np.errstate(all='ignore'):
        for j,law in enumerate(laws):
            y=np.zeros(len(X))
            for node,w in law: y+=w*evaluate(node)
            out[:,j]=y
    return out


def linear(z,r):
    if not r.shape[1]:return np.zeros((len(z),len(r)))
    return z@r.T/r.shape[1]


def norm(z):
    return np.sum(z*z,1)/z.shape[1]


def distance(l,zn,rn):
    return np.maximum(0.,zn[:,None]+rn[None,:]-2*l)


def paired_parts(x,v):
    """One training norm evaluation shared by train/train and query/train."""
    l=linear(x,x);t=linear(v,x)
    if not x.shape[1]:return (l,np.zeros_like(l)),(t,np.zeros_like(t))
    xn=norm(x);vn=norm(v)
    return (l,distance(l,xn,xn)),(t,distance(t,vn,xn))
