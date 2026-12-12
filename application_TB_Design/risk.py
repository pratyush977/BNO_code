"""Smooth conditional value-at-risk (CVaR) and constraint penalty.

Provides the optimized risk threshold, derivative weights, and curvature
actions for the sample-average risk formulation.
"""
import numpy as np
from scipy.special import expit
from scipy.optimize import brentq


def cvar(values, alpha, eps):
    """Minimize t + mean(softplus_eps(q-t))/(1-alpha) over t.

    Return risk, optimal threshold, derivative weights and diagonal curvature
    before elimination of the threshold (Schur complement).
    """
    q = np.asarray(values, dtype=float)
    if q.ndim != 1 or not q.size or not np.isfinite(q).all():
        raise ValueError('CVaR needs finite scalar samples.')
    if not 0 < alpha < 1 or eps <= 0:
        raise ValueError('Invalid CVaR confidence or smoothing.')
    pad = eps * (40 + abs(np.log(alpha) - np.log1p(-alpha)))
    t = brentq(lambda a: expit((q-a)/eps).mean()-(1-alpha),
               q.min()-pad, q.max()+pad, xtol=max(1e-15, eps*1e-10))
    x = (q-t)/eps
    s = expit(x)
    scale = q.size*(1-alpha)
    return (float(t + eps*np.logaddexp(0., x).sum()/scale), float(t),
            s/scale, expit(x)*expit(-x)/(eps*scale))


def curvature_action(curvature, directional_values):
    """Hessian action of CVaR with its scalar threshold eliminated."""
    k = np.asarray(curvature)
    v = np.asarray(directional_values)
    total = k.sum()
    if total <= np.finfo(float).tiny:
        return np.zeros_like(v)
    return k*(v - np.dot(k,v)/total)


def penalty(c, rho):
    """Squared positive-part exterior penalty, C1 and piecewise C2."""
    a = max(0., float(c))
    return 0.5*rho*a*a, rho*a, rho if c > 0 else 0.
