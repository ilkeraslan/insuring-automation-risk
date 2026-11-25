import numpy as np
from scipy.optimize import minimize, brentq

W, L, Q0 = 1.0, 0.4, 0.25

def u(c, g):
    return np.log(c) if abs(g-1) < 1e-12 else (c**(1-g)-1)/(1-g)
def up(c, g): return c**(-g)
def q(e):  return 1-(1-Q0)*np.exp(-e)
def qp(e): return (1-Q0)*np.exp(-e)
def psi(e, th):  return th*e**2/2
def psip(e, th): return th*e

def EU(c0, cs, cf, e, P):
    g, pi, th = P['g'], P['pi'], P['th']
    return (1-pi)*u(c0,g)+pi*(q(e)*u(cs,g)+(1-q(e))*u(cf,g))-psi(e,th)

def effort(cs, cf, P):
    g, pi, th = P['g'], P['pi'], P['th']
    d = u(cs,g)-u(cf,g)
    if d <= 0: return 0.0
    f = lambda e: pi*qp(e)*d-psip(e,th)
    return brentq(f, 0, 50)

def budget(c0, cs, cf, e, P):
    pi, k = P['pi'], P['k']
    return (1-pi)*(W-c0)+pi*k*(q(e)*(W-cs)+(1-q(e))*(W-L-cf))

def none(P):
    e = effort(W, W-L, P); return dict(c0=W, cs=W, cf=W-L, e=e, V=EU(W,W,W-L,e,P))

def first_best(P):
    g, pi, k, th = P['g'], P['pi'], P['k'], P['th']
    # cA = c0*k^(-1/g); effort: psi'(e) = u'(c0)*pi*k*q'(e)*L
    def resid(c0):
        cA = c0*k**(-1/g)
        e = brentq(lambda e: up(c0,g)*pi*k*qp(e)*L-psip(e,th), 0, 50)
        return budget(c0, cA, cA, e, P), cA, e
    c0 = brentq(lambda c: resid(c)[0], 0.2, 3)
    _, cA, e = resid(c0)
    return dict(c0=c0, cs=cA, cf=cA, e=e, V=EU(c0,cA,cA,e,P))

def second_best(P, hidden=False, mutual=False, x0=None):
    g, pi, k, th = P['g'], P['pi'], P['k'], P['th']
    best = None
    starts = [x0] if x0 is not None else []
    starts += [np.array([W, W-0.05, W-L+0.1, 0.5]), np.array([W-0.02, W-0.1, W-L+0.2, 0.3]),
               np.array([W, W, W-L, 0.8])]
    for s in starts:
        cons = [{'type':'eq','fun':lambda x: pi*qp(x[3])*(u(x[1],g)-u(x[2],g))-psip(x[3],th)}]
        if mutual:
            cons += [{'type':'eq','fun':lambda x: x[0]-W},
                     {'type':'eq','fun':lambda x: q(x[3])*(W-x[1])+(1-q(x[3]))*(W-L-x[2])}]
        else:
            cons += [{'type':'eq','fun':lambda x: budget(*x, P)}]
        if hidden:
            cons += [{'type':'eq','fun':lambda x: k*up(x[0],g)-q(x[3])*up(x[1],g)-(1-q(x[3]))*up(x[2],g)}]
        r = minimize(lambda x: -EU(*x, P), s, constraints=cons, method='SLSQP',
                     bounds=[(0.05,5)]*3+[(1e-6,20)], options={'ftol':1e-14,'maxiter':2000})
        if r.success and (best is None or -r.fun > best['V']+1e-12):
            best = dict(c0=r.x[0], cs=r.x[1], cf=r.x[2], e=r.x[3], V=-r.fun)
    return best

def ce_gain(V, P):
    """proportional consumption compensation on the no-insurance allocation"""
    g, pi, th = P['g'], P['pi'], P['th']
    n = none(P)
    f = lambda d: (1-pi)*u(W*(1+d),g)+pi*(q(n['e'])*u(W*(1+d),g)+(1-q(n['e']))*u((W-L)*(1+d),g))-psi(n['e'],th)-V
    return brentq(f, -0.5, 1.0)

def check_deviation(sol, P):
    """agent's global best response in (e, x) under hidden trading of the A-claim"""
    g, pi, k, th = P['g'], P['pi'], P['k'], P['th']
    bestv, arg = -1e9, None
    for x in np.linspace(-0.3, 0.3, 1201):
        c0 = sol['c0']-pi*k*x/(1-pi); cs = sol['cs']+x; cf = sol['cf']+x
        if min(c0,cs,cf) <= 0.01: continue
        e = effort(cs, cf, P); v = EU(c0, cs, cf, e, P)
        if v > bestv: bestv, arg = v, (e, x)
    return bestv, arg
