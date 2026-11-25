import numpy as np, json
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
import model
from model import *
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
base = dict(g=2.0, pi=0.2, k=1.0, th=0.08)

def index_only(P):
    g,pi,k=P['g'],P['pi'],P['k']
    def V(x):
        c0=W-pi*k*x/(1-pi); cs=W+x; cf=W-model.L+x
        if min(c0,cs,cf)<=0.02: return -1e9
        return EU(c0,cs,cf,effort(cs,cf,P),P)
    xs=np.linspace(-0.55,1.5,4101); vs=np.array([V(x) for x in xs]); x=xs[vs.argmax()]
    r=minimize_scalar(lambda x:-V(x),bounds=(x-0.002,x+0.002),method='bounded',options={'xatol':1e-10}); x=r.x
    c0=W-pi*k*x/(1-pi); cs=W+x; cf=W-model.L+x; e=effort(cs,cf,P)
    return dict(c0=c0,cs=cs,cf=cf,e=e,V=EU(c0,cs,cf,e,P),x=x)

def allreg(P, prev=None):
    o=dict(none=none(P), mutual=second_best(P,mutual=True), index=index_only(P), fb=first_best(P),
           sb=second_best(P, x0=None if prev is None else np.array([prev['sb'][f] for f in ('c0','cs','cf','e')])), ht=second_best(P,hidden=True, x0=None if prev is None else np.array([prev['ht'][f] for f in ('c0','cs','cf','e')])))
    g=P['g']
    for s in o.values():
        qq=q(s['e']); s['q']=qq; s['gain']=ce_gain(s['V'],P)
        am=qq*up(s['cs'],g)+(1-qq)*up(s['cf'],g); s['wedge']=1-P['k']*up(s['c0'],g)/am
        s['EcA']=qq*s['cs']+(1-qq)*s['cf']; s['cB']=s['c0']*P['k']**(-1/g)
        s['prem']=W-s['c0']; s['T']=s['cs']-W; s['I']=s['cf']-(W-model.L)-s['T']; s['cov']=s['I']/model.L
    return o

