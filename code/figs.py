import numpy as np, json
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from model import *
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
base = dict(g=2.0, pi=0.2, k=1.0, th=0.08)

def index_only(P):
    g,pi,k=P['g'],P['pi'],P['k']
    def V(x):
        c0=W-pi*k*x/(1-pi); cs=W+x; cf=W-L+x
        if min(c0,cs,cf)<=0.02: return -1e9
        return EU(c0,cs,cf,effort(cs,cf,P),P)
    xs=np.linspace(-0.55,1.5,4101); vs=np.array([V(x) for x in xs]); x=xs[vs.argmax()]
    r=minimize_scalar(lambda x:-V(x),bounds=(x-0.002,x+0.002),method='bounded',options={'xatol':1e-10}); x=r.x
    c0=W-pi*k*x/(1-pi); cs=W+x; cf=W-L+x; e=effort(cs,cf,P)
    return dict(c0=c0,cs=cs,cf=cf,e=e,V=EU(c0,cs,cf,e,P),x=x)

def allreg(P, prev=None):
    o=dict(none=none(P), mutual=second_best(P,mutual=True), index=index_only(P), fb=first_best(P),
           sb=second_best(P, x0=None if prev is None else np.array([prev['sb'][f] for f in ('c0','cs','cf','e')])), ht=second_best(P,hidden=True, x0=None if prev is None else np.array([prev['ht'][f] for f in ('c0','cs','cf','e')])))
    g=P['g']
    for s in o.values():
        qq=q(s['e']); s['q']=qq; s['gain']=ce_gain(s['V'],P)
        am=qq*up(s['cs'],g)+(1-qq)*up(s['cf'],g); s['wedge']=1-P['k']*up(s['c0'],g)/am
        s['EcA']=qq*s['cs']+(1-qq)*s['cf']; s['cB']=s['c0']*P['k']**(-1/g)
        s['prem']=W-s['c0']; s['T']=s['cs']-W; s['I']=s['cf']-(W-L)-s['T']; s['cov']=s['I']/L
    return o

# Table 1: baseline by gamma at kappa=1
T1={}
for g in [0.5,1.0,2.0,4.0]:
    T1[g]=allreg(dict(base,g=g))
# Table 2: by kappa at gamma=2
T2={}
for k in [0.7,0.85,1.0,1.15,1.3]:
    T2[k]=allreg(dict(base,k=k))
json.dump(dict(T1={str(a):b for a,b in T1.items()},T2={str(a):b for a,b in T2.items()}),open('results.json','w'),indent=1,default=float)

def row(s): return f"c0={s['c0']:.3f} cs={s['cs']:.3f} cf={s['cf']:.3f} e={s['e']:.3f} q={s['q']:.3f} gain={100*s['gain']:.3f} wedge={s['wedge']:.3f} prem={s['prem']:.3f} T={s['T']:.3f} I={s['I']:.3f} cov={s['cov']:.3f} EcA={s['EcA']:.4f} cB={s['cB']:.4f}"
for g,o in T1.items():
    print('gamma',g)
    for n,s in o.items(): print('  %-7s'%n,row(s))
    print('   HT loss vs SB (bp of consumption):',1e4*(o['sb']['gain']-o['ht']['gain']))
for k,o in T2.items():
    print('kappa',k)
    for n,s in o.items(): print('  %-7s'%n,row(s))
    print('   HT loss vs SB (bp):',1e4*(o['sb']['gain']-o['ht']['gain']), ' index x=',o['index']['x'])

# sweeps over kappa
ks=np.linspace(0.6,1.4,41); S=[]; prev=None
for k in ks:
    prev=allreg(dict(base,k=k),prev); S.append(prev)
get=lambda r,f: np.array([s[r][f] for s in S])
# global check of agent deviations at HT optimum on sweep
mx=0
for k,s in zip(ks,S):
    bv,arg=check_deviation(s['ht'],dict(base,k=k)); mx=max(mx,bv-s['ht']['V'])
print('max deviation gain at HT optimum over kappa sweep:',mx)

fig,ax=plt.subplots(1,2,figsize=(6.6,2.9))
a=ax[0]
a.plot(ks,get('sb','cs'),'k-',label=r'$c_s$'); a.plot(ks,get('sb','c0'),'k--',label=r'$c_0$'); a.plot(ks,get('sb','cf'),'k:',label=r'$c_f$')
a.plot(ks,get('fb','cs'),color='0.6',lw=1,label=r'$c_A$ (first best)')
a.axhline(W-L,color='0.8',lw=0.6); a.set_xlabel(r'$\kappa$'); a.set_ylabel('consumption'); a.legend(frameon=False,fontsize=8); a.set_title('(a) Second-best contract',fontsize=10)
a=ax[1]
a.plot(ks,get('sb','T'),'k-',label=r'index payment $T$'); a.plot(ks,get('sb','I'),'k--',label=r'indemnity $I$'); a.plot(ks,get('sb','prem'),'k:',label=r'premium $P$')
a.axhline(0,color='0.8',lw=0.6); a.set_xlabel(r'$\kappa$'); a.legend(frameon=False,fontsize=8); a.set_title('(b) Two-layer decomposition',fontsize=10)
plt.tight_layout(); plt.savefig('../figures/fig_contract.pdf', metadata={'Creator':None,'Producer':None,'CreationDate':None}); plt.close()

fig,ax=plt.subplots(1,2,figsize=(6.6,2.9))
a=ax[0]
a.plot(ks,get('none','e'),color='0.6',lw=1,label='no insurance'); a.plot(ks,get('fb','e'),'k-.',label='first best')
a.plot(ks,get('mutual','e'),'k:',label='mutual'); a.plot(ks,get('sb','e'),'k-',label='second best'); a.plot(ks,get('index','e'),'k--',label='index only')
a.set_xlabel(r'$\kappa$'); a.set_ylabel(r'reskilling effort $e$'); a.legend(frameon=False,fontsize=7.5); a.set_title('(a) Effort',fontsize=10)
a=ax[1]
a.plot(ks,100*get('fb','gain'),'k-.',label='first best'); a.plot(ks,100*get('sb','gain'),'k-',label='second best')
a.plot(ks,100*get('index','gain'),'k--',label='index only'); a.plot(ks,100*get('mutual','gain'),'k:',label='mutual')
a.set_xlabel(r'$\kappa$'); a.set_ylabel('welfare gain (% of consumption)'); a.legend(frameon=False,fontsize=7.5); a.set_title('(b) Welfare',fontsize=10)
plt.tight_layout(); plt.savefig('../figures/fig_effort_welfare.pdf', metadata={'Creator':None,'Producer':None,'CreationDate':None}); plt.close()

# sweep over pi at kappa=1
pis=np.linspace(0.05,0.6,23); Sp=[]; prev=None
for p in pis:
    prev=allreg(dict(base,pi=p),prev); Sp.append(prev)
gp=lambda r,f: np.array([s[r][f] for s in Sp])
fig,ax=plt.subplots(1,2,figsize=(6.6,2.9))
a=ax[0]
a.plot(pis,gp('none','e'),color='0.6',lw=1,label='no insurance'); a.plot(pis,gp('fb','e'),'k-.',label='first best'); a.plot(pis,gp('sb','e'),'k-',label='second best')
a.set_xlabel(r'$\pi$'); a.set_ylabel(r'reskilling effort $e$'); a.legend(frameon=False,fontsize=8); a.set_title('(a) Effort',fontsize=10)
a=ax[1]
a.plot(pis,gp('sb','cov'),'k--',label=r'indemnity share $I/L$'); a.plot(pis,gp('sb','wedge'),'k-',label=r'index wedge $\tau$'); a.plot(pis,gp('sb','T')/L,'k:',label=r'index payment $T/L$')
a.set_xlabel(r'$\pi$'); a.legend(frameon=False,fontsize=8); a.set_title('(b) Contract',fontsize=10)
plt.tight_layout(); plt.savefig('../figures/fig_pi.pdf', metadata={'Creator':None,'Producer':None,'CreationDate':None}); plt.close()
print('pi sweep: sb e',gp('sb','e')[[0,6,12,22]],'cov',gp('sb','cov')[[0,6,12,22]],'wedge',gp('sb','wedge')[[0,6,12,22]], 'T', gp('sb','T')[[0,6,12,22]])
print('kappa sweep monotone e_sb:',np.all(np.diff(get('sb','e'))>0),' e_fb:',np.all(np.diff(get('fb','e'))>0),' e_index:',np.all(np.diff(get('index','e'))>0))
print('kappa_bar index-only (gamma=2):', (q(none(base)['e'])*1+(1-q(none(base)['e']))*up(W-L,2))/1)
d=get('index','gain')-get('mutual','gain'); i=np.where(d<0)[0][0]; print('crossover kappa between',ks[i-1],ks[i])
gap=100*(get('fb','gain')-get('sb','gain')); print('FB-SB gap range',gap.min(),gap.max(), 'at k=.7,1.3:',np.interp([.7,1.3],ks,gap))
