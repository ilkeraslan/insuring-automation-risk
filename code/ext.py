import numpy as np, json
from scipy.optimize import brentq
import model
from model import *
from figs_lib import allreg
base = dict(g=2.0, pi=0.2, k=1.0, th=0.08)
# --- selection extension: fixed failure prob p, index cover x(p) at price kappa
def xopt(p,k,g=2.0,pi=0.2):
    f=lambda x: -k*up(W-pi*k*x/(1-pi),g)+(1-p)*up(W+x,g)+p*up(W-L+x,g)
    return brentq(f,-0.55,3.0)
for k in [0.7,1.0,1.3]:
    ps=np.linspace(0.2,0.8,13); xs=np.array([xopt(p,k) for p in ps])
    mrs=up(W-L+xs,2)/up(W+xs,2); rho=ps/(1-ps)*mrs
    print('kappa',k,'x(p=.5)=%.3f'%xopt(.5,k),'MRS(p=.5)=%.3f'%(up(W-L+xopt(.5,k),2)/up(W+xopt(.5,k),2)),'rho increasing:',np.all(np.diff(rho)>0),'MRS range %.2f-%.2f'%(mrs.min(),mrs.max()))
print('MRS no index', up(W-L,2)/up(W,2))
# --- sensitivity
rows=[]
def run(label,**kw):
    for a,b in kw.items():
        if a=='L': model.L=b
        if a=='Q0': model.Q0=b
    P=dict(base); 
    if 'th' in kw: P['th']=kw['th']
    o=allreg(P); s=o['sb']
    r=dict(label=label,T=s['T'],cov=s['I']/model.L,e=s['e'],tau=s['wedge'],gain=100*s['gain'],mut=o['mutual']['gain']/s['gain'],idx=o['index']['gain']/s['gain'],fb=100*o['fb']['gain'],loss=1e4*(s['gain']-o['ht']['gain']),dc=s['EcA']-s['cB'])
    rows.append(r); print({k:(round(v,3) if not isinstance(v,str) else v) for k,v in r.items()})
    model.L=0.4; model.Q0=0.25
run('baseline')
run('L=0.25',L=0.25); run('L=0.55',L=0.55)
run('q0=0.10',Q0=0.10); run('q0=0.40',Q0=0.40)
run('th=0.04',th=0.04); run('th=0.16',th=0.16)
json.dump(rows,open('sens.json','w'),indent=1,default=float)
# --- loss vs tau^2 over gamma
for g in [1.0,1.5,2.0,3.0,4.0,6.0]:
    o=allreg(dict(base,g=g)); print('gamma',g,'tau %.4f loss bp %.3f ratio loss/tau^2 %.1f'%(o['sb']['wedge'],1e4*(o['sb']['gain']-o['ht']['gain']),1e4*(o['sb']['gain']-o['ht']['gain'])/o['sb']['wedge']**2))
