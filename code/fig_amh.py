import json, datetime as dt, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
o=json.load(open('../crsp/crsp_output.json'))
f=lambda s:[dt.date.fromisoformat(a) for a,_ in s]; g=lambda s:[b for _,b in s]
d0=dt.date(2019,12,30); vw=o['VW']['cum_quarterly']; ew=o['EW']['cum_quarterly']
fig,ax=plt.subplots(figsize=(5.6,2.9))
ax.plot([d0]+f(vw),[1]+g(vw),'k-',label='value weighted'); ax.plot([d0]+f(ew),[1]+g(ew),'k--',label='equal weighted')
ax.axvline(dt.date(2022,11,30),color='0.6',lw=0.8); ax.text(dt.date(2022,12,20),1.42,'ChatGPT release',fontsize=8,color='0.3')
ax.axhline(1,color='0.85',lw=0.6); ax.set_ylabel('cumulative return (Jan 2020 = 1)'); ax.legend(frameon=False,fontsize=8,loc='upper left')
plt.tight_layout(); plt.savefig('../figures/fig_amh.pdf', metadata={'Creator':None,'Producer':None,'CreationDate':None})
