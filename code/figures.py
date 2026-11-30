"""Draws the figures of the paper from the stored results: Figures 1 to 3 of the article and Figure A1 of the
Supporting Information. Run from the code/ folder after the other scripts:  python figures.py
The images are written to ../figures/."""
import os, pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
os.makedirs('../figures',exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b8b7b0','axes.labelcolor':'#52514e','xtick.color':'#52514e','ytick.color':'#52514e'})
BLUE,ORANGE,AQUA,GREY,INK='#2a78d6','#eb6834','#1baf7a','#8a897f','#0b0b0b'; MET={'G':'Gold','S':'Silver'}
num=lambda v:('%.2f'%v).replace('-','−'); pcs=lambda v:'%.0f%%'%(100*v); w=0.36
def grid(ax): ax.yaxis.grid(True,color='#e6e5e0',lw=0.6); ax.set_axisbelow(True)

# Figure 1: R2 of XGBoost at the 20-day horizon under the five steps of the regression ladder
LR=pd.read_pickle('ladder_reg.pkl')
cols=['A_levels_random_R2','B_returns_sameday_random_R2','C_returns_lagged_random_R2','D_returns_lagged_chrono_R2oos','E_returns_lagged_chrono_gap_R2oos']
lab=['A: prices,\nrandom split','B: returns, same-\nperiod predictors','C: lagged predictors,\nrandom split','D: chronological\nsplit','E: chronological\nwith gap']
fig,ax=plt.subplots(figsize=(6.5,2.9)); x=np.arange(5)
for i,(m,c) in enumerate([('G',BLUE),('S',ORANGE)]):
    v=LR[(LR.metal==m)&(LR.h==20)&(LR.model=='XGB')][cols].values[0]; ax.bar(x+(i-.5)*(w+0.03),v,w,color=c,label=MET[m])
    for xi,vi in zip(x,v): ax.text(xi+(i-.5)*(w+0.03),vi+(0.02 if vi>=0 else -0.08),num(vi),ha='center',fontsize=8,color=INK)
ax.axhline(0,color='#52514e',lw=0.8); ax.set_xticks(x); ax.set_xticklabels(lab,fontsize=8); ax.set_ylabel('R²'); ax.set_ylim(-0.28,1.1); grid(ax); ax.legend(frameon=False,loc='upper right')
fig.tight_layout(); fig.savefig('../figures/fig1.png',dpi=220); plt.close(fig)

# Figure 2: directional accuracy of the random forest by horizon
LD=pd.read_pickle('ladder_dir.pkl')
fig,axs=plt.subplots(1,2,figsize=(6.5,2.9),sharey=True)
ser=[('V1_random',BLUE,'Random split'),('V3_chrono_gap',ORANGE,'Chronological with gap'),('V5_recursive_purged',AQUA,'Recursive, purged')]
for ax,m in zip(axs,['G','S']):
    g=LD[(LD.metal==m)&(LD.series=='raw')].sort_values('h'); hx=np.arange(4)
    for col,c,l in ser: ax.plot(hx,g[col].values,color=c,lw=2,marker='o',ms=5,label=l)
    ax.plot(hx,g['majority_test'].values,color=GREY,lw=1.5,ls='--',label='Majority class')
    for col in ('V1_random','V5_recursive_purged'): ax.text(3.1,g[col].values[-1],pcs(g[col].values[-1]),va='center',fontsize=8,color=INK)
    ax.set_xticks(hx); ax.set_xticklabels(['1','5','10','20']); ax.set_xlim(-0.2,3.7); ax.set_xlabel('Horizon (days)'); ax.set_title(MET[m],fontsize=10,color=INK,loc='left'); grid(ax); ax.set_ylim(0.3,1.0)
axs[0].set_ylabel('Directional accuracy'); axs[0].yaxis.set_major_formatter(PercentFormatter(1.0,decimals=0))
h_,l_=axs[0].get_legend_handles_labels(); fig.legend(h_,l_,frameon=False,ncol=4,loc='lower center',fontsize=8,bbox_to_anchor=(0.5,-0.02)); fig.tight_layout(rect=(0,0.07,1,1)); fig.savefig('../figures/fig2.png',dpi=220); plt.close(fig)

# Figure 3: daily recursive evaluation with and without purging
DY=pd.concat([pd.read_pickle('rob_daily_G.pkl'),pd.read_pickle('rob_daily_S.pkl')]); keys=[('G',10),('G',20),('S',10),('S',20)]
val=lambda col:[float(DY[(DY.metal==m)&(DY.h==h)][col].iloc[0]) for m,h in keys]
a,b,nv=val('daily_nopurge'),val('daily_purged'),val('majority'); fig,ax=plt.subplots(figsize=(6.5,2.9)); x=np.arange(4)
ax.bar(x-(w+0.03)/2,a,w,color=BLUE,label='Unpurged (training includes labels not yet observable)'); ax.bar(x+(w+0.03)/2,b,w,color=ORANGE,label='Purged (observable labels only)')
for xi,(va,vb,vn) in enumerate(zip(a,b,nv)):
    ax.text(xi-(w+0.03)/2,va+0.015,pcs(va),ha='center',fontsize=8,color=INK); ax.text(xi+(w+0.03)/2,vb+0.015,pcs(vb),ha='center',fontsize=8,color=INK)
    ax.plot([xi-0.42,xi+0.42],[vn,vn],color=GREY,lw=1.5,ls='--',label='Majority class' if xi==0 else None)
ax.set_xticks(x); ax.set_xticklabels([f'{MET[m]}, h={h}' for m,h in keys]); ax.set_ylim(0,1.05); ax.yaxis.set_major_formatter(PercentFormatter(1.0,decimals=0)); grid(ax); ax.set_ylabel('Directional accuracy')
ax.legend(frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(0.5,-0.12),ncol=1); fig.savefig('../figures/fig3.png',dpi=220,bbox_inches='tight'); plt.close(fig)

# Figure A1: rolling volatility and the dated breaks in variance
RES=pickle.load(open('breaks.pkl','rb'))['res']
fig,axs=plt.subplots(2,1,figsize=(6.5,4.6),sharex=True)
for ax,m in zip(axs,['G','S']):
    r=RES[m]['ret']; v=r.rolling(21).std()*np.sqrt(252)*100
    ax.plot(v.index,v.values,color=BLUE,lw=0.9,label='21-day rolling volatility')
    for i,g in enumerate(RES[m]['regimes']): ax.plot([g['start'],g['end']],[100*g['vol']]*2,color=ORANGE,lw=2,label='Regime volatility' if i==0 else None)
    for i,d in enumerate(RES[m]['k2_dates']): ax.axvline(d,color=GREY,lw=1,ls='--',label='Variance break' if i==0 else None)
    ax.set_title(MET[m],loc='left',fontsize=9,fontweight='bold',color=INK); ax.set_ylabel('% p.a.'); grid(ax); ax.set_ylim(0,None)
axs[0].legend(frameon=False,fontsize=8,loc='upper left',ncol=3); fig.tight_layout(); fig.savefig('../figures/figA1.png',dpi=220); plt.close(fig)
print('figures written to ../figures')
