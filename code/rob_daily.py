from common import *
import sys, time
from ladder import indicators
from sklearn.ensemble import RandomForestClassifier
m=sys.argv[1]; sym={'G':'GC=F','S':'SI=F'}[m]
o=ohlcv(sym).loc['2015-12-01':'2026-11-11']; rows=[]
rf=lambda: RandomForestClassifier(n_estimators=100,max_features=3,n_jobs=1,random_state=0)
for h in [10,20]:
    X=indicators(o); y=(o.close.shift(-h)-o.close>0).astype(float); ok=X.notna().all(axis=1)&o.close.shift(-h).notna()
    Xv=X[ok].values; yv=y[ok].values; n=len(yv); cut=int(.8*n); te=np.arange(cut,n); p4=np.zeros(len(te)); p5=np.zeros(len(te)); t0=time.time()
    for i,p in enumerate(te):
        p4[i]=rf().fit(Xv[:p],yv[:p]).predict(Xv[p:p+1])[0]              # all rows before p, including labels not yet observable
        p5[i]=rf().fit(Xv[:p-h+1],yv[:p-h+1]).predict(Xv[p:p+1])[0]      # only rows whose label is known at p
    maj=1.0 if yv[:cut].mean()>=.5 else 0.0
    s4=dm_test((p4!=yv[te]).astype(float),(maj!=yv[te]).astype(float),h,loss='abs'); s5=dm_test((p5!=yv[te]).astype(float),(maj!=yv[te]).astype(float),h,loss='abs')
    r=dict(metal=m,h=h,n_test=len(te),daily_nopurge=(p4==yv[te]).mean(),daily_purged=(p5==yv[te]).mean(),majority=max(yv[te].mean(),1-yv[te].mean()),always_up=(maj==yv[te]).mean(),p_nopurge=s4[1],p_purged=s5[1])
    rows.append(r); print(r,round(time.time()-t0),flush=True)
pd.DataFrame(rows).to_pickle(f'rob_daily_{m}.pkl'); print('DONE',flush=True)
