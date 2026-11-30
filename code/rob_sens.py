from common import *
import sys, time, pickle
from ladder import indicators
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBRegressor
out={}
# (1) direction ladder: other split points, 500 trees, long purged recursive test
rows=[]
for m,sym in [('G','GC=F'),('S','SI=F')]:
    o=ohlcv(sym).loc['2015-12-01':'2026-11-11']
    for h in [1,5,10,20]:
        X=indicators(o); y=(o.close.shift(-h)-o.close>0).astype(float); ok=X.notna().all(axis=1)&o.close.shift(-h).notna(); Xv=X[ok].values; yv=y[ok].values; n=len(yv); r=dict(metal=m,h=h)
        for share in [0.6,0.7]:
            c=int(share*n); te=np.arange(c,n)
            r[f'chrono_gap_{int(share*100)}']=(RandomForestClassifier(200,max_features=3,n_jobs=2,random_state=0).fit(Xv[:c-h],yv[:c-h]).predict(Xv[te])==yv[te]).mean(); r[f'majority_{int(share*100)}']=max(yv[te].mean(),1-yv[te].mean())
        if h==20:
            c=int(.8*n); te=np.arange(c,n); perm=np.random.RandomState(0).permutation(n)
            r['random_500trees']=(RandomForestClassifier(500,max_features=3,n_jobs=2,random_state=0).fit(Xv[perm[:c]],yv[perm[:c]]).predict(Xv[perm[c:]])==yv[perm[c:]]).mean()
            r['chrono_gap_500trees']=(RandomForestClassifier(500,max_features=3,n_jobs=2,random_state=0).fit(Xv[:c-h],yv[:c-h]).predict(Xv[te])==yv[te]).mean()
        c=int(.5*n); te=np.arange(c,n); p5=np.zeros(len(te))
        for b in range(0,len(te),21):
            p=c+b; p5[b:b+21]=RandomForestClassifier(200,max_features=3,n_jobs=2,random_state=0).fit(Xv[:p-h+1],yv[:p-h+1]).predict(Xv[te[b:b+21]])
        up=np.ones(len(te)); s=dm_test((p5!=yv[te]).astype(float),(up!=yv[te]).astype(float),h,loss='abs')
        r.update(long_purged=(p5==yv[te]).mean(),long_majority=max(yv[te].mean(),1-yv[te].mean()),long_n=len(te),long_p=s[1]); rows.append(r); print(r,flush=True)
out['dir']=pd.DataFrame(rows)
# (2) alternative settings for tree models in the main walk-forward
F=base_features(); rows=[]
CFG={'XGB_shallow':lambda:XGBRegressor(n_estimators=150,max_depth=2,learning_rate=0.02,subsample=0.8,colsample_bytree=0.8,min_child_weight=20,n_jobs=2,random_state=0,verbosity=0),
     'XGB_deep':lambda:XGBRegressor(n_estimators=500,max_depth=5,learning_rate=0.03,subsample=0.8,colsample_bytree=0.8,n_jobs=2,random_state=0,verbosity=0),
     'RF_leaf50':lambda:RandomForestRegressor(n_estimators=200,min_samples_leaf=50,max_features='sqrt',n_jobs=2,random_state=0),
     'RF_leaf5':lambda:RandomForestRegressor(n_estimators=200,min_samples_leaf=5,max_features='sqrt',n_jobs=2,random_state=0)}
for metal in ['G','S']:
    for h in [1,20]:
        y=target(metal,h); allf=OWN[metal]+CROSS[metal]+MACRO; ok=F[allf].notna().all(axis=1); first=np.where(ok)[0][0]; p0=F.index.searchsorted(pd.Timestamp(OOS_START)); last=len(F)-h-1
        pr={k:[] for k in CFG}; yy=[]
        for p in range(p0,last+1,21):
            blk=np.arange(p,min(p+21,last+1)); tr=np.arange(first,p-h+1); yy+=list(y.values[blk])
            for k,mk in CFG.items(): pr[k]+=list(mk().fit(F[allf].values[tr],y.values[tr]).predict(F[allf].values[blk]))
        yy=np.array(yy)
        for k in CFG:
            e=yy-np.array(pr[k]); s,p_=dm_test(e,yy,h); rows.append(dict(metal=metal,h=h,config=k,R2=1-(e**2).mean()/(yy**2).mean(),DM_p=p_)); print(rows[-1],flush=True)
out['cfg']=pd.DataFrame(rows)
# (3) neural nets: quick run (2 seeds, semi-annual refit) vs final (3 seeds, quarterly)
rows=[]
for metal in ['G','S']:
    for h in H:
        a=pd.read_pickle(f'nn_quick/nn_{metal}_{h}.pkl'); b=pd.read_pickle(f'nn_{metal}_{h}.pkl'); y=b.y.values
        for k in ['LSTM','GRU']: rows.append(dict(metal=metal,h=h,model=k,R2_quick=1-((y-a[k].values)**2).mean()/(y**2).mean(),R2_final=1-((y-b[k].values)**2).mean()/(y**2).mean(),corr_forecasts=np.corrcoef(a[k].values,b[k].values)[0,1]))
out['nn']=pd.DataFrame(rows); pickle.dump(out,open('rob_sens.pkl','wb')); print('DONE',flush=True)
