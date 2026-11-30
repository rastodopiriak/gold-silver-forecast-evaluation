from common import *
import sys, time
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from statsmodels.tsa.arima.model import ARIMA
F=base_features(); REFIT=21
def run(metal,h):
    y=target(metal,h); own=OWN[metal]; allf=own+CROSS[metal]+MACRO
    ok=F[allf].notna().all(axis=1); pos=np.arange(len(F)); idx=F.index
    first=np.where(ok)[0][0]; p0=idx.searchsorted(pd.Timestamp(OOS_START)); last=len(F)-h-1   # last origin with known label
    r=F['r'+metal]
    out={k:[] for k in ['date','y','RW','Mean','ARIMA','Ridge_own','Ridge_all','RF_own','RF_all','XGB_own','XGB_all','Ridge_all_3y','Ridge_all_5y','XGB_all_3y','XGB_all_5y']}
    for p in range(p0,last+1,REFIT):
        blk=np.arange(p,min(p+REFIT,last+1)); tr_end=p-h            # labels known at origin p
        tr=np.arange(first,tr_end+1); ytr=y.values[tr]
        M={}
        def fit_ridge(cols,tr_):
            g=ridge_time_cv(F[cols].values[tr_],y.values[tr_],h); return lambda q:g(F[cols].values[q])
        def fit_rf(cols,tr_):
            m=RandomForestRegressor(n_estimators=200,min_samples_leaf=20,max_features='sqrt',n_jobs=2,random_state=0).fit(F[cols].values[tr_],y.values[tr_]); return lambda q:m.predict(F[cols].values[q])
        def fit_xgb(cols,tr_):
            m=XGBRegressor(n_estimators=300,max_depth=3,learning_rate=0.03,subsample=0.8,colsample_bytree=0.8,min_child_weight=10,n_jobs=2,random_state=0,verbosity=0).fit(F[cols].values[tr_],y.values[tr_]); return lambda q:m.predict(F[cols].values[q])
        M['Ridge_own']=fit_ridge(own,tr); M['Ridge_all']=fit_ridge(allf,tr)
        M['RF_own']=fit_rf(own,tr); M['RF_all']=fit_rf(allf,tr)
        M['XGB_own']=fit_xgb(own,tr); M['XGB_all']=fit_xgb(allf,tr)
        for nm,w in [('3y',756),('5y',1260)]:
            trw=tr[-w:]; M['Ridge_all_'+nm]=fit_ridge(allf,trw); M['XGB_all_'+nm]=fit_xgb(allf,trw)
        for k,f in M.items(): out[k]+=list(f(blk))
        out['date']+=list(idx[blk]); out['y']+=list(y.values[blk]); out['RW']+=[0.0]*len(blk); out['Mean']+=[ytr.mean()]*len(blk)
        # ARIMA(1,0,1) on daily returns known up to p-1 at fit; filtered through each origin t
        rr=r.values[first:]; res=ARIMA(rr[:p-first],order=(1,0,1)).fit()
        for t in blk:
            a=res.apply(rr[:t-first+1]); out['ARIMA'].append(float(np.sum(a.forecast(h))))
    return pd.DataFrame(out).set_index('date')
if __name__=='__main__':
    for metal in (sys.argv[1:2] or ['G','S']):
        for h in ([int(sys.argv[2])] if len(sys.argv)>2 else H):
            t0=time.time(); R=run(metal,h); R.to_pickle(f'wf_{metal}_{h}.pkl'); print(metal,h,len(R),round(time.time()-t0),'s',flush=True)
    print('DONE',flush=True)
