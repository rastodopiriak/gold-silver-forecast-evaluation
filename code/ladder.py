from common import *
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
rng=np.random.RandomState(0)
# ---------- technical indicators (13 inputs, as in Sadorsky 2021) ----------
def ema(x,n): return x.ewm(span=n,adjust=False).mean()
def wilder(x,n): return x.ewm(alpha=1/n,adjust=False).mean()
def indicators(o):
    C,Hh,L,V=o.close,o.high,o.low,o.volume; X=pd.DataFrame(index=o.index)
    d=C.diff(); X['RSI']=100-100/(1+wilder(d.clip(lower=0),14)/wilder((-d).clip(lower=0),14))
    ll=L.rolling(14).min(); hh=Hh.rolling(14).max(); k=100*(C-ll)/(hh-ll)
    X['StoFASTK']=k; X['StoFASTD']=k.rolling(3).mean(); X['StoSLOWD']=X.StoFASTD.rolling(3).mean()
    up=Hh.diff(); dn=-L.diff(); pdm=up.where((up>dn)&(up>0),0.0); ndm=dn.where((dn>up)&(dn>0),0.0)
    tr=pd.concat([Hh-L,(Hh-C.shift()).abs(),(L-C.shift()).abs()],axis=1).max(axis=1); atr=wilder(tr,14)
    pdi=100*wilder(pdm,14)/atr; ndi=100*wilder(ndm,14)/atr; X['ADX']=wilder(100*(pdi-ndi).abs()/(pdi+ndi),14)
    X['MACD']=ema(C,12)-ema(C,26); X['MACDSignal']=ema(X.MACD,9)
    X['ROC']=C.pct_change(10)*100
    X['OBV']=(np.sign(d).fillna(0)*V).cumsum()
    X['MA200']=C.rolling(200).mean(); X['MA50']=C.rolling(50).mean()
    tp=(Hh+L+C)/3; mf=tp*V; pos=mf.where(tp.diff()>0,0.0).rolling(14).sum(); neg=mf.where(tp.diff()<0,0.0).rolling(14).sum()
    X['MFI']=100-100/(1+pos/neg.replace(0,np.nan))
    trh=np.maximum(Hh,C.shift()); trl=np.minimum(L,C.shift())
    ad=np.where(C>C.shift(),C-trl,np.where(C<C.shift(),C-trh,0.0)); X['WAD']=pd.Series(ad,index=o.index).cumsum()
    return X
def smooth(o,a=0.2):
    s=o.copy()
    for c in ['open','high','low','close']: s[c]=o[c].ewm(alpha=a,adjust=False).mean()
    return s
def rf(): return RandomForestClassifier(n_estimators=200,max_features=3,n_jobs=1,random_state=0)
def direction_ladder(sym,name):
    o=ohlcv(sym).loc['2015-12-01':'2026-11-11']; rows=[]
    for h in [1,5,10,20]:
        for tag,src in [('raw',o),('smooth',smooth(o))]:
            X=indicators(src); y=(src.close.shift(-h)-src.close>0).astype(float); ytrue=(o.close.shift(-h)-o.close>0).astype(float)
            ok=X.notna().all(axis=1)&src.close.shift(-h).notna()
            Xv=X[ok].values; yv=y[ok].values; yt=ytrue[ok].values; n=len(yv); cut=int(.8*n)
            res={'metal':name,'h':h,'series':tag,'n':n,'up_share':yv.mean()}
            # V1: random 80/20 split (5 repetitions)
            acc=[];accl=[]
            for s in range(5):
                perm=np.random.RandomState(s).permutation(n); tr,te=perm[:cut],perm[cut:]
                acc.append((rf().fit(Xv[tr],yv[tr]).predict(Xv[te])==yv[te]).mean())
                if tag=='raw':
                    sc=StandardScaler().fit(Xv[tr]); accl.append((LogisticRegression(max_iter=2000).fit(sc.transform(Xv[tr]),yv[tr]).predict(sc.transform(Xv[te]))==yv[te]).mean())
            res['V1_random']=np.mean(acc); res['V1_logit']=np.mean(accl) if accl else np.nan
            te=np.arange(cut,n); res['majority_test']=max(yv[te].mean(),1-yv[te].mean())
            # V2: chronological, no gap ; V3: chronological with gap h
            p2=rf().fit(Xv[:cut],yv[:cut]).predict(Xv[te]); res['V2_chrono']=(p2==yv[te]).mean()
            p3=rf().fit(Xv[:cut-h],yv[:cut-h]).predict(Xv[te]); res['V3_chrono_gap']=(p3==yv[te]).mean()
            if tag=='smooth': res['V3_vs_true_direction']=(p3==yt[te]).mean()
            if tag=='raw':
                sc=StandardScaler().fit(Xv[:cut-h]); res['V3_logit']=(LogisticRegression(max_iter=2000).fit(sc.transform(Xv[:cut-h]),yv[:cut-h]).predict(sc.transform(Xv[te]))==yv[te]).mean()
                # V4: recursive, refit every 21 days, training includes rows whose label is not yet known ; V5: purged
                p4=np.zeros(len(te)); p5=np.zeros(len(te))
                for b in range(0,len(te),21):
                    p=cut+b; q=te[b:b+21]
                    p4[b:b+21]=rf().fit(Xv[:p],yv[:p]).predict(Xv[q])
                    p5[b:b+21]=rf().fit(Xv[:p-h+1],yv[:p-h+1]).predict(Xv[q]) if h>1 else p4[b:b+21]
                res['V4_recursive_nopurge']=(p4==yv[te]).mean(); res['V5_recursive_purged']=(p5==yv[te]).mean()
                # significance of V5 vs majority-class benchmark (0/1 loss, NW lag h-1)
                maj=1.0 if yv[:cut].mean()>=.5 else 0.0
                s,pv=dm_test((p5!=yv[te]).astype(float),(maj!=yv[te]).astype(float),h,loss='abs'); res['V5_DM_stat']=s; res['V5_DM_p']=pv
                res['majority_train_rule_acc']=(maj==yv[te]).mean()
            rows.append(res); print(res,flush=True)
    return rows
# ---------- regression ladder ----------
def regression_ladder(metal):
    P=D.Gold if metal=='G' else D.Silver; lp=np.log(P); rows=[]
    lev=D[['DXY','US10Y','VIX','WTI','EURUSD','FedFunds_Effective','CPI_YoY_RefMonth']].ffill()
    chg=pd.DataFrame({'dDXY':np.log(D.DXY).diff(),'dEUR':np.log(D.EURUSD).diff(),'dY10':D.US10Y.diff(),'dVIX':np.log(D.VIX).diff(),'rWTI':D.WTI.pct_change().clip(-.3,.3)})
    Fb=base_features(); allf=OWN[metal]+CROSS[metal]+MACRO
    def models(): return {'Ridge':Ridge(alpha=1.0),'XGB':XGBRegressor(n_estimators=300,max_depth=3,learning_rate=0.03,subsample=0.8,colsample_bytree=0.8,n_jobs=2,random_state=0,verbosity=0)}
    for h in [1,20]:
        # A: price level target, same-day macro levels + lagged prices, MinMax on full sample
        XA=pd.concat([lev.shift(-h)]+[P.shift(k).rename(f'P_l{k}') for k in range(0,5)],axis=1); yA=P.shift(-h)
        okA=XA.notna().all(axis=1)&yA.notna(); XAv=MinMaxScaler().fit_transform(XA[okA].values); yAv=yA[okA].values
        # B: return target, contemporaneous (same-period) changes of macro variables
        XB=pd.concat([chg.rolling(h).sum().shift(-h),Fb[OWN[metal]]],axis=1); yR=lp.shift(-h)-lp
        okB=XB.notna().all(axis=1)&yR.notna(); XBv=StandardScaler().fit_transform(XB[okB].values); yBv=yR[okB].values
        # C-E: return target, lagged predictors only
        okC=Fb[allf].notna().all(axis=1)&yR.notna(); XCv=Fb[allf][okC].values; yCv=yR[okC].values
        for mname in ['Ridge','XGB']:
            r={'metal':metal,'h':h,'model':mname}
            def rand(Xv,yv,scale_inside=False):
                out=[]
                for s in range(5):
                    n=len(yv); perm=np.random.RandomState(s).permutation(n); c=int(.8*n); tr,te=perm[:c],perm[c:]
                    Xtr,Xte=Xv[tr],Xv[te]
                    if scale_inside: sc=StandardScaler().fit(Xtr); Xtr,Xte=sc.transform(Xtr),sc.transform(Xte)
                    out.append(r2_score(yv[te],models()[mname].fit(Xtr,yv[tr]).predict(Xte)))
                return np.mean(out)
            def chrono(Xv,yv,gap,zero=True):
                n=len(yv); c=int(.8*n); sc=StandardScaler().fit(Xv[:c-gap]); pr=models()[mname].fit(sc.transform(Xv[:c-gap]),yv[:c-gap]).predict(sc.transform(Xv[c:]))
                return 1-((yv[c:]-pr)**2).sum()/((yv[c:])**2).sum() if zero else r2_score(yv[c:],pr)
            r['A_levels_random_R2']=rand(XAv,yAv)
            r['A_levels_chrono_R2']=chrono(XAv,yAv,0,zero=False)
            r['B_returns_sameday_random_R2']=rand(XBv,yBv)
            r['C_returns_lagged_random_R2']=rand(XCv,yCv,True)
            r['D_returns_lagged_chrono_R2oos']=chrono(XCv,yCv,0)
            r['E_returns_lagged_chrono_gap_R2oos']=chrono(XCv,yCv,h)
            rows.append(r); print(r,flush=True)
    return rows
if __name__=='__main__' and len(__import__('sys').argv)>1 and __import__('sys').argv[0].endswith('ladder.py'):
    import sys
    m=sys.argv[1]; pd.DataFrame(direction_ladder({'G':'GC=F','S':'SI=F'}[m],m)).to_pickle(f'ladder_dir_{m}.pkl'); print('DONE',flush=True)
