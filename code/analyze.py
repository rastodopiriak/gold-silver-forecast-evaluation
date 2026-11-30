from common import *
import pickle
MODELS=['RW','Mean','ARIMA','Ridge_own','Ridge_all','RF_own','RF_all','XGB_own','XGB_all','LSTM','GRU']
def load(metal,h):
    R=pd.read_pickle(f'wf_{metal}_{h}.pkl')
    try: R=R.join(pd.read_pickle(f'nn_{metal}_{h}.pkl')[['LSTM','GRU']],how='inner')
    except FileNotFoundError: pass
    return R
P={'G':D.Gold,'S':D.Silver}
rows=[]; win=[]; nest=[]; strat=[]
def block_boot_sharpe_diff(a,b,L,B=5000,seed=0):
    rng=np.random.RandomState(seed); n=len(a); sh=lambda x:x.mean()/x.std() if x.std()>0 else 0
    obs=sh(a)-sh(b); d=[]
    for _ in range(B):
        st=rng.randint(0,n,size=int(np.ceil(n/L))); ix=np.concatenate([(s+np.arange(L))%n for s in st])[:n]
        d.append(sh(a[ix])-sh(b[ix]))
    d=np.array(d)
    # one-sided p for H1 'a has the higher Sharpe ratio': the bootstrap distribution is centred on the observed difference,
    # so d-obs approximates the distribution under the null of no difference; the second value is the uncentred percentile share
    return obs, (d-obs>=obs).mean(), (d<=0).mean()
for metal in ['G','S']:
    for h in H:
        R=load(metal,h); y=R.y.values; n=len(y); mse0=(y**2).mean()
        p0=P[metal].reindex(R.index).values; pact=p0*np.exp(y)
        up=(y>0).astype(float); maj=max(up.mean(),1-up.mean())
        for m in [c for c in MODELS if c in R.columns]:
            f=R[m].values; e=y-f
            s,pv=dm_test(e,y,h) if m!='RW' else (np.nan,np.nan)
            ppred=p0*np.exp(f); r2lev=1-((pact-ppred)**2).sum()/((pact-pact.mean())**2).sum()
            hit=((f>0)==(y>0)).astype(float) if m!='RW' else np.full(n,np.nan)
            ds,dp=dm_test(1-hit,1-up,h,loss='abs') if m!='RW' else (np.nan,np.nan)   # vs "always up"
            rows.append(dict(metal=metal,h=h,model=m,n=n,RMSE=np.sqrt((e**2).mean()),MAE=np.abs(e).mean(),R2_oos=1-(e**2).mean()/mse0,DM=s,DM_p=pv,R2_level=r2lev,
                             DirAcc=np.nanmean(hit),up_share=up.mean(),DirDM=ds,DirDM_p=dp,share_pred_up=(f>0).mean()))
        # H4: nested comparison own vs all
        for fam in ['Ridge','RF','XGB']:
            a,b=R[fam+'_own'].values,R[fam+'_all'].values
            cs,cp=cw_test(y,a,b,h); ds,dp=dm_test(y-b,y-a,h)
            nest.append(dict(metal=metal,h=h,family=fam,RMSE_own=np.sqrt(((y-a)**2).mean()),RMSE_all=np.sqrt(((y-b)**2).mean()),CW=cs,CW_p=cp,DM=ds,DM_p=dp))
        # H5: window length
        for fam in ['Ridge_all','XGB_all']:
            e={'exp':y-R[fam].values,'3y':y-R[fam+'_3y'].values,'5y':y-R[fam+'_5y'].values}
            d3=dm_test(e['3y'],e['exp'],h); d5=dm_test(e['5y'],e['exp'],h)
            win.append(dict(metal=metal,h=h,model=fam,RMSE_3y=np.sqrt((e['3y']**2).mean()),RMSE_5y=np.sqrt((e['5y']**2).mean()),RMSE_expanding=np.sqrt((e['exp']**2).mean()),
                            R2_3y=1-(e['3y']**2).mean()/mse0,R2_5y=1-(e['5y']**2).mean()/mse0,R2_exp=1-(e['exp']**2).mean()/mse0,DM_3y_vs_exp_p=d3[1],DM_5y_vs_exp_p=d5[1]))
        # H6: switching strategy: decide every h days; long metal if forecast>0 else cash at Fed funds; 5 bp per switch
        r1=P[metal].pct_change().shift(-1).reindex(R.index).values             # simple return from settlement t to settlement t+1
        cash=(D.FedFunds_Effective.reindex(R.index).values/100)/252
        ok=~np.isnan(r1); 
        bh=r1[ok]
        for m in [c for c in MODELS if c in R.columns and c not in('RW',)]:
            f=R[m].values; pos=np.zeros(n)
            for i in range(0,n,h): pos[i:i+h]=1.0 if f[i]>0 else 0.0
            sw=np.abs(np.diff(np.r_[1.0,pos]))            # start invested, as buy and hold
            ret=(pos*r1+(1-pos)*cash-sw*0.0005)[ok]
            ex=ret-cash[ok]; exb=bh-cash[ok]
            obs,pv,pv_pct=block_boot_sharpe_diff(ex,exb,max(h,10))
            # the same rule with the position taken one settlement later: the decision of day t is executed at the settlement of day t+1
            posd=np.r_[1.0,pos[:-1]]; swd=np.abs(np.diff(np.r_[1.0,posd])); exd=((posd*r1+(1-posd)*cash-swd*0.0005)-cash)[ok]
            pvd=block_boot_sharpe_diff(exd,exb,max(h,10))[1] if not np.array_equal(posd[ok],np.ones(ok.sum())) else 1.0
            strat.append(dict(sharpe_delayed=exd.mean()/exd.std()*np.sqrt(252) if exd.std()>0 else np.nan,sharpe_diff_p_delayed=pvd,metal=metal,h=h,model=m,ann_ret=ret.mean()*252,ann_vol=ret.std()*np.sqrt(252),sharpe=ex.mean()/ex.std()*np.sqrt(252) if ex.std()>0 else np.nan,
                              bh_ret=bh.mean()*252,bh_vol=bh.std()*np.sqrt(252),bh_sharpe=exb.mean()/exb.std()*np.sqrt(252),share_long=pos.mean(),switches=int(sw.sum()),sharpe_diff_p=pv,sharpe_diff_p_percentile=pv_pct,first=R.index[ok][0].date(),last_return_ends=D.index[D.index.get_loc(R.index[ok][-1])+1].date()))
# Section 6, nested benchmark: the zero forecast is nested in every model, so the comparison is repeated with Clark-West
cwz=[]
for metal in ['G','S']:
    for h in H:
        R=load(metal,h); y=R.y.values
        for m in [c for c in MODELS if c in R.columns and c!='RW']: cwz.append(dict(metal=metal,h=h,model=m,CW_p=cw_test(y,np.zeros(len(y)),R[m].values,h)[1]))
T=dict(main=pd.DataFrame(rows),nest=pd.DataFrame(nest),win=pd.DataFrame(win),strat=pd.DataFrame(strat),cw_zero=pd.DataFrame(cwz))
pickle.dump(T,open('results.pkl','wb'))
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
print(T['main'].round(4).to_string()); print(T['nest'].round(4).to_string()); print(T['win'].round(4).to_string()); print(T['strat'].round(3).to_string()); print(T['cw_zero'].round(4).to_string())
