"""Recomputes, from the dataset and the stored forecasts, the numbers that the other scripts do not write out:
Table 1 (descriptive statistics), the sub-period tests and the Holm adjustment of Section 6, and the regression
ladder of Table 4. Run from the code/ folder:  python verify_tables.py [ladder]
The optional argument 'ladder' also re-estimates the regression ladder (a few minutes)."""
from common import *
import pickle, sys
from scipy import stats as st
from statsmodels.tsa.stattools import adfuller
pd.set_option('display.width',220); pd.set_option('display.max_columns',30)

print('=== Table 1: daily log returns in %')
for name in ['Gold','Silver']:
    lp=np.log(D[name]); r=100*lp.diff().dropna()
    print(name,'N',len(r),'mean %.3f sd %.3f min %.2f max %.2f skew %.2f exkurt %.2f'%(r.mean(),r.std(),r.min(),r.max(),st.skew(r),st.kurtosis(r)),
          'ADF p log price %.2f returns %.4f'%(adfuller(lp.dropna())[1],adfuller(r)[1]),'AC1 %.3f'%r.autocorr(1),
          '| annualised sd %.1f'%(r.std()*np.sqrt(252)),'| first %.1f last %.1f max %.1f on %s'%(D[name].iloc[0],D[name].iloc[-1],D[name].max(),D[name].idxmax().date()))
print('corr gold-silver returns %.2f'%np.log(D.Gold).diff().corr(np.log(D.Silver).diff()))

MODELS=['Mean','ARIMA','Ridge_own','Ridge_all','RF_own','RF_all','XGB_own','XGB_all','LSTM','GRU']
def load(m,h): return pd.read_pickle(f'wf_{m}_{h}.pkl').join(pd.read_pickle(f'nn_{m}_{h}.pkl')[['LSTM','GRU']],how='inner')
print('\n=== Sub-periods (Section 6): 2021-2023 and 2024-2026')
rows=[]
for m in ['G','S']:
    for h in H:
        R=load(m,h)
        for per,S in [('2021-2023',R[R.index<'2024-01-01']),('2024-2026',R[R.index>='2024-01-01'])]:
            y=S.y.values
            for k in MODELS:
                e=y-S[k].values; rows.append(dict(metal=m,h=h,period=per,model=k,n=len(S),R2=1-(e**2).mean()/(y**2).mean(),DM_p=dm_test(e,y,h)[1],up=(y>0).mean()))
SUB=pd.DataFrame(rows)
SUB.to_pickle('rob_sub.pkl')
print('tests',len(SUB),'p<0.05:',int((SUB.DM_p<0.05).sum()),'smallest:'); print(SUB.sort_values('DM_p').head(3).round(3).to_string())

def holm(p):
    p=np.asarray(p,float); o=np.argsort(p); n=len(p); adj=np.empty(n); run=0
    for r_,i in enumerate(o): run=max(run,min(1,(n-r_)*p[i])); adj[i]=run
    return adj
print('\n=== Holm adjustment (Table 11)')
T=pickle.load(open('results.pkl','rb')); A=T['main']; A=A[A.model!='RW']; S=T['strat']; S=S[S.model!='Mean']
for nm,p in [('Accuracy vs random walk (DM)',A.DM_p.dropna().values),('Directional accuracy vs always-up',A.DirDM_p.dropna().values),('Sharpe ratio vs buy and hold',S.sharpe_diff_p.values),('Clark-West, all predictors vs own',T['nest'].CW_p.values),('Clark-West vs zero forecast (Section 6)',T['cw_zero'].CW_p.values)]:
    a=holm(p); print('%-40s tests %d  min raw p %.3f  min Holm p %.2f  significant after %d'%(nm,len(p),p.min(),a.min(),int((a<0.05).sum())))
print('strategies with higher Sharpe than buy and hold:',int((S.sharpe>S.bh_sharpe).sum()),'of',len(S))

if len(sys.argv)>1 and sys.argv[1]=='ladder':
    print('\n=== Regression ladder (Table 4)')
    from ladder import regression_ladder
    L=pd.DataFrame(regression_ladder('G')+regression_ladder('S')); print(L.round(3).to_string())
    old=pd.read_pickle('ladder_reg.pkl'); num=[c for c in L.columns if c not in('metal','h','model')]
    print('max abs difference from stored ladder_reg.pkl: %.4f'%np.abs(L[num].values-old[num].values).max())
