import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings('ignore')
D=pd.read_pickle('../D.pkl')
OOS_START='2021-01-04'
H=[1,5,20]
def ohlcv(sym):
    j=json.load(open('../raw/y_'+sym+'.json'))['chart']['result'][0]
    idx=pd.to_datetime(j['timestamp'],unit='s',utc=True).tz_convert(j['meta']['exchangeTimezoneName']).tz_localize(None).normalize()
    q=j['indicators']['quote'][0]
    x=pd.DataFrame({k:q[k] for k in ['open','high','low','close','volume']},index=idx).astype(float)
    return x[~x.index.duplicated(keep='last')].dropna(subset=['close'])
def base_features():
    """Predictors for a forecast made at the settlement of the metal on day t.
    The metal's own history uses its settlement prices up to day t. Every other series is taken from day t-1 or earlier,
    because on day t it is fixed or published later than the metal settles: silver settles at 13:25 and gold at 13:30 New York time,
    crude oil at 14:30, and the dollar index, the Treasury yield and the VIX are end-of-day values. The effective federal funds
    rate of a day is published on the morning of the next bank business day, which can be later than the next trading day, so it is
    taken from day t-2. Inflation is dated by availability in final.py and is not lagged again. The EUR/USD noon rate of the
    Federal Reserve is not a predictor: the H.10 release publishes the daily rates of a week only on the following Monday."""
    F=pd.DataFrame(index=D.index)
    lg=np.log(D.Gold); ls=np.log(D.Silver)
    F['rG']=lg.diff(); F['rS']=ls.diff()
    for m in ['G','S']:
        r=F['r'+m]
        for k in range(1,5): F[f'r{m}_l{k}']=r.shift(k)
        F[f'vol{m}20']=r.rolling(20).std()
        F[f'mom{m}20']=r.rolling(20).sum()
        F[f'mom{m}60']=r.rolling(60).sum()
    L=lambda x: x.shift(1)                       # value of the previous trading day
    F['x_rG']=L(F['rG']); F['x_rS']=L(F['rS'])   # the other metal's return, previous day
    F['dGSR']=L((lg-ls).diff()); F['GSRdev']=L((lg-ls)-(lg-ls).rolling(250).mean())
    F['dDXY']=L(np.log(D.DXY).diff())
    F['dY10']=L(D.US10Y.diff()); F['Y10']=L(D.US10Y)
    F['dVIX']=L(np.log(D.VIX).diff()); F['VIX']=L(np.log(D.VIX))
    F['rWTI']=L(D.WTI.pct_change().clip(-.3,.3))
    F['dFFR']=D.FedFunds_Effective.diff(20).shift(2); F['FFR']=D.FedFunds_Effective.shift(2)
    F['CPI']=D.CPI_YoY_Available; F['dCPI']=D.CPI_YoY_Available.diff(21)
    F['realY']=L(D.US10Y)-D.CPI_YoY_Available
    return F
OWN={'G':['rG','rG_l1','rG_l2','rG_l3','rG_l4','volG20','momG20','momG60'],
     'S':['rS','rS_l1','rS_l2','rS_l3','rS_l4','volS20','momS20','momS60']}
CROSS={'G':['x_rS','dGSR','GSRdev'],'S':['x_rG','dGSR','GSRdev']}
MACRO=['dDXY','dY10','Y10','dVIX','VIX','rWTI','dFFR','FFR','CPI','dCPI','realY']
def ridge_time_cv(X,y,h,alphas=(1,10,100,1000,10000)):
    """Ridge with the penalty chosen on the last 20% of the training rows, separated from the fitting rows by h-1 rows,
    then re-estimated on all training rows. Returns a function that predicts from raw predictors."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    n=len(y); k=int(.8*n); fit=np.arange(0,k-(h-1)); val=np.arange(k,n)
    sc=StandardScaler().fit(X[fit]); best=None
    for a in alphas:
        e=((y[val]-Ridge(alpha=a).fit(sc.transform(X[fit]),y[fit]).predict(sc.transform(X[val])))**2).mean()
        if best is None or e<best[0]: best=(e,a)
    sc=StandardScaler().fit(X); m=Ridge(alpha=best[1]).fit(sc.transform(X),y)
    return lambda Q: m.predict(sc.transform(Q))
def target(metal,h):
    p=np.log(D.Gold if metal=='G' else D.Silver)
    return p.shift(-h)-p      # h-day log return from close t to close t+h
def nw_var(d,L):
    d=np.asarray(d,float); n=len(d); dm=d-d.mean(); g0=(dm@dm)/n; v=g0
    for k in range(1,L+1):
        w=1-k/(L+1); v+=2*w*(dm[k:]@dm[:-k])/n
    return v/n
from scipy import stats
def dm_test(e_model,e_bench,h,loss='se'):
    """DM with Newey-West (lag h-1) and Harvey-Leybourne-Newbold correction. Positive stat => model better than benchmark."""
    a=np.asarray(e_model,float); b=np.asarray(e_bench,float)
    d=(b**2-a**2) if loss=='se' else (b-a)
    n=len(d); v=nw_var(d,h-1)
    if v<=0: return np.nan,np.nan
    s=d.mean()/np.sqrt(v); k=np.sqrt((n+1-2*h+h*(h-1)/n)/n); s*=k
    return s, 1-stats.t.cdf(s,n-1)       # one-sided p: H1 model better
def cw_test(y,f_small,f_big,h):
    """Clark-West for nested models; positive => bigger model better. One-sided p."""
    y=np.asarray(y); a=np.asarray(f_small); b=np.asarray(f_big)
    f=(y-a)**2-((y-b)**2-(a-b)**2); v=nw_var(f,h-1); s=f.mean()/np.sqrt(v)
    return s,1-stats.norm.cdf(s)
