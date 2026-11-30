"""Structural breaks in gold and silver returns and forecast accuracy by volatility regime.
Variance breaks: ICSS algorithm (Inclan and Tiao, 1994) with the kappa-2 statistic of Sanso, Arago and Carrion (2004),
which is robust to fat tails and conditional heteroskedasticity; the original Inclan-Tiao statistic is reported for comparison.
Mean breaks: least-squares break dates by dynamic programming (Bai and Perron, 1998, 2003), number of breaks chosen by BIC and LWZ."""
import numpy as np, pandas as pd, pickle
from common import D, dm_test, H
CV_IT=1.358; CV_K2=1.4058; MINSEG=63

def stat_it(e):
    T=len(e); c=np.cumsum(e**2); k=np.arange(1,T+1); d=c/c[-1]-k/T
    j=int(np.argmax(np.abs(d[:-1]))); return np.sqrt(T/2)*abs(d[j]), j
def stat_k2(e):
    T=len(e); s2=(e**2).mean(); x=e**2-s2; c=np.cumsum(e**2); k=np.arange(1,T+1)
    m=int(np.floor(4*(T/100)**(2/9))); w=(x@x)/T
    for l in range(1,m+1): w+=2*(1-l/(m+1))*(x[l:]@x[:-l])/T
    g=(c-k/T*c[-1])/np.sqrt(T*w); j=int(np.argmax(np.abs(g[:-1]))); return abs(g[j]), j
def icss(e,stat,cv,minseg=MINSEG):
    """Iterated cumulative sums of squares with binary segmentation and a final refinement pass."""
    def one(lo,hi):
        if hi-lo<2*minseg: return None
        s,j=stat(e[lo:hi]); j+=lo+1
        return j if (s>cv and j-lo>=minseg and hi-j>=minseg) else None
    def rec(lo,hi):
        j=one(lo,hi)
        return [] if j is None else rec(lo,j)+[j]+rec(j,hi)
    b=rec(0,len(e))
    for _ in range(20):                       # refinement: re-test each break between its neighbours
        pts=[0]+b+[len(e)]; nb=[]
        for i in range(1,len(pts)-1):
            j=one(pts[i-1],pts[i+1])
            if j is not None: nb.append(j)
        nb=sorted(set(nb)); nb=[x for i,x in enumerate(nb) if i==0 or x-nb[i-1]>=minseg]
        if nb==b: break
        b=nb
    return b
def mean_breaks(x,maxb=5,trim=0.10):
    T=len(x); h=int(trim*T); c1=np.concatenate([[0],np.cumsum(x)]); c2=np.concatenate([[0],np.cumsum(x**2)])
    def ssr(i,j): n=j-i; return c2[j]-c2[i]-(c1[j]-c1[i])**2/n
    best={0:(ssr(0,T),[])}; cost=np.full((maxb+1,T+1),np.inf); arg=np.zeros((maxb+1,T+1),int)
    for j in range(h,T+1): cost[0,j]=ssr(0,j)
    for m in range(1,maxb+1):
        for j in range((m+1)*h,T+1):
            cand=[(cost[m-1,i]+ssr(i,j),i) for i in range(m*h,j-h+1)]
            cost[m,j],arg[m,j]=min(cand)
        b=[]; j=T
        for mm in range(m,0,-1): j=arg[mm,j]; b.append(j)
        best[m]=(cost[m,T],sorted(b))
    out={}
    for m,(s,b) in best.items():
        out[m]=dict(ssr=s,breaks=b,bic=np.log(s/T)+2*m*np.log(T)/T,lwz=np.log(s/(T-2*m-1))+2*m*0.299*np.log(T)**2.1/T)
    return out

res={}
for metal,col in [('G','Gold'),('S','Silver')]:
    r=np.log(D[col]).diff().dropna(); e=(r-r.mean()).values; idx=r.index
    bk=icss(e,stat_k2,CV_K2); bi=icss(e,stat_it,CV_IT)
    mb=mean_breaks(r.values); nb_bic=min(mb,key=lambda m:mb[m]['bic']); nb_lwz=min(mb,key=lambda m:mb[m]['lwz'])
    pts=[0]+bk+[len(e)]
    reg=[dict(start=idx[pts[i]],end=idx[pts[i+1]-1],n=pts[i+1]-pts[i],vol=r.values[pts[i]:pts[i+1]].std()*np.sqrt(252),mean=r.values[pts[i]:pts[i+1]].mean()*252) for i in range(len(pts)-1)]
    res[metal]=dict(k2_full=stat_k2(e)[0],it_full=stat_it(e)[0],k2_dates=[idx[b] for b in bk],it_dates=[idx[b] for b in bi],regimes=reg,
                    mean_nb_bic=nb_bic,mean_nb_lwz=nb_lwz,mean_bic={m:mb[m]['bic'] for m in mb},mean_dates1=[idx[b] for b in mb[1]['breaks']],ret=r)
    print(metal,'k2 full %.2f IT full %.2f'%(res[metal]['k2_full'],res[metal]['it_full']))
    print(' k2 breaks',[str(d.date()) for d in res[metal]['k2_dates']]); print(' IT breaks',len(bi),[str(d.date()) for d in res[metal]['it_dates']])
    print(' mean breaks: BIC',nb_bic,'LWZ',nb_lwz,{m:round(v,5) for m,v in res[metal]['mean_bic'].items()})
    for g in reg: print('  %s  %s  n=%4d vol=%.1f%% mean=%.1f%%'%(g['start'].date(),g['end'].date(),g['n'],100*g['vol'],100*g['mean']))

# forecast accuracy by volatility regime inside the out-of-sample period
MODELS=['Mean','ARIMA','Ridge_own','Ridge_all','RF_own','RF_all','XGB_own','XGB_all','LSTM','GRU']
rows=[]
for metal in ['G','S']:
    cuts=[d for d in res[metal]['k2_dates'] if d>pd.Timestamp('2021-01-04')]
    for h in H:
        R=pd.read_pickle(f'wf_{metal}_{h}.pkl').join(pd.read_pickle(f'nn_{metal}_{h}.pkl')[['LSTM','GRU']])
        edges=[R.index[0]]+cuts+[R.index[-1]+pd.Timedelta(days=1)]
        for i in range(len(edges)-1):
            S=R[(R.index>=edges[i])&(R.index<edges[i+1])]
            if len(S)<MINSEG: continue
            y=S.y.values; mse0=(y**2).mean()
            for k in MODELS:
                f=S[k].values; rows.append(dict(metal=metal,h=h,regime=i+1,start=S.index[0],end=S.index[-1],n=len(S),model=k,R2=1-((y-f)**2).mean()/mse0,DM_p=dm_test(y-f,y,h)[1]))
ACC=pd.DataFrame(rows)
def holm(p):
    p=np.asarray(p); o=np.argsort(p); n=len(p); adj=np.empty(n); run=0
    for r_,i in enumerate(o): run=max(run,min(1,(n-r_)*p[i])); adj[i]=run
    return adj
ACC['DM_p_holm']=holm(ACC.DM_p.fillna(1).values)
S_=ACC.groupby(['metal','regime','h']).agg(start=('start','first'),end=('end','first'),n=('n','first'),best_R2=('R2','max'),worst_R2=('R2','min'),min_p=('DM_p','min'),n_sig=('DM_p',lambda x:(x<0.05).sum())).reset_index()
print(S_.to_string()); print('tests',len(ACC),'raw p<0.05:',(ACC.DM_p<0.05).sum(),'min p',ACC.DM_p.min(),'holm<0.05:',(ACC.DM_p_holm<0.05).sum(),'min holm',ACC.DM_p_holm.min())
print(ACC[ACC.DM_p<0.05].to_string())
pickle.dump(dict(res=res,acc=ACC,summ=S_),open('breaks.pkl','wb'))
