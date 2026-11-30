import pandas as pd, numpy as np, json, glob
R='raw/'
def fred(s):
    x=pd.read_csv(R+s+'.csv',na_values='.'); x.columns=['Date',s]; x['Date']=pd.to_datetime(x['Date']); return x.set_index('Date')[s].astype(float)
def yahoo(s):
    j=json.load(open(R+'y_'+s+'.json'))['chart']['result'][0]
    idx=pd.to_datetime(j['timestamp'],unit='s',utc=True).tz_convert(j['meta']['exchangeTimezoneName']).tz_localize(None).normalize()
    c=pd.Series(j['indicators']['quote'][0]['close'],index=idx,dtype=float).dropna()
    return c[~c.index.duplicated(keep='last')]
gold=yahoo('GC=F'); silver=yahoo('SI=F'); dxy=yahoo('DX-Y.NYB'); eury=yahoo('EURUSD=X'); cl=yahoo('CL=F'); vixy=yahoo('^VIX'); tnx=yahoo('^TNX')
y10=fred('DGS10'); dff=fred('DFF'); tgt=fred('DFEDTARU'); vix=fred('VIXCLS'); wti=fred('DCOILWTICO'); eur=fred('DEXUSEU'); cpi=fred('CPIAUCSL')
for n,s in [('gold',gold),('silver',silver),('dxy',dxy),('eurY',eury),('clF',cl),('vixY',vixy),('tnx',tnx),('y10',y10),('dff',dff),('tgt',tgt),('vix',vix),('wti',wti),('eur',eur),('cpi',cpi)]:
    print(n,len(s.dropna()),s.dropna().index.min().date(),s.dropna().index.max().date(),round(s.dropna().iloc[-1],4), 'nan',int(s.isna().sum()))
print(cpi.tail(16))
# cross-source checks
def rc(a,b,log=True):
    d=pd.concat([a,b],axis=1).dropna(); r=(np.log(d) if log else d).diff().dropna(); return round(r.corr().iloc[0,1],3),len(r)
print('VIX fred~yahoo',rc(vix,vixy),'Y10 fred~tnx',rc(y10,tnx,False),'WTI spot~fut',rc(wti[wti>0],cl[cl>0]),'EUR fred~yahoo',rc(eur,eury))
pd.to_pickle(dict(gold=gold,silver=silver,dxy=dxy,eury=eury,cl=cl,vixy=vixy,tnx=tnx,y10=y10,dff=dff,tgt=tgt,vix=vix,wti=wti,eur=eur,cpi=cpi),'series.pkl')
