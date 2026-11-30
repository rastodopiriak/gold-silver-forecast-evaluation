import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
s=pd.read_pickle('series.pkl')
START,END='2016-01-04','2026-11-11'
cal=s['gold'].loc[START:END].index
D=pd.DataFrame(index=cal); D.index.name='Date'
D['Gold']=s['gold']; D['Silver']=s['silver']; D['DXY']=s['dxy']
y=s['y10'].reindex(cal); fy=y.isna(); y=y.fillna(s['tnx'].reindex(cal)); D['US10Y']=y
v=s['vix'].reindex(cal); fv=v.isna(); v=v.fillna(s['vixy'].reindex(cal)); D['VIX']=v
D['WTI']=s['cl']
e=s['eur'].reindex(cal); fe=e.isna()
ey=s['eury'].copy(); ey.index=ey.index-pd.tseries.offsets.BDay(1)   # Yahoo stamp is one business day ahead of FRED/NY close
e=e.fillna(ey[~ey.index.duplicated()].reindex(cal)); D['EURUSD']=e
D['FedFunds_Effective']=s['dff'].reindex(cal); D['FedFunds_TargetUpper']=s['tgt'].reindex(cal)
cpi=s['cpi'].copy(); miss=cpi[cpi.isna()].index
# reference-month inflation (used only in step A of the leakage ladder, where look-ahead is deliberate): the missing index is interpolated
cpi_i=np.exp(np.log(cpi).interpolate()); ref=(cpi_i/cpi_i.shift(12)-1)*100; ref.index=ref.index.to_period('M')
D['CPI_YoY_RefMonth']=ref.reindex(cal.to_period('M')).values
# real-time inflation: only published index values are used (no interpolation), and the value for month m is treated as known
# from the first day of month m+2. Every CPI release in the sample appeared within the month after its reference month,
# including the delayed releases of 24 October and 18 December 2025.
yoy=((cpi/cpi.shift(12)-1)*100).dropna(); av=yoy.copy(); av.index=av.index+pd.DateOffset(months=2)
D['CPI_YoY_Available']=av.reindex(av.index.union(cal)).ffill().reindex(cal).values
filled={'US10Y':int((fy&s['tnx'].reindex(cal).notna()).sum()),'VIX':int((fv&s['vixy'].reindex(cal).notna()).sum()),'EURUSD':int((fe&ey[~ey.index.duplicated()].reindex(cal).notna()).sum())}
before=D.isna().sum()
cols=['Silver','DXY','US10Y','VIX','WTI','EURUSD','FedFunds_Effective','FedFunds_TargetUpper','CPI_YoY_RefMonth']
D[cols]=D[cols].ffill(limit=3)
print('rows',len(D),D.index.min().date(),D.index.max().date()); print('filled from Yahoo',filled); print('NaN before ffill',before[before>0].to_dict()); print('NaN after',D.isna().sum()[lambda x:x>0].to_dict()); print('CPI interpolated months',list(miss.strftime('%Y-%m')))
print(D.describe().T[['min','max','mean']].round(3)); print(D.tail(3).T)
print('WTI<=0',D[D.WTI<=0].WTI.to_dict())
r=pd.DataFrame({'Gold':np.log(D.Gold).diff(),'Silver':np.log(D.Silver).diff(),'DXY':np.log(D.DXY).diff(),'EURUSD':np.log(D.EURUSD).diff(),'dUS10Y':D.US10Y.diff(),'VIX':np.log(D.VIX).diff(),'WTI':D.WTI.pct_change().clip(-.5,.5)})
C=r.corr().round(3); print(C)
D.to_pickle('D.pkl'); D.to_csv('dataset.csv',float_format='%.6g')
