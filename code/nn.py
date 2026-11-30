from common import *
import torch, torch.nn as nn, time, sys
torch.set_num_threads(2)
F=base_features(); W=20; REFIT=63; SEEDS=[0,1,2]
class Net(nn.Module):
    def __init__(s,kind,nf,hid=32):
        super().__init__(); s.rnn=(nn.LSTM if kind=='LSTM' else nn.GRU)(nf,hid,batch_first=True); s.out=nn.Linear(hid,1)
    def forward(s,x): o,_=s.rnn(x); return s.out(o[:,-1,:]).squeeze(-1)
def seqs(Z,ends): return np.stack([Z[e-W+1:e+1] for e in ends]).astype(np.float32)
def train(kind,Xtr,ytr,seed,h=1):
    torch.manual_seed(seed); np.random.seed(seed)
    n=len(ytr); nv=max(60,int(.15*n)); na=n-nv-(h-1)     # the last h-1 fitting rows are dropped: their targets overlap the validation part
    Xa,ya,Xv,yv=Xtr[:na],ytr[:na],torch.tensor(Xtr[n-nv:]),torch.tensor(ytr[n-nv:])
    m=Net(kind,Xtr.shape[2]); opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-4); lossf=nn.MSELoss()
    best=1e9; bs=None; pat=0; Xa_t=torch.tensor(Xa); ya_t=torch.tensor(ya)
    for ep in range(30):
        m.train(); perm=torch.randperm(len(ya))
        for i in range(0,len(ya),128):
            b=perm[i:i+128]; opt.zero_grad(); l=lossf(m(Xa_t[b]),ya_t[b]); l.backward(); opt.step()
        m.eval()
        with torch.no_grad(): v=lossf(m(Xv),yv).item()
        if v<best-1e-5: best=v; bs={k:t.clone() for k,t in m.state_dict().items()}; pat=0
        else:
            pat+=1
            if pat>=5: break
    m.load_state_dict(bs); m.eval(); return m
def run(metal,h):
    y=target(metal,h); allf=OWN[metal]+CROSS[metal]+MACRO; ok=F[allf].notna().all(axis=1); idx=F.index
    first=np.where(ok)[0][0]+W-1; p0=idx.searchsorted(pd.Timestamp(OOS_START)); last=len(F)-h-1
    out={'date':[],'y':[],'LSTM':[],'GRU':[]}
    for p in range(p0,last+1,REFIT):
        blk=np.arange(p,min(p+REFIT,last+1)); tr=np.arange(first,p-h+1)
        nv=max(60,int(.15*len(tr))); e=tr[len(tr)-nv-(h-1)-1]+1          # scaling uses the fitting rows only, not the validation part
        mu=F[allf].values[first-W+1:e].mean(0); sd=F[allf].values[first-W+1:e].std(0)+1e-12
        Z=np.nan_to_num((F[allf].values-mu)/sd); ys=y.values[tr[:len(tr)-nv-(h-1)]].std()
        Xtr=seqs(Z,tr); ytr=(y.values[tr]/ys).astype(np.float32); Xb=torch.tensor(seqs(Z,blk))
        for kind in ['LSTM','GRU']:
            pr=[]
            for s in SEEDS:
                m=train(kind,Xtr,ytr,s,h)
                with torch.no_grad(): pr.append(m(Xb).numpy()*ys)
            out[kind]+=list(np.mean(pr,0))
        out['date']+=list(idx[blk]); out['y']+=list(y.values[blk])
    return pd.DataFrame(out).set_index('date')
if __name__=='__main__':
    for metal in (sys.argv[1:2] or ['G','S']):
        for h in ([int(sys.argv[2])] if len(sys.argv)>2 else H):
            t0=time.time(); R=run(metal,h); R.to_pickle(f'nn_{metal}_{h}.pkl'); print(metal,h,len(R),round(time.time()-t0),'s',flush=True)
    print('DONE',flush=True)
