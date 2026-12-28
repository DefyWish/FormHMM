"""Three ordered states. Enumerate every legal pair of boundaries exactly."""
from pathlib import Path
import csv
import numpy as np
from numba import njit
from baseline import MOVEMENTS
ROOT=Path(__file__).resolve().parent
W=10.0
GAP=.5
REPS=99

@njit
def alignment(s,priority,real):
    # d = length of E; r = zero-based start of R. Only compare E with R.
    n=len(s)
    out=np.zeros((n,n))
    free=np.zeros((n,n))
    order=np.empty(n,np.int64)
    for d in range(1,n-1):
        size=0
        for block in priority:
            for i in range(4*block,min(4*block+4,d)):
                order[size]=i
                size+=1
        prev=np.zeros(n+1)
        cur=np.zeros(n+1)
        for i in range(d-1,-1,-1):
            idx=order[i]
            for j in range(n-1,d,-1):
                diag=s[idx,j]+prev[j+1]
                cur[j]=max(0.,diag,cur[j+1]-GAP,prev[j]-GAP)
                if i==0:
                    # Require the first pair to align, allow a free stopping point.
                    out[d,j]=max(0.,diag)*2/(d+n-j)
                if real:
                    free[d,j]=max(free[d,j],cur[j])
            prev,cur=cur,prev
        if real:
            for j in range(n-2,d,-1):
                free[d,j]=max(free[d,j],free[d,j+1])
            for j in range(n-1,d,-1):
                free[d,j]*=2/(d+n-j)
    return out,free

def fit_local(train,x):
    # Shared covariance Gaussian emissions. A quarter weight compensates
    # approximately for the overlapping four-bar windows.
    obs=np.vstack([x[a] for a,*_ in train])
    labels=np.concatenate([np.repeat([0,1,2],[d-1,r-d,n-r+1]) for a,n,d,r in train])
    mu=np.array([obs[labels==j].mean(0) for j in range(3)])
    cov=np.cov((obs-mu[labels]).T)
    cov=.8*cov+.2*np.diag(np.diag(cov))
    return mu,np.linalg.inv(cov)

def local_scores(observations,mu,precision):
    diff=observations[:,None,:]-mu
    ll=-.5*np.einsum('tij,jk,tik->ti',diff,precision,diff)/4
    return np.vstack([np.zeros(3),np.cumsum(ll,axis=0)])

def decode(train,k,x,s,reps,inner=False,weights=None):
    n=len(x[k])
    d,r=np.triu_indices(n,1)
    d,r=d[d>0],r[d>0]
    lens=np.column_stack([d,r-d,n-r])
    l=np.array([[a-1,b-a,t-b+1] for _,t,a,b in train])
    rel=l/l.sum(1,keepdims=True)
    def prior(z,L):
        return -.5*np.sum(((z-L.mean(0))/L.std(0))**2,axis=1)
    def best(score):
        i=score.argmax()
        return (int(d[i]+1),int(r[i]+1))
    base=prior(lens/n,rel)
    g=local_scores(x[k],*fit_local(train,x))
    music=g[d,0]+g[r,1]-g[d,1]+g[-1,2]-g[r,2]
    p=1/l.mean(0)
    hmm=((lens-1)*np.log1p(-p)+np.log(p)).sum(1)
    m3=base+music
    seq=np.arange((n+3)//4)
    anchored,free=alignment(s,seq,True)
    a=anchored[d,r]
    head=np.zeros(len(d))
    for j in range(4):
        ok=(d>j)&(r+j<n)
        head[ok]+=s[j,r[ok]+j]/4
    head[(d<4)|(n-r<4)]=0
    ref=np.array([(a/t,b/t) for _,t,a,b in train])
    if inner=="audit":return (base,music+hmm,m3),d,r,head,a
    if inner=="parts":return m3,d,r,head,a
    if inner:
        return np.array([best(m3+h*head+v*a) for h,v in GRID])
    predictions={'M0':tuple(np.rint(n*np.median(ref,axis=0)).astype(int)),
                 'M0rel':best(base),'M1':best(hmm+music),'M2':best(prior(lens,l)+music),
                 'M3':best(m3),'M4':best(m3+W*a),'free':best(m3+W*free[d,r]),
                 'head4':best(m3+W*head),'dur_align':best(base+W*a),'dur_head4':best(base+W*head)}
    for w in [2.5,5,20,40]:
        predictions[f'w{w}']=best(m3+w*a)
    # For each replicate draw one random block order, restrict to each
    # proposed E. Never take a true test boundary to construct the shuffle.
    rng=np.random.default_rng(20261229+k)
    controls=[]
    for b in range(reps):
        for keep in [0,1]:
            perm=np.r_[seq[:keep],rng.permutation(seq[keep:])]
            shuffled,_=alignment(s,perm,False)
            label='keep4' if keep else 'shuffle'
            for prefix,w in [('',W),('cv_',weights['cv_long'])]:
                controls.append((b,prefix+label,*best(m3+w*shuffled[d,r])))
            if not keep:
                # First block in each *candidate* E, including partial final blocks.
                order=np.concatenate([np.arange(4*i,min(n,4*i+4)) for i in perm])
                first=np.zeros((n,4),dtype=int)
                for u in range(4,n):
                    first[u]=order[order<u][:4]
                h=np.zeros(len(d))
                for j in range(4):
                    ok=(d>=4)&(r+4<=n)
                    h[ok]+=s[first[d[ok],j],r[ok]+j]/4
                controls.append((b,'cv_head_shuffle',*best(m3+weights['cv_head4']*h)))
    return predictions,controls

def evaluate(row,model,pair):
    k,n,d,r=row
    u,v=pair
    t=np.arange(1,n+1)
    truth=np.where(t<d,0,np.where(t<r,1,2))
    pred=np.where(t<u,0,np.where(t<v,1,2))
    return dict(K=k,T=n,model=model,D=d,R=r,D_hat=u,R_hat=v,D_err=abs(u-d),R_err=abs(v-r),
                accuracy=np.mean(pred==truth),
                macro_F1=np.mean([2*np.sum((truth==j)&(pred==j))/(np.sum(truth==j)+np.sum(pred==j)) for j in range(3)]))

def summarize(rows,name):
    e=np.array([[v['D_err'],v['R_err']] for v in rows])
    return dict(model=name,N=len(rows),D_MAE=e[:,0].mean(),R_MAE=e[:,1].mean(),both_MAE=e.mean(),
                D_median=np.median(e[:,0]),R_median=np.median(e[:,1]),
                D_hit1=sum(e[:,0]<=1),R_hit1=sum(e[:,1]<=1),D_hit3=sum(e[:,0]<=3),R_hit3=sum(e[:,1]<=3),
                accuracy=np.mean([v['accuracy'] for v in rows]),macro_F1=np.mean([v['macro_F1'] for v in rows]))

def save(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

WEIGHTS=[0,2.5,5,10,20,40]
GRID=[(h,v) for h in WEIGHTS for v in WEIGHTS]

def compare(train,k,x,sim):
    # Inner leave-one-movement-out. Ties favor less total weight.
    loss=np.zeros(len(GRID))
    for a,_,d,r in train:
        p=decode([z for z in train if z[0]!=a],a,x,sim[a],0,True)
        loss+=abs(p-[d,r]).sum(axis=1)
    test=decode(train,k,x,sim[k],0,True)
    for name in ['cv_long','cv_head4','cv_both']:
        ids=[j for j,(h,v) in enumerate(GRID) if name=='cv_both' or
             (name=='cv_long' and h==0) or (name=='cv_head4' and v==0)]
        i=min(ids,key=lambda j:(loss[j],sum(GRID[j]),GRID[j][1]))
        yield name,test[i],dict(K=k,model=name,head=GRID[i][0],long=GRID[i][1],inner_MAE=loss[i]/(2*len(train)))

def run(rows,dest,reps):
    dest.mkdir(exist_ok=True,parents=True)
    data=np.load(ROOT/'features.npz')
    x={k:data[f'x{k}'] for k,*_ in rows}
    sim={k:data[f's{k}'] for k,*_ in rows}
    results,ctrl,weights=[],[],[]
    for row in rows:
        k=row[0]
        train=[z for z in rows if z[0]!=k]
        tuned=list(compare(train,k,x,sim))
        coeff={m:w['head']+w['long'] for m,_,w in tuned}
        pred,controls=decode(train,k,x,sim[k],reps,weights=coeff)
        for model,pair,params in tuned:
            pred[model]=pair
            weights.append(params)
        results.extend(evaluate(row,name,pair) for name,pair in pred.items())
        ctrl.extend(dict(rep=b,**evaluate(row,name,(u,v))) for b,name,u,v in controls)
    stats=[summarize([v for v in results if v['model']==m],m) for m in pred]
    save(dest/'weights.csv',weights)
    save(dest/'summary.csv',stats)
    save(dest/'predictions.csv',results)
    if reps:
        save(dest/'controls.csv',ctrl)
        save(dest/'control_summary.csv',[dict(rep=b,**summarize([v for v in ctrl if v['rep']==b and v['model']==m],m)) for m in ['shuffle','keep4','cv_shuffle','cv_keep4','cv_head_shuffle'] for b in range(reps)])
    return stats

if __name__=='__main__':
    root=ROOT/'recomputed'/'mozart'
    for line in run(MOVEMENTS,root,REPS):
        print(line['model'],line['D_MAE'],line['R_MAE'],line['R_hit1'])
    run([v for v in MOVEMENTS if v[0]!=311],root/'omit311',0)
    run([(k,t,d,99 if k==311 else r) for k,t,d,r in MOVEMENTS],root/'alt311',0)
