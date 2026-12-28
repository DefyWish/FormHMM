"""Exploratory matched-weight ablations. Run here after unpacking."""
import csv
import numpy as np
import pandas as pd
from run import decode,alignment,WEIGHTS,MOVEMENTS,ROOT
from numba import njit
with open(ROOT/'beethoven.csv') as f:
    ext=[(int(y['no']),int(y['score_T']),int(y['D']),int(y['R'])) for y in csv.DictReader(f) if y['status']=='included']
if not (ROOT/'beethoven.npz').exists(): ext=[]
x={};s={}
for file,rows in [('features',MOVEMENTS),('beethoven',ext)]:
    if not rows:continue
    with np.load(ROOT/(file+'.npz')) as z:
        for k,*_ in rows:
            x[k]=z[f'x{k}'];s[k]=z[f's{k}']
@njit
def ungapped(z):
    n=len(z)
    out=np.zeros((n,n))
    free=np.zeros((n,n))
    for d in range(1,n-1):
        prev=np.zeros(n+1)
        cur=np.zeros(n+1)
        for i in range(d-1,-1,-1):
            for j in range(n-1,d,-1):
                cur[j]=max(0.,z[i,j]+prev[j+1])
                free[d,j]=max(free[d,j],cur[j])
                if i==0:out[d,j]=cur[j]*2/(d+n-j)
            prev,cur=cur,prev
        for j in range(n-2,d,-1):
            free[d,j]=max(free[d,j],free[d,j+1])
        for j in range(d+1,n):
            free[d,j]*=2/(d+n-j)
    return out,free
def matrices(row):
    k,n,D,R=row
    train=[q for q in MOVEMENTS if q[0]!=k]
    bases,d,r,h,a=decode(train,k,x,s[k],0,'audit')
    duration,_,base=bases
    _,free=alignment(s[k],np.arange((n+3)//4),True)
    no,fn=ungapped(s[k])
    scores={'Long':a,'Free':free[d,r],'NoGap':no[d,r],'FreeNoGap':fn[d,r]}
    total=np.zeros(len(d))
    for L in range(1,13):
        ok=(d>=L)&(r+L<=n)
        total[ok]+=s[k][L-1,r[ok]+L-1]
        scores[str(L)]=np.where(ok,total/L,0)
    assert np.allclose(scores['4'],h)
    return base,d,r,scores,duration
def main():
    pool={};records=[];grids=[]; profiles=[];fixed=[];stages=[]
    out=ROOT/'recomputed'
    out.mkdir(exist_ok=True)
    for row in MOVEMENTS+ext:
        k,n,D,R=row
        base,d,r,sc,duration=matrices(row)
        for variant,g in [('duration',duration),('HSMM',base)]:
            # A two-stage comparator. Estimate the end of E without alignment,
            # then precompute one return score per r with that E length held fixed.
            # Both boundaries remain free in the final maximization.
            d0=d[g.argmax()]
            lookup=np.zeros(n)
            lookup[r[d==d0]]=sc['Long'][d==d0]
            for name,evidence in [('precomputed',lookup[r]),('joint',sc['Long'])]:
                j=(g+40*evidence).argmax()
                a,b=int(d[j]+1),int(r[j]+1)
                stages.append(['Mozart' if k>200 else 'Beethoven',k,variant,name,d0+1,D,R,a,b,abs(a-D),abs(b-R)])
            for name in ['Long','Free','NoGap','FreeNoGap']:
                j=(g+40*sc[name]).argmax()
                a,b=int(d[j]+1),int(r[j]+1)
                fixed.append(['Mozart' if k>200 else 'Beethoven',k,variant,name,D,R,a,b,abs(a-D),abs(b-R)])
        train=[q for q in MOVEMENTS if q[0]!=k]
        for dropped in [None]+([a for a,*_ in train] if k>200 else []):
            g=base
            if dropped is not None:
                g=decode([q for q in train if q[0]!=dropped],k,x,s[k],0,'parts')[0]
            ids=np.array([[(g+w*v).argmax() for w in WEIGHTS] for v in sc.values()])
            if dropped is None:pool[k]=(base,d,r,sc,ids)
            if k>200:
                loss=abs(d[ids]+1-D)+abs(r[ids]+1-R)
                grids.append((dropped,k,loss))
    for corpus,rows in [('Mozart',MOVEMENTS),('Beethoven',ext)]:
        old=pd.read_csv(ROOT/'results'/(corpus+'.csv'))
        for k,n,D,R in rows:
            base,d,r,sc,ids=pool[k]
            lost=sum(a for drop,target,a in grids if drop==(k if corpus=='Mozart' else None))
            for name,selected in zip(sc,ids):
                q=list(sc).index(name)
                w=lost[q].argmin()
                j=selected[w]
                a,b=int(d[j]+1),int(r[j]+1)
                records.append([corpus,k,name,WEIGHTS[w],D,R,a,b,abs(a-D),abs(b-R)])
                if name in ['Long','Free','NoGap','FreeNoGap']:
                    v=selected[-1]
                    u1,u2=d[v]+1,r[v]+1
                    records.append([corpus,k,name+'_40',40,D,R,u1,u2,abs(u1-D),abs(u2-R)])
                if name in ['4','Long']:
                    label={'Long':'cv_long','4':'cv_head4'} if corpus=='Mozart' else {'4':'short','Long':'long'}
                    v=old[(old.K==k)&(old.model==label[name])].iloc[0]
                    assert a==v.D_hat and b==v.R_hat
                if k in [545,311,5] and name in ['4','Long','NoGap','Free']:
                    for key,g in [(name,base+WEIGHTS[w]*sc[name])]+([('HSMM',base)] if name=='4' else []):
                        p=np.full(n,-np.inf)
                        np.maximum.at(p,r,g)
                        for i in range(2,n):profiles.append([k,key,i+1,p[i]-p.max()])
    df=pd.DataFrame(records,columns=['corpus','K','model','weight','D','R','D_hat','R_hat','D_err','R_err'])
    comparison=pd.DataFrame(stages,columns=['corpus','K','base','method','D0','D','R','D_hat','R_hat','D_err','R_err'])
    comparison.to_csv(out/'coupling.csv',index=False)
    avg=comparison.groupby(['corpus','base','method'])[['D_err','R_err']].mean()
    avg.to_csv(out/'coupling_means.csv')
    print(avg)
    ctr=pd.DataFrame(fixed,columns=['corpus','K','base','model','D','R','D_hat','R_hat','D_err','R_err'])
    ctr.to_csv(out/'fixed.csv',index=False)
    means=ctr.groupby(['corpus','base','model'])[['D_err','R_err']].mean()
    means.to_csv(out/'fixed_means.csv')
    print(means)
    df.to_csv(out/'ablation.csv',index=False)
    pd.DataFrame(profiles,columns=['K','model','R','relative_score']).to_csv(out/'profiles.csv',index=False)
    table=df.assign(exact=df.R_err==0,near=df.R_err<=1).groupby(['corpus','model'],sort=False).agg({'D_err':'mean','R_err':'mean','exact':'sum','near':'sum'})
    table.to_csv(out/'ablation_means.csv')
    print(table.round(3))
if __name__=='__main__': main()
