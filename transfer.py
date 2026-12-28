"""Frozen transfer. Choose weights on Mozart alone. No Beethoven labels in scoring."""
from run import *
from run import decode

def reversed_return(s,d,r,base,head,weight):
    # Hypothesis: a later exposition theme returns first, followed by the opening.
    # Search two separated 4-bar matches. No annotated secondary theme is given.
    n=len(s)
    f=sum(s[i:n-3+i,i:n-3+i] for i in range(4))/4
    normal=base+weight*head
    rev=np.full(len(d),-np.inf)
    paths={}
    for u in np.unique(d):
        idx=np.where((d==u)&(r<=n-8))[0]
        if not len(idx):continue
        src=np.arange(max(4,int(.30*u)),min(int(.85*u)+1,u-3))
        if not len(src):continue
        j=r[idx]
        # find the best first match in the latter part of E and the best
        # subsequent return of the opening after the candidate R start
        match=f[np.ix_(src,j)]
        a=src[match.argmax(0)]
        b=np.array([v+4+f[0,v+4:].argmax() for v in j])
        score=(f[a,j]+f[0,b])/2
        ok=(f[a,j]>.35)&(f[0,b]>.35)
        rev[idx[ok]]=base[idx[ok]]+weight*(score[ok]-.10)
        for ix,x,y in zip(idx[ok],a[ok],b[ok]):paths[ix]=(int(x+1),int(y+1))
    use=rev.max()>normal.max()
    q=np.argmax(rev if use else normal)
    return (int(d[q]+1),int(r[q]+1)),('reverse' if use else 'normal'),paths.get(q,('','')) if use else ('','')

def late_return(s,short):
    # Post hoc check suggested by K.311. If the predicted start already
    # matches the opening, do not displace it. Otherwise look for two
    # strong matches, in reverse order, with the opening in the last quarter.
    d,r=(p-1 for p in short)
    n=len(s)
    f=sum(s[i:n-3+i,i:n-3+i] for i in range(4))/4
    b=d+f[0,d:].argmax()
    lo=max(d+1,int(.40*n)); start=max(4,int(.30*d))
    block=f[start:min(int(.85*d)+1,d-3),lo:b-7]
    if (r<len(f) and f[0,r]>=.35) or b<.75*n or f[0,b]<.9 or not block.size or block.max()<.9:
        return short,('','')
    a,j=np.unravel_index(block.argmax(),block.shape)
    return (d+1,int(lo+j+1)),(int(start+a+1),int(b+1))

def run_transfer():
    z=np.load(ROOT/'features.npz')
    b=np.load(ROOT/'beethoven.npz')
    with open(ROOT/'beethoven.csv') as fp:
        other=[(int(v['no']),int(v['score_T']),int(v['D']),int(v['R'])) for v in csv.DictReader(fp) if v['status']=='included']
    x={k:z[f'x{k}'] for k,*_ in MOVEMENTS}
    s={k:z[f's{k}'] for k,*_ in MOVEMENTS}
    x.update({k:b[f'x{k}'] for k,*_ in other})
    s.update({k:b[f's{k}'] for k,*_ in other})
    scores=0
    for k,t,d,r in MOVEMENTS:
        est=decode([a for a in MOVEMENTS if a[0]!=k],k,x,s[k],0,True)
        scores=scores+abs(est-[d,r]).sum(1)
    def pick(axis):
        return min([j for j,p in enumerate(GRID) if p[1-axis]==0],key=lambda j:(scores[j],sum(GRID[j])))
    ih,il=pick(0),pick(1)
    print('trained on Mozart',GRID[ih],GRID[il])
    dest=ROOT/'recomputed'/'transfer'
    dest.mkdir(exist_ok=True,parents=True)
    save(dest/'grid.csv',[dict(head=h,long=l,MAE=v/32) for (h,l),v in zip(GRID,scores)])
    for corpus,rows in [('Mozart',MOVEMENTS),('Beethoven',other)]:
        records=[]; paths=[]
        for row in rows:
            k,n,D,R=row
            train=[v for v in MOVEMENTS if v[0]!=k]
            if corpus=='Mozart':
                chosen={name:par for name,_,par in compare(train,k,x,s)}
                hw,lw=chosen['cv_head4']['head'],chosen['cv_long']['long']
            else:hw,lw=GRID[ih][0],GRID[il][1]
            fixed,_=decode(train,k,x,s[k],0)
            m3,d,r,head,al=decode(train,k,x,s[k],0,'parts')
            def best(a):
                i=np.argmax(a)
                return int(d[i]+1),int(r[i]+1)
            pair,topo,extra=reversed_return(s[k],d,r,m3,head,hw)
            paths.append(dict(id=k,head_weight=hw,long_weight=lw,topology=topo,second_candidate=extra[0],later_opening=extra[1],R_pred=pair[1],R_true=R))
            result={m:fixed[m] for m in ('M0','M0rel','M1','M2','M3')}
            result.update(short=best(m3+hw*head),long=best(m3+lw*al),two_paths=pair)
            result['late_check'],extra=late_return(s[k],result['short'])
            paths[-1].update(late_anchor=extra[0],late_opening=extra[1],late_R=result['late_check'][1])
            records.extend(evaluate(row,m,pr) for m,pr in result.items())
        save(dest/f'{corpus}_predictions.csv',records)
        save(dest/f'{corpus}_paths.csv',paths)
        save(dest/f'{corpus}_summary.csv',[summarize([a for a in records if a['model']==m],m) for m in result])
if __name__=='__main__':run_transfer()
