"""Score a first movement using the frozen Mozart model or run the held-out demo."""
import argparse
import json
import numpy as np
from pathlib import Path
from features import extract
from run import ROOT, MOVEMENTS, alignment, fit_local, local_scores, WEIGHTS, decode
from traceback_path import trace

def fit(train,x,sim):
    # Select each alignment weight only inside this training corpus.
    losses=np.zeros((2,len(WEIGHTS)))
    for k,_,D,R in train:
        base,d,r,h,a=decode([q for q in train if q[0]!=k],k,x,sim[k],0,'parts')
        for j,u in enumerate([h,a]):
            ids=np.array([(base+w*u).argmax() for w in WEIGHTS])
            losses[j]+=abs(d[ids]+1-D)+abs(r[ids]+1-R)
    mu,prec=fit_local(train,x)
    ratios=np.array([[D-1,R-D,n-R+1] for k,n,D,R in train],float)
    ratios/=ratios.sum(axis=1,keepdims=True)
    return dict(training_K=[q[0] for q in train],mean=mu.tolist(),precision=prec.tolist(),
                ratios=ratios.mean(0).tolist(),sd=ratios.std(0).tolist(),
                short=WEIGHTS[losses[0].argmin()],long=WEIGHTS[losses[1].argmin()])

def predict(x,s,params):
    n=len(x)
    if n<3 or not np.isfinite(x).all() or not np.isfinite(s).all():
        raise ValueError("Expected at least three numbered bars and finite features.")
    d,r=np.triu_indices(n,1)
    d,r=d[d>0],r[d>0]
    lens=np.column_stack([d,r-d,n-r])/n
    duration=-.5*(((lens-params['ratios'])/params['sd'])**2).sum(1)
    g=local_scores(x,np.array(params['mean']),np.array(params['precision']))
    base=duration+(g[d,0]+g[r,1]-g[d,1]+g[-1,2]-g[r,2])
    head=np.zeros(len(r))
    ok=(d>=4)&(r+4<=n)
    for i in range(4):head[ok]+=s[i,r[ok]+i]/4
    long=alignment(s,np.arange((n+3)//4),False)[0][d,r]
    def pick(score):
        j=score.argmax()
        return int(d[j]+1),int(r[j]+1)
    return {'HSMM':pick(base),'HSMM_head4':pick(base+params['short']*head),
            'HSMM_long':pick(base+params['long']*long),
            'duration_long':pick(duration+params['long']*long)}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    source=ap.add_mutually_exclusive_group()
    source.add_argument('score',nargs='?',type=Path,help='Sapp-style Humdrum piano .krn file')
    source.add_argument('--demo',type=int,choices=[a[0] for a in MOVEMENTS],help='held-out Mozart K number')
    source.add_argument('--fit',type=Path,metavar='JSON',help='refit all 16 Mozart movements')
    ap.add_argument('--trace',type=Path,help='write anchored HSMM_long path as CSV')
    args=ap.parse_args()
    if args.score:
        x,s,_=extract(args.score)
        model=json.loads((ROOT/'mozart.json').read_text())
        name=args.score.name
    else:
        with np.load(ROOT/'features.npz') as z:
            xx={k:z[f'x{k}'] for k,*_ in MOVEMENTS}
            ss={k:z[f's{k}'] for k,*_ in MOVEMENTS}
        if args.fit:
            args.fit.write_text(json.dumps(fit(MOVEMENTS,xx,ss),indent=2)+'\n')
            return
        k=args.demo or 545
        model=fit([q for q in MOVEMENTS if q[0]!=k],xx,ss)
        x,s=xx[k],ss[k]
        name=f'K.{k} (held out)'
    pred=predict(x,s,model)
    print(name,len(x),'bars')
    for key,(D,R) in pred.items():print(f'{key:16s} D={D}  R={R}')
    path,value=trace(s,*pred['HSMM_long'])
    print('HSMM_long normalized alignment',round(value,6))
    if args.trace:
        import csv
        with args.trace.open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['E','R','move','score_change','remaining'])
            w.writerows(path)

if __name__=='__main__':main()
