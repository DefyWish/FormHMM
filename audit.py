"""Hold recurrence evidence constant while changing the section model."""
from run import ROOT, MOVEMENTS, WEIGHTS, decode, save, summarize, evaluate
from pathlib import Path
import numpy as np
import csv, sys

def audit(out):
    with open(ROOT/'beethoven.csv') as f:
        other=[(int(v['no']),int(v['score_T']),int(v['D']),int(v['R']))
               for v in csv.DictReader(f) if v['status']=='included']
    x,s={},{}
    for file,rows in [('features',MOVEMENTS),('beethoven',other)]:
        if not (ROOT/(file+'.npz')).exists():
            other=[]
            break
        with np.load(ROOT/(file+'.npz')) as z:
            for k,*_ in rows:
                x[k]=z[f'x{k}'];s[k]=z[f's{k}']
    names=[b+'_'+a for b in ['duration','HMM','HSMM'] for a in ['head4','long']]
    def pred(target,drop=None):
        train=[v for v in MOVEMENTS if v[0] not in (target,drop)]
        bases,d,r,h,a=decode(train,target,x,s[target],0,'audit')
        ids=np.array([[(g+w*u).argmax() for w in WEIGHTS] for g in bases for u in [h,a]])
        return np.stack([d[ids]+1,r[ids]+1],axis=-1)
    def weights(drop):
        loss=sum(abs(pred(k,drop)-[D,R]).sum(axis=2) for k,n,D,R in MOVEMENTS if k!=drop)
        return loss.argmin(axis=1)
    frozen=weights(None)
    out.mkdir(exist_ok=True,parents=True)
    results=[];stats=[]
    for label,rows in [('Mozart',MOVEMENTS),('Beethoven',other)]:
        if not rows:continue
        for row in rows:
            w=weights(row[0]) if label=='Mozart' else frozen
            estimates=pred(row[0])
            for name,idx,pairs in zip(names,w,estimates):
                results.append(dict(corpus=label,weight=WEIGHTS[idx],**evaluate(row,name,pairs[idx])))
        for name in names:
            vals=[z for z in results if z['corpus']==label and z['model']==name]
            v=summarize(vals,name)
            stats.append(dict(corpus=label,**v))
            print(label,name,round(v['D_MAE'],3),round(v['R_MAE'],3),round(v['both_MAE'],3))
    save(out/'audit_predictions.csv',results)
    save(out/'audit_summary.csv',stats)

if __name__=='__main__': audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'recomputed')
