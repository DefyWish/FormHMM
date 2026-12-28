"""Generate the compact scorecard and paired descriptive intervals."""
from pathlib import Path
import csv
import numpy as np
from run import save
root=Path(__file__).resolve().parent/'recomputed'/'mozart'
with open(root/'predictions.csv') as fp:
    data=list(csv.DictReader(fp))
groups={m:[r for r in data if r['model']==m] for m in ('M3','cv_head4','cv_long')}
out=[]
for i,row in enumerate(groups['M3']):
    line={'作品':'K.'+row['K'],'小节数':row['T']}
    for pos,title in [('D','展开部'),('R','再现部')]:
        line[title+'标注']=row[pos]
        for name,rows in zip(['无比对','开头4小节','长段比对'],groups.values()):
            assert rows[i]['K']==row['K']
            line[title+'_'+name]=rows[i][pos+'_hat']
    out.append(line)
save(root/'Mozart16.csv',out)
def errors(m):
    e=np.array([[int(r['D_err']),int(r['R_err'])] for r in groups[m]])
    return np.column_stack([e,e.mean(1)])
paired=[]
ids=np.random.default_rng(53).integers(0,16,(20000,16))
for model,baseline in [('cv_long','M3'),('cv_head4','M3'),('cv_long','cv_head4')]:
    diff=errors(baseline)-errors(model)
    lo,hi=np.percentile(diff[ids].mean(1),[2.5,97.5],axis=0)
    for j,label in enumerate(['D','R','both']):
        a=diff[:,j]
        paired.append(dict(model=model,baseline=baseline,target=label,MAE_reduction=a.mean(),
            p025=lo[j],p975=hi[j],better=sum(a>0),tie=sum(a==0),worse=sum(a<0)))
save(root/'paired.csv',paired)
