"""Extract descriptors from the 1878 Alte Mozart-Ausgabe, encoded by Craig Sapp.
Run only to rebuild features.npz. No form/repeat markers used as predictors."""
from pathlib import Path
import re, sys
import numpy as np
from baseline import MOVEMENTS

ROOT=Path(__file__).resolve().parent
PITCH=dict(zip('cdefgab',[0,2,4,5,7,9,11]))
def pitch(token):
    s=re.search('[A-Ga-g]+',token)[0]
    octave=3+len(s) if s.islower() else 4-len(s)
    return PITCH[s[0].lower()]+12*octave+token.count('#')-token.count('-')

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)

def extract(path):
    raw=path.read_text()
    header=next((l for l in raw.splitlines() if l.startswith('**')), '')
    if not header.endswith('**dynam') or any(t!='**kern' for t in header.split('\t')[:-1]):
        raise ValueError('Expected **kern piano spines followed by **dynam.')

    key=re.search(r'^\*([a-gA-G][-#]?):',raw,re.M)[1]
    minor=key[0].islower()
    bars=[]
    for line in raw.splitlines():
        if not line or line[0] in '!*':continue
        if line[0]=='=':
            m=re.match(r'=(\d+)',line)
            if m:
                assert int(m[1])==len(bars)+1
                bars.append([])
            continue
        if not bars:continue  # unnumbered pickup
        row=[]
        for tok in line.split('\t')[:-1]:  # last spine is **dynam
            if tok=='.' or 'r' in tok or 'q' in tok: continue
            for chord in tok.split():
                if '_' in chord or ']' in chord:continue
                row.append(pitch(chord))
        if row:bars[-1].append(row)
    n=len(bars)
    notes=[[v for row in b for v in row] for b in bars]
    # Rest-only bars have no attacks. Use an empty pitch histogram.
    pc=np.array([np.bincount(np.array(row,dtype=int)%12,minlength=12) for row in notes],float)
    counts=pc.sum(1)
    rate=np.array([len(b) for b in bars])
    spans=np.array([max(b)-min(b) if b else 0 for b in notes])
    # Four-bar pitch-class windows, clipped at the ends.
    w=np.array([pc[max(0,i-1):i+3].sum(0) for i in range(n)])
    p=w/w.sum(1,keepdims=True).clip(1)
    rel=np.roll(p,-pitch(key)%12,axis=1)
    diat=[0,2,3,5,7,8,10] if minor else [0,2,4,5,7,9,11]
    tonic=[0,3 if minor else 4,7]
    alt=[3,7,10] if minor else [7,11,2]
    entropy=-(p*np.log(p+1e-12)).sum(1)
    drift=1-(unit(w)*unit(np.vstack([w[0],w[:-1]]))).sum(1)
    X=np.column_stack([rel[:,tonic].sum(1),rel[:,alt].sum(1),rel[:,diat].sum(1),
                       entropy,drift,np.log(counts.clip(1)),np.log(rate.clip(1)),spans])
    # Bar similarity. Compare highest attacks at 12 event quantiles, allowing
    # one constant pitch offset per bar. Chroma and density include both hands.
    seq=np.array([[max(b[int(j*len(b)/12)]) for j in range(12)] if b else [0]*12 for b in bars])
    diff=seq[:,None,:]-seq[None,:,:]
    contour=np.exp(-np.abs(diff-np.median(diff,axis=2,keepdims=True))/1.5).mean(2)
    u=unit(pc)
    chroma=np.maximum.reduce([u@np.roll(u,k,axis=1).T for k in range(12)])
    empty=rate==0
    counts=counts.clip(1); rate=rate.clip(1)
    dens=np.exp(-abs(np.log(counts[:,None]/counts))-abs(np.log(rate[:,None]/rate)))
    sim=.5*contour+.3*chroma+.2*dens
    # Center against within-piece background, using no supervised boundaries.
    cutoff=np.quantile(sim[np.triu_indices(n,1)],.90)
    if cutoff>=1: raise ValueError("Not enough contrast among bars")
    reward=np.clip((sim-cutoff)/(1-cutoff),-1,1)
    reward[empty,:]=reward[:,empty]=-1
    return X,reward,counts.sum()

if __name__=='__main__':
    data={}
    for (k,n,_,_),i in zip(MOVEMENTS,[*range(1,11),*range(12,18)]):
        x,s,total=extract(Path(sys.argv[1])/f'sonata{i:02}-1.krn')
        assert len(x)==n
        print(k,n,int(total))
        data[f'x{k}']=x
        data[f's{k}']=s
    np.savez_compressed(ROOT/'features.npz',**data)
