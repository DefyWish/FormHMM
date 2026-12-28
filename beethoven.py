"""Build the external test arrays from local Humdrum files."""
from features import extract,ROOT
from pathlib import Path
import csv,sys
import numpy as np
def build(kern):
    data={}
    with open(ROOT/'beethoven.csv') as f:
        for row in csv.DictReader(f):
            if row['status']!='included':continue
            k=int(row['no'])
            x,s,_=extract(kern/f'sonata{k:02}-1.krn')
            if len(x)!=int(row['score_T']):raise ValueError(f'Wrong bar count for No. {k}')
            data[f'x{k}']=x; data[f's{k}']=s
    np.savez_compressed(ROOT/'beethoven.npz',**data)
if __name__=='__main__':build(Path(sys.argv[1]))
