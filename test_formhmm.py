import csv
import json
import unittest
import numpy as np
from formhmm import ROOT, MOVEMENTS, fit, predict, trace, alignment

class Tests(unittest.TestCase):
    def test_anchor_gap_stop(self):
        s=np.full((9,9),-1.)
        s[0,4]=s[1,6]=s[2,7]=1
        path,v=trace(s,4,5)
        self.assertEqual([a[2] for a in path],['pair','skip_R','pair','pair'])
        self.assertAlmostEqual(v,2.5/4)
        self.assertAlmostEqual(v,alignment(s,np.arange(3),True)[0][3,4])
        s[0,4]=-1
        constrained,free=alignment(s,np.arange(3),True)
        self.assertLess(constrained[3,4],free[3,4])

    def test_mozart(self):
        with np.load(ROOT/'features.npz') as z:
            x={k:z[f'x{k}'] for k,*_ in MOVEMENTS}
            s={k:z[f's{k}'] for k,*_ in MOVEMENTS}
        with open(ROOT/'results/audit_predictions.csv') as f:
            expected={(int(r['K']),r['model']):(int(r['D_hat']),int(r['R_hat'])) for r in csv.DictReader(f)}
        for k,*_ in MOVEMENTS:
            model=fit([q for q in MOVEMENTS if q[0]!=k],x,s)
            self.assertNotIn(k,model['training_K'])
            preds=predict(x[k],s[k],model)
            for key in ['HSMM_head4','HSMM_long','duration_long']:
                self.assertEqual(preds[key],expected[k,key])
        path,score=trace(s[545],29,42)
        self.assertEqual([p[1] for p in path if p[2]=='skip_R'],[50,51,52,53])
        self.assertAlmostEqual(score,.6339081760972737)
        frozen=json.loads((ROOT/'mozart.json').read_text())
        for key,value in fit(MOVEMENTS,x,s).items():
            np.testing.assert_allclose(value,frozen[key],atol=1e-10)

    @unittest.skipUnless((ROOT/'beethoven.npz').exists(),'optional Beethoven features')
    def test_beethoven(self):
        frozen=json.loads((ROOT/'mozart.json').read_text())
        with open(ROOT/'results/audit_predictions.csv') as f:
            expected={(int(r['K']),r['model']):(int(r['D_hat']),int(r['R_hat'])) for r in csv.DictReader(f)}
        with np.load(ROOT/'beethoven.npz') as z:
            keys=[int(a[1:]) for a in z if a.startswith('x')]
            self.assertEqual(len(keys),13)
            for k in keys:
                pred=predict(z[f'x{k}'],z[f's{k}'],frozen)
                for name in ['HSMM_head4','HSMM_long','duration_long']:
                    self.assertEqual(pred[name],expected[k,name])
