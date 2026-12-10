"""Tape-level bootstrap 95% CIs for accuracy differences on the shared tape-grouped folds.

Resamples whole tapes (146) with replacement, 2,000 times, from the out-of-fold predictions
(results/oof_frozen.csv and results/nn/*_pred.csv). Also gives two-sided sign-test p-values for
"better in k of n folds". Writes results/bootstrap_ci.json.

Usage: python src/bootstrap_ci.py
"""
import json
from pathlib import Path
import pandas as pd, numpy as np
from math import comb
R=str(Path(__file__).resolve().parents[1] / 'results') + '/'
P=pd.read_csv(R+'oof_frozen.csv')
for m in ['cnn','ast','ast_top']:
    q=pd.concat([pd.read_csv(f'{R}nn/{m}_fold{k}_pred.csv') for k in range(5)])
    P=P.merge(q[['file','pred']].rename(columns={'pred':m}),on='file')
P['tape']=P.file.str[:5]
cols=['mfcc44_svm','ast_frozen_svm','clap_frozen_svm','cnn','ast','ast_top']
C={c:(P[c]==P.label).astype(float) for c in cols}
tapes=P.tape.unique(); idx={t:np.where(P.tape.values==t)[0] for t in tapes}
rng=np.random.default_rng(0)
pairs=[('ast_frozen_svm','mfcc44_svm'),('clap_frozen_svm','mfcc44_svm'),('cnn','mfcc44_svm'),('ast','ast_frozen_svm'),('ast_top','ast_frozen_svm'),('ast','mfcc44_svm')]
B=[]
for _ in range(2000):
    s=np.concatenate([idx[t] for t in rng.choice(tapes,len(tapes))])
    B.append([C[a].values[s].mean()-C[b].values[s].mean() for a,b in pairs])
B=np.array(B)
out={}
for (a,b),col in zip(pairs,B.T):
    d=C[a].mean()-C[b].mean()
    out[f'{a} - {b}']={'diff':d,'ci_low':float(np.percentile(col,2.5)),'ci_high':float(np.percentile(col,97.5))}
    print(f'{a:16s}-{b:16s} {d:+.3f}  95% CI [{np.percentile(col,2.5):+.3f}, {np.percentile(col,97.5):+.3f}]')
# sign test 4/5 and 0/5
p=lambda k,n:min(1,2*sum(comb(n,i) for i in range(0,min(k,n-k)+1))/2**n)
print('sign test 4/5 p=',p(4,5),' 0/5 p=',p(0,5),' 19/25 p=',round(p(19,25),3))
print('n clips',len(P),'n tapes',len(tapes))
out['sign_test_p']={'4/5':p(4,5),'0/5':p(0,5),'19/25':p(19,25)}
out['n_boot']=2000; out['n_tapes']=int(len(tapes))
Path(R+'bootstrap_ci.json').write_text(json.dumps(out,indent=1))
