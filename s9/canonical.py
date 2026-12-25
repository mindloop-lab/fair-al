"""Repeat both Pareto variants after sorting each acquired batch by row index before appending."""
import experiment as e
from no_knee_rule import noknee
import pandas as pd,numpy as np,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from fast_binary import enable
R=Path(sys.argv[1]) if len(sys.argv)>1 else e.ROOT/'results'
orig=e.st._fairal_select
clean=e.re.sanitize_selection
def ordered(*args,**kwargs):
    return np.sort(clean(*args,**kwargs))
def pair(item):
    c,seed=item
    enable()
    e.re.sanitize_selection=ordered
    d=e.dataset(c['ds'])
    runs=[];batches=[]
    for rule in (orig,noknee):
        e.st._fairal_select=rule
        r,h=e.re.run_one_strategy(e.options(c),d,seed,e.P)
        runs.append(pd.DataFrame(r))
        batches.append(np.array([x['selected_indices'] for x in h]))
    x,y=runs
    a,b=batches
    assert a.shape==b.shape==(12,10)
    same=(a==b).all(axis=1)
    rec=dict(file=c['name'],seed=seed,equal_sets=same.sum(),first_different=0 if same.all() else np.argmin(same)+1,
             equal_final=int(np.array_equal(np.sort(a.ravel()),np.sort(b.ravel()))))
    for m in ('balanced_accuracy','q_bias','auc','eod_abs'):
        rec[m+'_knee']=x[m].iloc[-1];rec[m+'_no_knee']=y[m].iloc[-1]
        rec['delta_'+m]=y[m].iloc[-1]-x[m].iloc[-1]
        rec['max_abs_'+m]=(y[m]-x[m]).abs().max()
    rec['delta_pqb']=np.trapezoid(y.q_bias.values[1:]-x.q_bias.values[1:],dx=10)/110
    return rec
if __name__=='__main__':
    e.check_inputs()
    with ProcessPoolExecutor(max_workers=int(sys.argv[2]) if len(sys.argv)>2 else 5) as p:
        out=pd.DataFrame(p.map(pair,[(c,s) for c in e.design() if c['name'].startswith('A_') for s in range(10)]))
    out.to_csv(R/'audit/canonical.csv',index=False)
    print(out.groupby('file')[['equal_sets','equal_final','delta_balanced_accuracy','delta_pqb']].agg({'equal_sets':'sum','equal_final':'sum','delta_balanced_accuracy':'mean','delta_pqb':'mean'}).to_string())
