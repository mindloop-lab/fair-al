"""Collapse only mathematical TV ties for pi0=3/10. Leave the historical code intact."""
import sys
from pathlib import Path
from additional import e,fb,st,orig,randomized
import pandas as pd,numpy as np
from concurrent.futures import ProcessPoolExecutor
legacy=fb.two_costs
def job(item):
    c,seed=item;d=e.dataset(c['ds']);a=e.options(dict(c,scope='pool',seq=True));a.k_candidates=5000
    assert np.allclose(e.re.make_target_distribution(a,d.sensitive),[.3,.7])
    results={};audit=[];summary=[]
    for arm in ['S','W','exactW']:
        m=e.S if arm=='S' else e.W
        def costs(history,target):
            z=legacy(history,target)
            n=len(history)+1;k=int((history==0).sum())
            tie=(abs(10*(k+1)-3*n)==abs(10*k-3*n))
            if tie:
                gap=abs(z[0]-z[1])
                audit.append(dict(setting=c['ds']+'/'+c['clf'],seed=seed,arm=arm,n=n,k0_before=k,cost_diff=z[0]-z[1],scaled_gap=gap/(gap+st.EPS)))
                if arm=='exactW':z[:]=z.mean()
            return z
        def wrap(*args,**kw):
            s=orig(*args,**kw)
            if s.name==m:
                def select(**kwargs):return randomized(m,seed,kwargs)[0]
                s.select=select
            return s
        e.re.make_strategy=wrap;fb.two_costs=costs
        try:r,h=e.re.run_one_strategy(a,d,seed,m)
        finally:e.re.make_strategy=orig;fb.two_costs=legacy
        ids=np.array([x['selected_indices'] for x in h]);assert ids.shape==(12,10) and len(set(ids.ravel()))==120
        results[arm]=(ids,pd.DataFrame(r))
    x,u=results['S']
    for arm in ['W','exactW']:
        y,v=results[arm]
        rec=dict(setting=c['ds']+'/'+c['clf'],seed=seed,arm=arm,same_order=int((x==y).all(axis=1).sum()),
                 same_sets=int((np.sort(x)==np.sort(y)).all(axis=1).sum()),first_difference=int(np.flatnonzero((x!=y).ravel())[0])+1 if (x!=y).any() else 0)
        for col in ['balanced_accuracy','auc','q_bias','eod_abs']:
            rec['max_abs_'+col]=abs(u[col]-v[col]).max()
            rec['final_delta_'+col]=v[col].iloc[-1]-u[col].iloc[-1]
        summary.append(rec)
    return summary,audit
if __name__=='__main__':
    e.check_inputs();out=Path(sys.argv[1])
    with ProcessPoolExecutor(max_workers=int(sys.argv[2])) as pool:
        jobs=[(c,s) for s in range(10) for c in e.design() if c['target']=='explicit']
        rows=list(pool.map(job,jobs))
    for nm,i in [('precision_pairs',0),('precision_events',1)]:
        t=pd.DataFrame([d for r in rows for d in r[i]])
        t.to_csv(out/(nm+'.csv'),index=False)
        print(t.groupby('arm').size())
        if not i: print(t.groupby('arm')[['same_order','same_sets']].sum(),t.groupby('arm').first_difference.value_counts())
        else: print(t.scaled_gap.describe())
