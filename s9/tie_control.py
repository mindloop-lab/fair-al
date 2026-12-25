import warnings
warnings.filterwarnings("ignore",message="The .*float_precision.* argument is deprecated.*")
"""Post-hoc R3 sensitivity. Stratified sampling, changing only its tie priority
to the same NumPy entropy ranking used in sequential Weighted."""
import experiment as e
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from fast_binary import two_costs
R=Path(sys.argv[1]) if len(sys.argv)>1 else e.ROOT/'results'
e.check_inputs()
def control(backend,X,y,sensitive,unlabeled_idx,queried_idx,batch_size,target_distribution):
    ent=e.st.entropy_from_proba(backend.predict_proba(X[unlabeled_idx]))
    remain=np.argsort(-ent)
    h=sensitive[queried_idx].copy()
    chosen=[];ntie=0
    for _ in range(batch_size):
        q=two_costs(h,target_distribution)[sensitive[unlabeled_idx[remain]]]
        valid=np.flatnonzero(np.isclose(q,q.min()))
        best=valid[np.argmax(ent[remain[valid]])]
        ntie+=int((ent[remain[valid]]==ent[remain[best]]).sum()>1)
        idx=unlabeled_idx[remain[best]]
        h=np.append(h,sensitive[idx]);remain=np.delete(remain,best);chosen.append(idx)
    ties.append(ntie)
    return np.array(chosen)
def factory(*args,**kw):
    s=original(*args,**kw)
    if s.name!=e.S:return s
    s.select=control
    return s
original=e.re.make_strategy
e.re.make_strategy=factory
out=[]
for c in e.design():
    if not c['name'].startswith('Z_'):continue
    d=e.dataset(c['ds'])
    for seed in range(10):
        ties=[]
        r,h=e.re.run_one_strategy(e.options(c),d,seed,e.S)
        pref=R/'ext'/'parts'/(c['name']+'_'+str(seed))
        audit=pd.read_csv(pref.with_suffix('.audit.csv'))
        run=pd.read_csv(pref.with_suffix('.run.csv'),float_precision='round_trip')
        assert len(ties)==12
        rec=dict(file=c['name'],seed=seed,n_tie_steps=sum(ties),n_tie_batches=int(np.count_nonzero(ties)))
        for lbl,m in [('S',e.S),('W',e.W)]:
            a=audit[audit.strategy==m].sort_values('n')
            b=run[run.strategy==m].sort_values('round')
            seq=[x['selected_indices'] for x in h]
            same=np.array([e.digest(ids) for ids in seq])==a.batch_order.to_numpy()
            rec['equal_order_'+lbl]=int(same.sum())
            rec['equal_sets_'+lbl]=int((np.array([e.digest(sorted(ids)) for ids in seq])==a.batch_set.to_numpy()).sum())
            rec['first_mismatch_'+lbl]=0 if same.all() else int(np.argmin(same)+1)
            rec['first_mismatch_ties_'+lbl]=0 if same.all() else ties[np.argmin(same)]
            for key in ['balanced_accuracy','auc','q_bias','eod_abs']:
                rec[key+'_delta_'+lbl]=r[-1][key]-b.iloc[-1][key]
                rec[key+'_max_'+lbl]=np.max(np.abs(pd.DataFrame(r)[key].values-b[key].values))
        out.append(rec)
    print(c['name'],'finished',flush=True)
pd.DataFrame(out).to_csv(R/'audit/tie_control.csv',index=False)
