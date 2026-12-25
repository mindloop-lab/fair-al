"""Post-hoc within-state ablation at R2 default Pareto decisions.
Order the nondominated candidates by entropy, TV and ID without ideal-point distance.
Replay R2 only. Counterfactual selections do not feed back into training."""
import experiment as e
from pathlib import Path
import pandas as pd, numpy as np, sys
R=Path(sys.argv[1]) if len(sys.argv)>1 else e.ROOT/'results'
e.check_inputs()
st=e.st
old_factory=e.re.make_strategy
records=[]
def factory(*args,**kw):
    s=old_factory(*args,**kw)
    if s.name!=e.P:return s
    original=s.select
    def check(**k):
        ids=original(**k)
        u=k['unlabeled_idx'];b=k['batch_size'];q=k['queried_idx'];n=len(q)+b
        assert e.digest(ids)==audit.at[n,'batch_order']
        ent=st.entropy_from_proba(k['backend'].predict_proba(k['X'][u]))
        rank=np.argsort(-ent);short=rank[:s.k_candidates];cand=u[short]
        f=-ent[short];v=st.candidate_qbias_values(k['sensitive'],q,cand,k['target_distribution'])
        nd=st.non_dominated_mask(f,v)
        ii=cand[nd];x=f[nd];y=v[nd];obj=len(set(zip(x,y)))
        assert obj<=2
        idx=np.lexsort((ii,y,x))
        other=st._fill_to_batch(ii[idx[:b]],u[rank],b)
        chosen=np.isin(u,ids)
        row=dict(file=c['name'],seed=seed,n=n,front=len(ii),objective_pairs=obj,shortfall=max(0,b-len(ii)),
                 any_entropy_tie=int(len(np.unique(f))<len(f)),vs_entropy_replaced=b-len(set(ids)&set(u[rank[:b]])),
                 strictly_below_cutoff=int((ent[chosen]<ent[rank[b-1]]).sum()),
                 vs_no_knee_replaced=b-len(set(ids)&set(other)),vs_no_knee_order_changed=int(not np.array_equal(ids,other)))
        records.append(row)
        return ids
    s.select=check
    return s
e.re.make_strategy=factory
for c in e.design():
    if not c['name'].startswith('A_'):continue
    d=e.dataset(c['ds'])
    for seed in range(10):
        audit=pd.read_csv(R/'r2'/'parts'/(c['name']+'_'+str(seed)+'.audit.csv'))
        audit=audit[audit.strategy==e.P].set_index('n')
        e.re.run_one_strategy(e.options(c),d,seed,e.P)
    print(c['name'],'finished',flush=True)
a=pd.DataFrame(records)
assert len(a)==720
a.to_csv(R/'audit/knee_control.csv',index=False)
print(a.groupby('file').sum().to_string())
