"""Post hoc, 60 complete R2 trajectories omitting only the distance priority.
All other defaults retained. No new choice of hyperparameters."""
import experiment as e
import numpy as np, pandas as pd,sys
from pathlib import Path
from scipy.stats import t
R=Path(sys.argv[1]) if len(sys.argv)>1 else e.ROOT/'results'
e.check_inputs()
st=e.st
def noknee(backend,X,sensitive,unlabeled_idx,queried_idx,batch_size,target_distribution,k_candidates,mode,seed):
    assert mode=='knee'
    ent=st.entropy_from_proba(backend.predict_proba(X[unlabeled_idx]))
    rank=np.argsort(-ent); cut=rank[:k_candidates]; cand=unlabeled_idx[cut]
    f=-ent[cut];v=st.candidate_qbias_values(sensitive,queried_idx,cand,target_distribution)
    nd=st.non_dominated_mask(f,v)
    order=np.lexsort((cand[nd],v[nd],f[nd]))
    return st._fill_to_batch(cand[nd][order[:batch_size]],unlabeled_idx[rank],batch_size)
st._fairal_select=noknee
rows=[];allrounds=[]
for c in e.design():
    if not c['name'].startswith('A_'):continue
    d=e.dataset(c['ds'])
    for seed in range(10):
        pref=R/'r2'/'parts'/(c['name']+'_'+str(seed))
        au=pd.read_csv(pref.with_suffix('.audit.csv')); au=au[au.strategy==e.P].sort_values('n')
        run=pd.read_csv(pref.with_suffix('.run.csv'));run=run[run.strategy==e.P].sort_values('round')
        r,h=e.re.run_one_strategy(e.options(c),d,seed,e.P)
        b=pd.DataFrame(r)
        assert len(h)==12 and len(b)==len(run)==13
        flat=[i for x in h for i in x['selected_indices']]
        assert len(set(flat))==len(flat)==120
        a=dict(file=c['name'],seed=seed)
        for tag,fn in [('batch_set',sorted),('batch_order',list)]:
            eq=np.array([e.digest(fn(x['selected_indices'])) for x in h])==au[tag].to_numpy()
            a['equal_'+tag]=int(eq.sum())
        a['equal_final']=int(e.digest(sorted(flat))==au.query_set.iloc[-1])
        for key in ['balanced_accuracy','auc','q_bias','eod_abs']:
            a['delta_'+key]=b[key].iloc[-1]-run[key].iloc[-1]
        a['delta_pqb']=np.trapezoid(b.q_bias.values[1:]-run.q_bias.values[1:],dx=10)/110
        rows.append(a)
        b['file']=c['name'];allrounds.append(b[['file','seed','round','balanced_accuracy','auc','q_bias','eod_abs']])
    print(c['name'],'finished',flush=True)
z=pd.DataFrame(rows);z.to_csv(R/'audit/no_knee.csv',index=False)
pd.concat(allrounds).to_csv(R/'audit/no_knee_rounds.csv',index=False)
out=[]
for f,d in z.groupby('file'):
    for col in [k for k in d if k.startswith('delta_')]:
        v=d[col];m=v.mean();width=t.ppf(.975,9)*v.std()/np.sqrt(10) if np.ptp(v.values)>1e-9 else np.nan
        out.append(dict(file=f,metric=col,mean=m,low=m-width,high=m+width))
pd.DataFrame(out).to_csv(R/'audit/no_knee_delta.csv',index=False)
print(z.groupby('file').sum().to_string())
