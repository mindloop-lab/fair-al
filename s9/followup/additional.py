"""R3 post-hoc tie and target audit. Save only aggregates. Run with the package root on PYTHONPATH."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import experiment as e,fast_binary as fb
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import numpy as np,pandas as pd
st=e.st
orig=e.re.make_strategy
labels={e.S:'S',e.W:'W',e.P:'P',e.D:'D'}
def randomized(m,seed,k):
    u=k['unlabeled_idx'];q=k['queried_idx'];g=k['sensitive'];target=k['target_distribution'];b=k['batch_size']
    h=st.entropy_from_proba(k['backend'].predict_proba(k['X'][u]))
    # A single priority per row, keyed only by seed and round, independent of strategy and target
    priority=np.random.default_rng([20261218,seed,len(q)]).permutation(len(g))
    avail=np.arange(len(u));hist=g[q].copy();sel=[];ties=0
    for j in range(b):
        ids=u[avail];H=h[avail];groups=g[ids]
        cost=fb.two_costs(hist,target)[groups]
        if m==e.S:
            v=np.isclose(cost,cost.min())
            idx=np.flatnonzero(v & (H==H[v].max()))
        elif m==e.W:
            score=.5*st.normalize_minmax(-H)+.5*st.normalize_minmax(cost)
            idx=np.flatnonzero(score==score.min())
        elif m==e.D:
            ng=np.bincount(hist.astype(int),minlength=2)
            D=(len(hist)+1)*target[groups]-ng[groups]
            score=H*np.exp(np.log(2.)*np.clip(D,-1.,1.))
            idx=np.flatnonzero(score==score.max())
        else: raise ValueError(m)
        ties+=int(len(idx)>1)
        chosen=idx[np.argmin(priority[ids[idx]])]
        sel.append(ids[chosen]);hist=np.append(hist,groups[chosen]);avail=np.delete(avail,chosen)
    return np.array(sel),ties
def run(item):
    c,seed,policy=item;d=e.dataset(c['ds'])
    cfg=dict(c,scope='pool',seq=True)
    a=e.options(cfg);a.k_candidates=5000
    assert a.lambda_weight==.5 and a.adaptive_kappa==np.log(2) and a.intra_batch
    methods=[e.S,e.W,e.D] if policy=='common' else [e.S,e.W,e.D,e.P]
    batches={};rows=[];matches=[];key=dict(setting=c['ds']+'/'+c['clf'],target=c['target'],seed=seed,priority=policy)
    tr,va,te=e.train_val_test_split_indices(d.y,d.sensitive,seed)
    init,pool=e.initial_labeled_split(tr,d.y,d.sensitive,40,seed)
    assert len(set(te)&set(tr))==0 and len(set(pool)&set(init))==0
    for m in methods:
        nt=[]
        def wrap(*args,**kw):
            s=orig(*args,**kw)
            if s.name==m and policy=='common':
                def select(**k):
                    ids,t=randomized(m,seed,k);nt.append(t);return ids
                s.select=select
            return s
        e.re.make_strategy=wrap
        try:r,h=e.re.run_one_strategy(a,d,seed,m)
        finally:e.re.make_strategy=orig
        assert len(h)==12 and len(r)==13 and (len(nt)==12 if policy=='common' else not nt)
        ids=np.array([x['selected_indices'] for x in h]);assert ids.shape==(12,10)
        assert len(set(ids.ravel()))==120 and set(ids.ravel())<=set(pool)
        k0=np.cumsum((d.sensitive[ids]==0).sum(1));batches[m]=(ids,k0)
        for i,t in enumerate(r):
            n=10*i;k=int(k0[i-1]) if i else 0;target=t['target_p_group0']
            Q=abs(k/n-target) if n else 0;floor=abs(round(n*target)-n*target)/n if n else 0
            assert abs(t['q_bias']-Q)<1e-10 and t['queried_size']==n and t['threshold_used']==.5
            rows.append(dict(**key,method=labels[m],n=n,k0=k,pi0=target,q=Q,floor=floor,ba=t['balanced_accuracy'],auc=t['auc'],eod=t['eod_abs'],tie_steps=nt[i-1] if i and nt else -1))
    for m,l in combinations(methods,2):
        x,k=batches[m];y,h=batches[l]
        for i in range(12):
            matches.append(dict(**key,pair=labels[m]+labels[l],n=(i+1)*10,same_count=int(k[i]==h[i]),same_set=int(set(x[i])==set(y[i])),same_order=int(np.array_equal(x[i],y[i])),same_cumulative_set=int(set(x[:i+1].ravel())==set(y[:i+1].ravel()))))
    return rows,matches
if __name__=='__main__':
    e.check_inputs()
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
    tasks=[(c,s,policy) for s in range(10) for c in e.design() if c['name'][0] in 'AB' for policy in (['common'] if c['name'][0]=='A' else ['native','common'])]
    assert len(tasks)==140
    rows=[];matches=[]
    with ProcessPoolExecutor(max_workers=int(sys.argv[2])) as pool:
        for i,(r,m) in enumerate(pool.map(run,tasks),1):
            rows+=r;matches+=m
            if i%10==0: print(i,'of',len(tasks),len(rows)//13,'trajectories',flush=True)
    assert len(rows)==460*13 and len(matches)==(100*3+40*6)*12
    pd.DataFrame(rows).to_csv(out/'target_rounds.csv',index=False)
    pd.DataFrame(matches).to_csv(out/'target_agreement.csv',index=False)
