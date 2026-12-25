"""Optional acceleration layer for the binary R2 protocols, leaving archived sources unchanged."""
import numpy as np
from baalexp import strategies as st
legacy_nd=st.non_dominated_mask
legacy_intra=st._intra_batch_fairal
legacy_cand=st.candidate_qbias_values
legacy_strat=st.StratifiedUncertaintyStrategy.select
def two_costs(current,target):
    # Evaluate the same R2 float operations just twice, including EPS normalization.
    return np.array([st.q_bias(np.concatenate((current,[g])),target) for g in (0,1)])
def cand(sensitive,queried_idx,cand_idx,target_distribution):
    if len(target_distribution)!=2:return legacy_cand(sensitive,queried_idx,cand_idx,target_distribution)
    return two_costs(sensitive[queried_idx],target_distribution)[sensitive[cand_idx]]
def nd(f1,f2):
    if not len(f1):return np.zeros(0,bool)
    levels=np.unique(f2)
    if len(levels)>2 or not np.isfinite(f1).all() or not np.isfinite(f2).all():
        return legacy_nd(f1,f2)
    # Each TV level can contribute only the tied minima of f1, and only on strict improvement.
    best=np.inf;mask=np.zeros(len(f1),bool)
    for v in levels:
        m=f2==v; mv=f1[m].min()
        if mv<best:mask[m & (f1==mv)]=True;best=mv
    return mask
def strat(self,backend,X,y,sensitive,unlabeled_idx,queried_idx,batch_size,target_distribution):
    if len(target_distribution)!=2:
        return legacy_strat(self,backend,X,y,sensitive,unlabeled_idx,queried_idx,batch_size,target_distribution)
    order=np.random.default_rng(self.seed+len(queried_idx)).permutation(len(unlabeled_idx))
    ent=st.entropy_from_proba(backend.predict_proba(X[unlabeled_idx]))
    history=sensitive[queried_idx].copy();take=[]
    for _ in range(min(batch_size,len(order))):
        values=two_costs(history,target_distribution)[sensitive[unlabeled_idx[order]]]
        pos=np.flatnonzero(np.isclose(values,values.min()))
        j=pos[np.argmax(ent[order[pos]])]
        idx=unlabeled_idx[order[j]];take.append(idx)
        order=np.delete(order,j);history=np.append(history,sensitive[idx])
    return np.asarray(take,dtype=int)
def intra(backend,X,sensitive,unlabeled_idx,queried_idx,batch_size,target_distribution,k_candidates,mode,seed,lambda_weight=.5,epsilon=.03):
    if len(target_distribution)!=2 or mode not in ('knee','weighted'):
        return legacy_intra(backend,X,sensitive,unlabeled_idx,queried_idx,batch_size,target_distribution,k_candidates,mode,seed,lambda_weight,epsilon)
    ent=st.entropy_from_proba(backend.predict_proba(X[unlabeled_idx]))
    rank=np.argsort(-ent);short=rank[:k_candidates];ids=unlabeled_idx[short];f=-ent[short]
    remaining=np.arange(len(ids));history=sensitive[queried_idx].copy();take=[]
    for _ in range(min(len(ids),batch_size)):
        a=f[remaining];q=two_costs(history,target_distribution)[sensitive[ids[remaining]]]
        if mode=='weighted':
            j=np.argmin(lambda_weight*st.normalize_minmax(a)+(1-lambda_weight)*st.normalize_minmax(q))
        else:
            front=np.flatnonzero(nd(a,q))
            f1=a[front];f2=q[front]
            dist=np.sqrt(st.normalize_minmax(f1)**2+st.normalize_minmax(f2)**2)
            j=front[np.lexsort((remaining[front],f2,f1,dist))[0]]
        x=ids[remaining[j]];take.append(x)
        history=np.append(history,sensitive[x]);remaining=np.delete(remaining,j)
    return st._fill_to_batch(np.array(take,dtype=int),unlabeled_idx[rank],min(batch_size,len(rank)))
def enable():
    st.candidate_qbias_values=cand
    st.non_dominated_mask=nd
    st.StratifiedUncertaintyStrategy.select=strat
    st._intra_batch_fairal=intra
