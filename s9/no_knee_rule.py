"""Shared rule for the ordering sensitivity check."""
import numpy as np
from baalexp import strategies as st
def noknee(backend,X,sensitive,unlabeled_idx,queried_idx,batch_size,target_distribution,k_candidates,mode,seed):
    assert mode=='knee'
    ent=st.entropy_from_proba(backend.predict_proba(X[unlabeled_idx]))
    rank=np.argsort(-ent); cut=rank[:k_candidates]; cand=unlabeled_idx[cut]
    f=-ent[cut];v=st.candidate_qbias_values(sensitive,queried_idx,cand,target_distribution)
    nd=st.non_dominated_mask(f,v)
    order=np.lexsort((cand[nd],v[nd],f[nd]))
    return st._fill_to_batch(cand[nd][order[:batch_size]],unlabeled_idx[rank],batch_size)
