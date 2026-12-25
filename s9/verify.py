"""Offline verification using only aggregate outputs. No data files needed."""
from pathlib import Path
import sys
import pandas as pd,numpy as np
from prepare import reference,root
reference()
if not __debug__:raise RuntimeError('Use python without -O')
O=(Path(sys.argv[1]) if len(sys.argv)>1 else root/'results')/'audit'
d=pd.read_csv(O/'refit_rounds.csv.gz')
key=['file','seed','strategy']
assert not d.duplicated(key+['round']).any() and len(d)==14950
assert (d.groupby(key)['round'].agg(list).map(tuple)==tuple(range(13))).all()
assert (d.queried_size==10*d['round']).all() and (d.labeled_size==40+d.queried_size).all()
for m in ['tp','fp','tn','fn']:d[m]=d['group0_'+m]+d['group1_'+m]
def check(x,y,tol=1e-10):
    np.testing.assert_allclose(x,y,atol=tol,rtol=0)
check(.5*(d.tp/(d.tp+d.fn)+d.tn/(d.tn+d.fp)),d.balanced_accuracy)
sens=lambda g:d[g+'_tp']/(d[g+'_tp']+d[g+'_fn'])
for g in ["group0","group1"]:
    d[g+"_sensitivity"]=sens(g)
    d[g+"_specificity"]=d[g+"_tn"]/(d[g+"_tn"]+d[g+"_fp"])
check(abs(sens('group0')-sens('group1')),d.eod_abs)
b=d[d['round']>0].copy()
check(b.k0/b.queried_size,b.query_p_group0)
check(abs(b.k0/b.queried_size-b.target_p_group0),b.q_bias)
check(b.groupby(key).k0.diff().dropna().between(0,10),1)
ep=pd.read_csv(O/'seed_endpoints.csv').set_index(key).sort_index()
final=b[b['round']==12].set_index(key).sort_index()
assert len(ep)==1150 and ep.index.equals(final.index)
for m,k in [('ba','balanced_accuracy'),('auc','auc'),('eod','eod_abs'),('qb','q_bias')]:check(ep[m],final[k])
check(ep.pqb,b.groupby(key).q_bias.agg(lambda a:np.trapezoid(a.to_numpy(),dx=10)/110).sort_index())
ks=key+['round']
a=pd.concat([pd.read_csv(p).assign(file=p.stem) for p in sorted((root/'reference').glob('results*/*_ABIDE_*.csv'))]).set_index(ks).sort_index()
r=d[~d.file.str.startswith(('T_','Z_'))].set_index(ks).sort_index()
assert len(a)==9880 and a.index.equals(r.index)
for x in pd.read_csv(O/'vs_archive.csv').itertuples():
    diff=(a[x.metric]-r[x.metric]).abs()
    assert (diff>1e-10).sum()==x.mismatch and diff.notna().sum()==x.defined
    assert (diff.xs(12,level='round')>1e-10).sum()==x.endpoint_changes
fast=pd.read_csv(O/'fast_equal.csv')
assert len(fast)==81 and fast.disagree.sum()==0
knee=pd.read_csv(O/'knee_control.csv')
assert len(knee)==720 and knee.objective_pairs.max()<=2
tie=pd.read_csv(O/'tie_control.csv')
assert len(tie)==60
n=pd.read_csv(O/'no_knee_rounds.csv')
assert len(n)==780 and not n.duplicated(['file','seed','round']).any()
u=n.merge(d[(d.strategy=='baal')&d.file.str.startswith('A_')],on=['file','seed','round'],validate='one_to_one',suffixes=('_new','_old'))
assert len(u)==780
z=pd.read_csv(O/'no_knee.csv').set_index(['file','seed']).sort_index()
f=u[u['round']==12].set_index(['file','seed']).sort_index()
for m in ['q_bias','auc','balanced_accuracy','eod_abs']:check(f[m+'_new']-f[m+'_old'],z['delta_'+m])
print('Verified 14950 rounds, 1150 endpoints, 9880 historical rows, 780 ablation rounds.')
print('Tie harmonization, ordered agreement vs Weighted:',tie.equal_order_W.sum(),'/ 720')
print('Same-state membership changes without knee distance:',(knee.vs_no_knee_replaced>0).sum(),'/ 720')
print('All aggregate checks passed. Without feature data, selection identities and AUC cannot be regenerated from predictions.')
c=pd.read_csv(O/'canonical.csv')
assert len(c)==60 and not c.duplicated(['file','seed']).any()
assert c.equal_sets.between(0,12).all() and c.equal_final.isin([0,1]).all()
for key in ['balanced_accuracy','auc','q_bias','eod_abs']:
    check(c['delta_'+key],c[key+'_no_knee']-c[key+'_knee'])
print('Paired canonical-order trajectories verified:',len(c))
