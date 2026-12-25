"""Cross-check aggregate outputs with the R3 package. No participant data needed."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
A=Path(__file__).resolve().parents[1]/'results/audit'
O=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'results'
read=lambda p:pd.read_csv(O/(p+'.csv'))
if not __debug__:raise RuntimeError('Disable -O')
t=read('target_rounds');b=read('target_agreement');d=read('one_step')
assert len(t)==5980 and len(b)==6480 and len(d)==720
K=['setting','target','priority','seed']
assert t.groupby(K+['method']).n.apply(lambda x:x.tolist()==list(range(0,121,10))).all()
assert (t.groupby(['setting','target','priority','method']).seed.nunique()==10).all()
v=t[t.n>0].copy()
assert (v.q-abs(v.k0/v.n-v.pi0)).abs().max()<1e-12
assert (v.q>=v.floor-1e-12).all()
v['hit']=abs(v.q-v.floor)<1e-12
cc=v.pivot(index=K+['n'],columns='method',values='k0')
for pair,r in b.groupby('pair'):
    assert not r.duplicated(K+['n']).any()
    x=cc.reindex(r.set_index(K+['n']).index)
    assert (x[pair[0]].eq(x[pair[1]]).astype(int).values==r.same_count.values).all()
    assert (r.same_order<=r.same_set).all()
summary=v.groupby(K+['method']).agg(q=('q','last'),pqb=('q',lambda x:np.trapezoid(x,dx=10)/110),ba=('ba','last'),auc=('auc','last'),eod=('eod','last'),hits=('hit','sum')).reset_index()
summary.to_csv(O/'target_endpoints.csv',index=False)
summary.groupby(['setting','target','priority','method']).agg(ba=('ba','mean'),auc=('auc','mean'),q=('q','mean'),pqb=('pqb','mean'),eod=('eod','mean'),hits=('hits','sum')).to_csv(O/'target_summary.csv')
b.groupby(['setting','target','priority','pair']).agg(n=('n','size'),counts=('same_count','sum'),sets=('same_set','sum'),ordered=('same_order','sum')).to_csv(O/'agreements.csv')
p=read('precision_pairs');f=read('precision_events')
assert len(p)==40 and len(f)==720 and (f.n%10==5).all() and (f.n*3==10*f.k0_before+5).all()
o=p[p.arm=='exactW']
assert o.same_order.sum()==240 and o.filter(regex='max_abs_').abs().max().max()<1e-12
z=b.query("pair=='SW' and target=='explicit' and priority=='common'").groupby(['setting','seed']).sum(numeric_only=True)
w=p[p.arm=='W'].set_index(['setting','seed']).sort_index()
assert (z.same_order==w.same_order).all() and (z.same_set==w.same_sets).all()
assert w.first_difference.isin([5,15]).all()
old=pd.read_csv(A/'refit_rounds.csv.gz')
old=old[old.file.str.startswith('A_')].copy()
old['setting']=old.dataset+'/'+old.classifier
k=['setting','seed','n']
a=old[old.strategy=='baal'].rename(columns={'queried_size':'n'});a=a[a.n>0]
h=d.merge(a,on=k,validate='one_to_one')
assert len(h)==720 and (h.q_p-h.q_bias).abs().max()<1e-10 and (h.k0_before+h.k_p==h.k0).all()
kk=pd.read_csv(A/'knee_control.csv')
kk['setting']=kk.file.str[2:9]+'/'+kk.file.str.split('_').str[3]
hk=d.merge(kk,on=k,validate='one_to_one')
assert len(hk)==720 and (hk.changed==hk.vs_entropy_replaced).all()
assert (abs(d.q_u-abs((d.k0_before+d.k_u)/d.n-d.pi0))<1e-12).all()
assert (d.mean_h_p<=d.mean_h_u+1e-12).all()
d=d.assign(improved=d.q_p<d.q_u-1e-12,unchanged=abs(d.q_p-d.q_u)<1e-12,worse=d.q_p>d.q_u+1e-12,delta=d.q_p-d.q_u,changed_set=d.changed>0)
table=d.groupby('setting').agg(n=('n','size'),changed=('changed_set','sum'),lower=('improved','sum'),equal=('unchanged','sum'),higher=('worse','sum'),mean_diff=('delta','mean'),dominated=('dominated','sum'))
table.to_csv(O/'one_step_summary.csv');print(table.to_string())
old=old[old.strategy.isin(['baal_weighted','adaptive'])]
g=old.groupby(['setting','seed','strategy']).k0.diff().dropna()
assert len(g)==1440 and (g.to_numpy().reshape(-1,12)==np.array([0,10,0,0,0,0,0,10,0,0,0,0])).all()
print('Default W and D single-group batches',len(g))
print(b.query("pair=='SW' and priority=='common'").groupby('target')[['same_count','same_set','same_order']].sum())
print('Checks passed')
