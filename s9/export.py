"""Create a shareable, aggregate-only extract and paired protocol audit."""
import sys
from pathlib import Path
import pandas as pd, numpy as np
from experiment import ROOT,S,W,P,D,require
R=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results'
O=R/'audit'
def collect(tag):
    def read(p):
        df=pd.read_csv(p)
        df['file']=p.name.split('.')[0].rsplit('_',1)[0]
        return df
    return pd.concat([read(p) for f in ['r2','ext'] for p in sorted((R/f/'parts').glob('*.'+tag+'.csv'))],ignore_index=True)
def save(df,name):
    df.to_csv(O/(name+'.csv'),index=False,float_format='%.16g')
cols='file dataset classifier strategy seed round labeled_size queried_size target_p_group0 query_p_group0 balanced_accuracy auc eod_abs q_bias group0_tp group0_tn group0_fp group0_fn group1_tp group1_tn group1_fp group1_fn'.split()
d=collect('run')[cols]
tr=collect('audit')
a=d.merge(tr[['file','strategy','seed','n','k0']].rename(columns={'n':'queried_size'}),on=['file','strategy','seed','queried_size'],how='left',validate='one_to_one')
assert len(a)==14950 and (a.k0.isna()==a['round'].eq(0)).all()
a['k0']=a.k0.fillna(0).astype(int)
a.to_csv(O/'refit_rounds.csv.gz',index=False,compression={'method':'gzip','mtime':0})
tr['s']=tr.file.str.slice(2).str.split('_').str[:3].str.join('_')
tr['c']=tr.file.str[0].replace('T','C')
x=tr[tr.c.isin(list('APCZ'))]
key=['s','strategy','seed','n']
rows=[]
for u,v in [('A','P'),('C','Z'),('A','C'),('P','Z'),('A','Z')]:
    p=x[x.c==u].merge(x[x.c==v],on=key,suffixes=('_x','_y'),validate='one_to_one')
    for (setting,m),g in p.groupby(['s','strategy']):
        assert len(g)==120
        rows.append(dict(first=u,second=v,setting=setting,strategy=m,n=len(g),same_counts=(g.k0_x==g.k0_y).sum(),same_sets=(g.batch_set_x==g.batch_set_y).sum(),same_order=(g.batch_order_x==g.batch_order_y).sum()))
z=pd.DataFrame(rows);save(z,'cross_protocol')
print(z.groupby(['first','second','strategy']).sum(numeric_only=True).to_string())
if (O/'knee_control.csv').exists():
    k=pd.read_csv(O/'knee_control.csv')
    ck=collect('overlap')
    ck=ck[ck.file.str.startswith('A_')].copy();ck['n']=ck.n_before+10
    k=k.merge(ck,on=['file','seed','n','front','any_entropy_tie','shortfall'],validate='one_to_one')
    assert len(k)==720 and (k.vs_entropy_replaced==k.replaced).all()
    for col in ['vs_entropy_replaced','strictly_below_cutoff','vs_no_knee_replaced']:
        k[col+'_batches']=k[col].gt(0).astype(int)
    t=k.assign(over2=k.front>2,over10=k.front>10,filled=k.shortfall>0,two=k.objective_pairs==2)
    tabs=t.groupby('file')[['any_entropy_tie','over2','over10','two','filled','shortfall','vs_entropy_replaced_batches','strictly_below_cutoff_batches','vs_no_knee_replaced_batches','vs_no_knee_order_changed']].sum()
    print(tabs.to_string());save(tabs.reset_index(),'knee_summary')
if (O/'tie_control.csv').exists():
    t=pd.read_csv(O/'tie_control.csv')
    assert len(t)==60
    save(t.groupby('file')[['n_tie_steps','n_tie_batches','equal_order_S','equal_sets_S','equal_order_W','equal_sets_W']].sum().reset_index(),'tie_summary')
