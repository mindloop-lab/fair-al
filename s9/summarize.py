"""Audit the refits. Accept only complete design cells. Output aggregate or seed-level results."""
from pathlib import Path
import pandas as pd,numpy as np,math,sys,json
from scipy.stats import t
from experiment import design,require,S,P,W,D,U,ROOT
from itertools import combinations
tol=1e-10
R=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results'
O=R/'audit';O.mkdir(exist_ok=True,parents=True)
def write(df,fn):
    df.to_csv(O/(fn+'.csv'),index=False,float_format='%.16g')
def load(folder,tag):
    f=R/folder
    assert (f/'DONE').exists(),folder
    frames=[]
    for p in sorted((f/'parts').glob('*.'+tag+'.csv')):
        a=pd.read_csv(p)
        a['file']=p.name.split('.')[0].rsplit('_',1)[0]
        frames.append(a)
    return pd.concat(frames,ignore_index=True)
def get(folder):
    d=load(folder,'run')
    d['s']=d.dataset+'/'+d.classifier
    d['protocol']=d.file.str[0]
    d.loc[d.protocol=='T','protocol']='C'
    return d
def unique(d,keys):
    require(not d.duplicated(keys).any(),keys)
    return d.set_index(keys).sort_index()
def stats(delta):
    mu=np.mean(delta)
    if np.ptp(delta)<1e-9:return [mu,np.nan,np.nan,np.nan]
    se=np.std(delta,ddof=1)/np.sqrt(len(delta));z=t.ppf(.975,len(delta)-1)*se
    return [mu,mu-z,mu+z,t.sf(abs(mu)/se,len(delta)-1)*2]
def paired(ep):
    result=[]
    for file,d in ep.groupby('file'):
        name=d.s.iloc[0]
        if file[0] in 'KS':continue
        if file[0] in 'PT':
            d=pd.concat([d,ep[(ep.protocol=='A')&(ep.s==name)&(ep.strategy==S)]])
        for metric in ['ba','qb','pqb']:
            a=d.pivot(index='seed',columns='strategy',values=metric)
            assert a.index.tolist()==list(range(10))
            pairs=[]
            for x in [W,P]:
                for y in [S,D]:
                    vals=a[x].values-a[y].values
                    assert np.isfinite(vals).all()
                    mu,lo,hi,p=stats(vals)
                    pairs.append(dict(file=file,setting=name,a=x,b=y,metric=metric,mean=mu,ci_low=lo,ci_high=hi,p_raw=p,p_holm=np.nan))
            test=sorted([x for x in pairs if np.isfinite(x['p_raw'])],key=lambda x:x['p_raw'])
            prev=0
            for j,x in enumerate(test):
                prev=max(prev,min(1,(len(test)-j)*x['p_raw']));x['p_holm']=prev
            for x in pairs:x['m']=len(test)
            result+=pairs
    return pd.DataFrame(result)
keys=['file','strategy','seed','round']
r=get('r2');e=get('ext');d=pd.concat([r,e],ignore_index=True)
require(len(r)==760*13 and len(e)==390*13,'run matrix')
for cfg in design():
    cell=d[d.file==cfg['name']]
    require(set(cell.strategy)==set(cfg['methods']) and set(cell.seed)==set(range(10)),cfg['name'])
    require((cell['round']==cell.queried_size/10).all() and (cell.labeled_size==cell.queried_size+40).all(),cfg['name'])
    require((cell.intra_batch==cfg['seq']).all() and (cell.threshold_used==.5).all(),'schedule')
    require((cell.target_distribution_mode==cfg['target']).all(),'target')
    require(len(cell)==len(cfg['methods'])*130,'cell count')
r0=r[~r.protocol.isin(['K','S'])]
old=[]
for p in sorted((ROOT/'reference').glob('results*/*_ABIDE_*.csv')):
    t0=pd.read_csv(p);t0['file']=p.stem;old.append(t0)
old=unique(pd.concat(old),keys);new=unique(r,keys)
require(old.index.equals(new.index),'reference keys')
metrics=['balanced_accuracy','auc','q_bias','query_p_group0','eod_abs','group0_sensitivity','group1_sensitivity','group0_specificity','group1_specificity']
checks=[];changes=[]
for m in metrics:
    x=old[m];y=new[m]
    require(np.array_equal(x.isna(),y.isna()),'missing '+m)
    delta=(y-x).abs();bad=delta>tol;end=delta.index.get_level_values('round')==12
    checks.append(dict(metric=m,defined=int(delta.notna().sum()),mismatch=int(bad.sum()),max_abs=float(delta.max()),endpoint_changes=int(bad[end].sum()),endpoint_max=float(delta[end].max())))
    if bad.any():
        a=pd.DataFrame({'archive':x[bad],'refit':y[bad],'delta':y[bad]-x[bad]}).reset_index()
        a['metric']=m;changes.append(a)
write(pd.DataFrame(checks),'vs_archive')
write(pd.concat(changes) if changes else pd.DataFrame(columns=keys+['metric','archive','refit','delta']),'deviations')
for v in ['tp','tn','fp','fn']:
    d[v]=d['group0_'+v]+d['group1_'+v]
ba=.5*(d.tp/(d.tp+d.fn)+d.tn/(d.tn+d.fp))
require(np.allclose(ba,d.balanced_accuracy,atol=1e-12,rtol=0),'BA')
trace=pd.concat([load(x,'audit') for x in ['r2','ext']],ignore_index=True)
trace['ds']=trace.file.str.split('_').str[2]
trace['setting']=trace.ds+'/'+trace.file.str.split('_').str[3]
require(len(trace)==1150*12,'audit length')
assert (trace.groupby(['ds','seed'])[['train','validation','test','initial']].nunique()==1).all().all()
j=d[d.queried_size>0].merge(trace,on=['file','strategy','seed'],how='inner')
j=j[j.n==j.queried_size].copy()
assert len(j)==len(trace)
j['bias']=(j.k0/j.n-j.target_p_group0).abs()
j['floor']=(j.n*j.target_p_group0-(j.n*j.target_p_group0).round()).abs()/j.n
j['at_floor']=(j.bias-j.floor).abs()<1e-12
require((j.bias-j.q_bias).abs().max()<1e-10,'q bias from counts')
j=j.sort_values(['file','seed','strategy','n'])
ep=[]
for (f,s,i),b in j.groupby(['file','strategy','seed']):
    a=b.iloc[-1]
    require(b.n.tolist()==list(range(10,121,10)),'batch sizes')
    ep.append(dict(file=f,s=a.s,protocol=a.protocol,strategy=s,seed=i,ba=a.balanced_accuracy,auc=a.auc,eod=a.eod_abs,qb=a.bias,pqb=np.trapezoid(b.bias,b.n)/110,floor_hits=b.at_floor.sum(),share=a.k0/120))
ep=pd.DataFrame(ep);write(ep,'seed_endpoints')
summary=ep.groupby(['file','s','protocol','strategy']).agg(BA=('ba','mean'),SD=('ba','std'),AUC=('auc','mean'),EOD=('eod','mean'),Q=('qb','mean'),I=('pqb','mean'),floor_hits=('floor_hits','sum')).reset_index()
write(summary,'summary')
write(j.groupby(['file','strategy','n'])[['bias','floor','k0','balanced_accuracy','target_p_group0']].mean().reset_index(),'paths')
tests=paired(ep);write(tests,'paired')
for code in ['r2','pool']:
    if code=='r2':
        a=pd.read_csv(ROOT/'reference/results/CONTRASTS.csv')
        a=a[a.kind=='prespecified'].copy();a.file=a.file.str.replace('.csv','',regex=False)
        cols=['file','a','b','metric'];b=tests[tests.file.isin(a.file)]
    else:
        a=pd.read_csv(ROOT/'reference/results_pool/POOL_CONTRASTS.csv').rename(columns={'strategy':'a','comparator':'b','paired_diff':'mean','family_testable':'family_m'})
        cols=['setting','a','b'];b=tests[(tests.file.str.startswith('P_'))&(tests.metric=='ba')]
    a=unique(a,cols);b=unique(b,cols)
    require(a.index.equals(b.index),'contrast keys')
    require((a.family_m==b.m).all(),'family size')
    for col in ['mean','ci_low','ci_high','p_raw','p_holm']:
        require(np.allclose(a[col],b[col],equal_nan=True,atol=1e-9,rtol=0),code+col)
    print(code,'paired',len(b),'matched')
s24=pd.read_csv(ROOT/'reference/results_pool/SENSITIVITY_S24.csv')
for row in s24.itertuples():
    a=ep[(ep.s==row.setting)&(ep.strategy==row.strategy)&ep.protocol.isin(['A','P'])].pivot(index='seed',columns='protocol',values=row.metric)
    diff=stats(a.P.values-a.A.values)
    require(np.allclose([a.A.mean(),a.P.mean(),*diff[:3]],[row.shortlist_mean,row.pool_mean,row.paired_diff,row.ci_low,row.ci_high],atol=.00005001,rtol=0,equal_nan=True),'S24')
print('S24',len(s24),'matched')
pairs=[]
for f,g in trace.groupby('file'):
    for a,b in [(W,D),(W,S),(D,S),(P,S),(P,U)]:
        if not {a,b}<=set(g.strategy):continue
        u=g[g.strategy==a].merge(g[g.strategy==b],on=['seed','n'],suffixes=('_a','_b'),validate='one_to_one')
        v=u[u.n==120]
        pairs.append(dict(file=f,a=a,b=b,n_batches=len(u),equal_cumcount=(u.k0_a==u.k0_b).sum(),equal_batch_members=(u.batch_set_a==u.batch_set_b).sum(),equal_order=(u.batch_order_a==u.batch_order_b).sum(),equal_120_members=(v.query_set_a==v.query_set_b).sum()))
write(pd.DataFrame(pairs),'paired_membership')
over=load('r2','overlap')
write(over.groupby('file').agg(states=('seed','size'),max_front=('front','max'),mean_front=('front','mean'),entropy_ties=('any_entropy_tie','sum'),changed=('replaced',lambda a:(a>0).sum()),max_replaced=('replaced','max')).reset_index(),'same_state_pareto')
print(pd.DataFrame(checks).to_string(index=False))
print(summary[summary.protocol=='Z'].round(6).to_string(index=False))
if (R/'fast'/'DONE').exists():
    qa=[]
    for tag,tables,index in [('run',d,keys),('audit',trace,['file','strategy','seed','n']),('overlap',over,['file','seed','n_before'])]:
        x=unique(tables,index);y=unique(load('fast',tag),index)
        require(x.index.equals(y.index),tag+' keys')
        for col in y.columns:
            if col=='train_seconds':continue
            ok=x[col].eq(y[col]) | (x[col].isna()&y[col].isna())
            qa.append(dict(block=tag,field=col,rows=len(x),disagree=int((~ok).sum())))
    write(pd.DataFrame(qa),'fast_equal')
    require(sum(z['disagree'] for z in qa)==0,'fast mismatch')
    print('Original vs optimized validation passed.')
