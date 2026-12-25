"""R2 refit and a matched full-pool, within-batch sensitivity check."""
from pathlib import Path
import os,sys,hashlib, json,math, argparse,time,warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import pandas as pd
from baalexp import run_experiment as re, strategies as st
from baalexp.data import load_dataset,train_val_test_split_indices,initial_labeled_split
from baalexp.utils import env_report
re.tqdm=lambda x,**k:x
warnings.filterwarnings('ignore',category=FutureWarning,message='The .probability. parameter was deprecated.*')
def require(ok,s):
    if not ok: raise RuntimeError(s)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(np.asarray(x,dtype='<i8').tobytes()).hexdigest()
def check_inputs():
    for line in (ROOT/'data.sha256').read_text().splitlines():
        h,p=line.split('  ')
        require(sha(ROOT/p)==h,p+' input mismatch')
    for line in (ROOT/'reference/tag_sums').read_text().splitlines():
        h,p=line.split('  ')
        if p.startswith('src/'):require(sha(ROOT/p)==h,p+' source mismatch')
@lru_cache(None)
def dataset(ds):
    d=load_dataset(ROOT/'data',ds,46 if ds=='ABIDE_B' else None)
    A=ds=='ABIDE_A'
    require(d.X.shape==((871,320) if A else (949,1584)) and np.isfinite(d.X).all(),'matrix')
    require(np.bincount(d.sensitive).tolist()==([144,727] if A else [146,803]),'groups')
    require(np.bincount(d.y).tolist()==([403,468] if A else [419,530]),'class')
    require(np.array_equal(d.X[:,46],d.sensitive) and np.all(d.X[:,46]+d.X[:,47]==1),'proxy')
    if A:require(d.feature_names[46:48]==['SEX_1','SEX_2'],'group labels')
    return d
S='stratified_uncertainty';W='baal_weighted';P='baal';D='adaptive';U='uncertainty'
def design():
    cfg=[]
    for ds in ('ABIDE_A','ABIDE_B'):
        for c in ('lr','svm','mlp'):
            def add(pre,end,methods,scope='shortlist',seq=False,targ='pool',k=math.log(2)):
                cfg.append(dict(name=f'{pre}_{ds}_{c}_{end}',ds=ds,clf=c,methods=methods,scope=scope,seq=seq,target=targ,kappa=k))
            add('A','pool',[U,S,P,W,D])
            add('P','poolscope',[P,W,D],'pool')
            if ds=='ABIDE_A' and c!='mlp':
                add('B','balanced',[U,S,P,W,D],targ='balanced')
                add('B','explicit30',[U,S,P,W,D],targ='explicit')
            if ds=='ABIDE_A' and c=='lr':
                add('C','seq',[U,S,P,W,D],seq=True)
                add('K','kappa_sqrt2',[D],k=0.34657359027997264)
                add('K','kappa_log4',[D],k=1.3862943611198906)
                add('S','pool_scope',[D],'pool')
            else:add('T','seq',[P,W,D],seq=True)
            add('Z','fullseq',[S,P,W,D],'pool',True)
    return cfg
def options(c):
    old=sys.argv;sys.argv=['refit']
    try:a=re.parse_args()
    finally:sys.argv=old
    a.classifier=c['clf'];a.dataset=c['ds'];a.sensitive_index=46 if a.dataset=='ABIDE_B' else None
    a.target_distribution=c['target'];a.target_pi='0.3,0.7' if c['target']=='explicit' else None
    a.intra_batch=c['seq'];a.adaptive_scope=c['scope'];a.adaptive_kappa=c['kappa']
    a.k_candidates=5000 if c['name'][0] in ('P','Z') else 200
    return a
def task(item):
    c,seed,out,fast=item
    d=dataset(c['ds']); a=options(c)
    if fast:
        from fast_binary import enable
        enable()
    tr,va,te=train_val_test_split_indices(d.y,d.sensitive,seed)
    ini,u=initial_labeled_split(tr,d.y,d.sensitive,40,seed)
    require(len(set(tr)|set(va)|set(te))==len(tr)+len(va)+len(te)==len(d.y),'split overlap')
    require(set(ini).isdisjoint(u) and set(ini)|set(u)==set(tr),'init')
    rows=[];batches=[];overlap=[]
    for m in c['methods']:
        orig=re.make_strategy
        def wrapped(*argv,**kw):
            strat=orig(*argv,**kw)
            if strat.name!=P or a.intra_batch:return strat
            fn=strat.select
            def instrument(**kwargs):
                selected=fn(**kwargs)
                pool=kwargs['unlabeled_idx'];q=kwargs['queried_idx'];b=kwargs['batch_size']
                prob=kwargs['backend'].predict_proba(kwargs['X'][pool])
                ent=st.entropy_from_proba(prob);order=np.argsort(-ent)
                ix=order[:a.k_candidates];cand=pool[ix]
                vals=st.candidate_qbias_values(d.sensitive,q,cand,kwargs['target_distribution'])
                front=st.non_dominated_mask(-ent[ix],vals)
                miss=b-len(set(selected)&set(pool[order[:b]]))
                overlap.append(dict(file=c['name'],seed=seed,n_before=len(q),front=int(front.sum()),any_entropy_tie=int(np.unique(ent[ix]).size<len(ix)),replaced=miss,shortfall=max(0,b-int(front.sum()))))
                return selected
            strat.select=instrument
            return strat
        re.make_strategy=wrapped
        try:r,h=re.run_one_strategy(a,d,seed,m)
        finally:re.make_strategy=orig
        require(len(h)==12 and len(r)==13,'incomplete trace')
        flat=[]
        for j,event in enumerate(h):
            ids=event['selected_indices']; flat.extend(ids)
            require(len(ids)==10 and len(set(flat))==len(flat) and set(flat)<=set(u),'invalid batch')
            k=int((d.sensitive[flat]==0).sum())
            require(abs(k/len(flat)-r[j+1]['query_p_group0'])<1e-10,'count')
            batches.append(dict(file=c['name'],strategy=m,seed=seed,n=len(flat),k0=k,train=digest(tr),validation=digest(va),test=digest(te),initial=digest(ini),batch_set=digest(sorted(ids)),batch_order=digest(ids),query_set=digest(sorted(flat))))
        rows.extend(r)
    dest=out/'parts'/f"{c['name']}_{seed}"
    for tag,values in [('audit',batches),('overlap',overlap),('run',rows)]:
        if not values:continue
        path=dest.with_suffix('.'+tag+'.csv')
        pd.DataFrame(values).to_csv(path.with_suffix('.part'),index=False)
        os.replace(path.with_suffix('.part'),path)
    return len(c['methods'])
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--mode',choices=['r2','extension','all','quick'],default='all')
    ap.add_argument('--fast',action='store_true')
    args=ap.parse_args()
    check_inputs()
    cfg=[c for c in design() if args.mode=='all' or (args.mode=='r2' and c['name'][0] not in 'TZ') or (args.mode=='extension' and c['name'][0] in 'TZ') or (args.mode=='quick' and c['name'][0] in 'AZ')]
    for ds in ('ABIDE_A','ABIDE_B'):dataset(ds)
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False);(out/'parts').mkdir()
    plan=dict(matrix=cfg,fast=args.fast,env=env_report(),workers=args.workers,mode=args.mode,runner=sha(__file__),optimizer=sha(ROOT/'fast_binary.py') if args.fast else None)
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    jobs=[(c,s,out,args.fast) for s in range(1 if args.mode=='quick' else 10) for c in cfg]
    start=time.time();i=0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for j,n in enumerate(pool.map(task,jobs),1):
            i+=n
            if j%5==0 or j==len(jobs):print(f'{j}/{len(jobs)} tasks, {i} trajectories, {time.time()-start:.1f}s',flush=True)
    (out/'DONE').write_text(str(i))
if __name__=='__main__':main()
