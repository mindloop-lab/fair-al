"""Thread sensitivity check on four identified trajectories. Leaves the primary runs intact."""
import experiment as e
import numpy as np, pandas as pd, os, sys
from pathlib import Path
output=(Path(sys.argv[1]) if len(sys.argv)>1 else Path("runs/diagnostic"))
output.mkdir(parents=True,exist_ok=True)
from threadpoolctl import threadpool_limits,threadpool_info
e.check_inputs()
stats=[]
for threads in [1,2,4,8]:
 with threadpool_limits(limits=threads,user_api='blas'):
    for name,seed,m in [('A_ABIDE_A_lr_pool',9,'adaptive'),('A_ABIDE_A_lr_pool',3,'adaptive'),('B_ABIDE_A_lr_balanced',6,'adaptive'),('A_ABIDE_B_mlp_pool',4,'uncertainty')]:
        cfg=next(c for c in e.design() if c['name']==name)
        a=e.options(cfg)
        d=e.dataset(cfg['ds']);r,h=e.re.run_one_strategy(a,d,seed,m)
        ref=pd.read_csv(e.ROOT/'reference'/'results'/(name+'.csv'))
        z=ref[(ref.seed==seed)&(ref.strategy==m)].sort_values('round').reset_index(drop=True)
        raw=pd.DataFrame(r)
        rec=dict(arch=threadpool_info()[0]['architecture'],threads=threads,file=name,seed=seed,strategy=m)
        for col in ['balanced_accuracy','auc','q_bias']:
            rec[col+'_mismatches']=int(((z[col]-raw[col]).abs()>1e-10).sum())
        stats.append(rec);print(rec,flush=True)
pd.DataFrame(stats).to_csv(output/("sensitivity_"+os.environ.get("OPENBLAS_CORETYPE","default")+".csv"),index=False)
