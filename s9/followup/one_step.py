"""Same posterior, same query history, same shortlist. No hypothetical selection enters training."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import experiment as e
import pandas as pd, numpy as np
from concurrent.futures import ProcessPoolExecutor
orig=e.re.make_strategy
def one(item):
    c,seed=item;d=e.dataset(c['ds'])
    rows=[];a=e.options(c)
    def factory(*args,**kw):
        s=orig(*args,**kw)
        if s.name!=e.P:return s
        base=s.select
        def select(**k):
            x=base(**k);q=k['queried_idx'];u=k['unlabeled_idx'];g=k['sensitive'];b=k['batch_size'];pi=k['target_distribution'][0]
            h=e.st.entropy_from_proba(k['backend'].predict_proba(k['X'][u]))
            rank=np.argsort(-h);ix=rank[:200];short=u[ix];H=h[ix];n0=(g[q]==0).sum();n=len(q)+b
            assert len(short)==200 and set(x)<=set(short) and b==10
            mask=np.isin(short,x)
            y=short[:b]
            kx=int((g[x]==0).sum());ky=int((g[y]==0).sum())
            f=lambda j:abs((n0+j)/n-pi)
            A=H[g[short]==0];B=H[g[short]==1]
            possible=np.arange(max(0,b-len(B)),min(b,len(A))+1)
            # Best sum entropy at each possible group count, with a common shortlist
            best={j:(A[:j].sum()+B[:b-j].sum())/b for j in possible}
            opt=min(possible,key=lambda j:(f(j),-best[j]))
            hx=H[mask].mean();hy=H[:b].mean()
            assert abs(best[ky]-hy)<1e-12 and max(best.values())-hy<1e-12
            assert f(kx)>=f(opt)-1e-12 and hx<=best[kx]+1e-12
            dom=[j for j in possible if f(j)<=f(kx)+1e-12 and best[j]>=hx-1e-12 and (f(j)<f(kx)-1e-12 or best[j]>hx+1e-12)]
            rows.append(dict(setting=c['ds']+'/'+c['clf'],seed=seed,n=n,k0_before=n0,pi0=pi,k_p=kx,k_u=ky,k_best=opt,group0_supply=len(A),
                q_p=f(kx),q_u=f(ky),q_best=f(opt),mean_h_p=hx,mean_h_u=hy,mean_h_best=best[opt],
                changed=b-len(set(x)&set(y)),dominated=int(bool(dom)),loss_at_fixed_count=best[kx]-hx))
            return x
        s.select=select
        return s
    e.re.make_strategy=factory
    try:r,h=e.re.run_one_strategy(a,d,seed,e.P)
    finally:e.re.make_strategy=orig
    assert len(rows)==len(h)==12
    for rec,t in zip(rows,r[1:]):assert abs(rec['q_p']-t['q_bias'])<1e-10
    return rows
if __name__=='__main__':
    e.check_inputs()
    tasks=[(c,i) for c in e.design() if c['name'].startswith('A_') for i in range(10)]
    with ProcessPoolExecutor(max_workers=int(sys.argv[2])) as pool:
        d=pd.DataFrame([r for chunk in pool.map(one,tasks) for r in chunk])
    assert len(d)==720
    d.to_csv(Path(sys.argv[1])/'one_step.csv',index=False)
    print(d.assign(better=d.q_p<d.q_u-1e-12,worse=d.q_p>d.q_u+1e-12,at_min=abs(d.q_p-d.q_best)<1e-12,chg=d.changed.gt(0),info=(d.mean_h_u-d.mean_h_p)>1e-12).groupby('setting')[['better','worse','at_min','chg','info','dominated']].sum())
