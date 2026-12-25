import experiment as e
import fast_binary as f
import numpy as np
from time import perf_counter
import statistics
st=e.st
e.check_inputs()
rng=np.random.default_rng(20261218)
class Predict:
    def predict_proba(self,X):return X
checks=0
for i in range(100):
    m=int(rng.integers(15,90))
    groups=rng.integers(2,size=m)
    if i%8==0:groups[:]=0
    p=rng.uniform(.01,.99,m)
    if i%3==0:p=np.round(p,1)
    X=np.stack([p,1-p],1);q=int(rng.integers(0,m-10))
    ids=rng.permutation(m);pool=ids[q:];hist=ids[:q]
    target=np.array([[.5,.5],[.3,.7],[101/609,508/609],[103/664,561/664]][i%4])
    args=(Predict(),X,groups,pool,hist,10,target)
    a=f.cand(groups,hist,pool,target);b=f.legacy_cand(groups,hist,pool,target)
    e.require(np.array_equal(a,b),'q')
    score=-st.entropy_from_proba(X[pool])
    e.require(np.array_equal(f.nd(score,a),f.legacy_nd(score,b)),'front')
    s=(st.StratifiedUncertaintyStrategy(i),Predict(),X,None,groups,pool,hist,10,target)
    e.require(np.array_equal(f.strat(*s),f.legacy_strat(*s)),'stratified')
    for mode in ('weighted','knee'):
        args2=(*args,12 if i%2 else m,mode,i)
        e.require(np.array_equal(f.intra(*args2),f.legacy_intra(*args2)),'sequential')
    checks+=5
print(checks,'synthetic equality checks passed, including ties and missing groups')
for m in (200,600):
    p=rng.uniform(.01,.99,m+40)
    X=np.stack([p,1-p],1);groups=rng.integers(0,2,len(X))
    ids=np.arange(40,m+40);hist=np.arange(40);target=np.array([101/609,508/609])
    for name,fn,new,args in [
        ('stratified',f.legacy_strat,f.strat,(st.StratifiedUncertaintyStrategy(1),Predict(),X,None,groups,ids,hist,10,target)),
        ('pareto_seq',f.legacy_intra,f.intra,(Predict(),X,groups,ids,hist,10,target,m,'knee',1)),
        ('weighted_seq',f.legacy_intra,f.intra,(Predict(),X,groups,ids,hist,10,target,m,'weighted',1))]:
        times=[]
        for fun in (fn,new):
            vals=[]
            for _ in range(7):
                t=perf_counter();z=fun(*args);vals.append((perf_counter()-t)*1000)
            times.append(statistics.median(vals))
        e.require(np.array_equal(fn(*args),new(*args)),name)
        print(name,m,'original %.3f ms, optimized %.3f ms'%tuple(times))
