"""Matched first-token readout experiment on fresh prompts. No hardware time measured here."""
import os
os.environ['QT_THREADS']='1'
from . import benchmark as b
from .estimate import waves
import numpy as np
import csv,math
from pathlib import Path
data=Path(__file__).resolve().parents[1]/'data'
def cap(n,l,p,us,t):
    lo,hi=0,math.ceil(t*1e6*p/us)+1
    while hi-lo>1:
        m=(lo+hi)//2
        if waves(n,l,m,p)*us*1e-6 <= t:lo=m
        else:hi=m
    return lo
def main():
    n,l,h,d,v=128,12,12,768,50257
    with open(data/'cpu_summary.csv') as f:
        cpu=float(next(r for r in csv.DictReader(f) if r['N']=='128' and r['H']=='12')['median_s'])
    deadline=cap(n,l,1000,1,cpu)
    stages=[b.shots(d,.1),deadline,b.shots(d,.03),b.shots(d,.01)]
    print(cpu,stages,flush=True)
    keys='seed prompt m ref_id sampled_id match gap err_inf margin_cert'.split()
    with open(data/'deadline_trials.csv','w',newline='') as out:
        wr=csv.DictWriter(out,fieldnames=keys);wr.writeheader()
        for s in range(4):
            b.SEED=20261207+s
            model=b.net(d,l,v);b.register(model,h)
            for j in range(25):
                ids=np.random.default_rng([20261207,271,s,j]).integers(v,size=n)
                label,a,_,_=b.run(model,ids,h)
                gap=float(np.diff(np.sort(a.astype(float))[-2:])[0])
                for m in stages:
                    noisy,c,_,_=b.run(model,ids,h,m=m,rng=np.random.default_rng([20261207,272,s,j,m]))
                    diff=float(abs(a.astype(float)-c).max())
                    wr.writerow(dict(zip(keys,[b.SEED,j,m,label,noisy,int(label==noisy),gap,diff,int(2*diff<gap)])))
                out.flush()
            print('completed seed',b.SEED,flush=True)
            del model
if __name__=='__main__':main()
