"""Matched synthetic CPU benchmark and ideal output sampling. No QPU is used."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]=os.getenv('QT_THREADS','4')
import csv,json,sys,platform,time
from pathlib import Path
import numpy as np
import scipy
from scipy.special import ndtr
from threadpoolctl import threadpool_info
from math import ceil,log,sqrt

DATA=Path(__file__).resolve().parents[1]/'data'
DATA.mkdir(exist_ok=True)
V,D,L=50257,768,12
SEED=20261206
clock=time.perf_counter
def save(name,rows):
    with (DATA/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)
def ln(x):
    y=x-x.mean(-1,keepdims=True)
    den=np.linalg.norm(y,axis=-1,keepdims=True)
    return y/den,den[:,0]
def net(d,l,v):
    rg=np.random.default_rng(SEED)
    def W(i,j):
        return rg.standard_normal((i,j),dtype=np.float32)/np.float32(sqrt(i))
    embedding=W(v,d); position=W(2048,d); out=W(v,d)
    blocks=[(W(d,d),W(d,d),W(d,d),W(d,d),W(d,4*d),W(4*d,d)) for _ in range(l)]
    return embedding,position,blocks,out
def shots(d,delta):
    return ceil(36*log(d)/delta**2)
def tomo(y,m,rng):
    # Kerenidis, Landman & Prakash, Alg. 3, two multinomial draws per row.
    x=unit(y.astype(np.float64))
    a=np.sqrt(rng.multinomial(m,x*x)/m)
    pos=(x+a)**2/4
    # The (1,i) outcomes are pooled since only (0,i) is needed.
    p=np.column_stack((pos,np.maximum(0,1-pos.sum(1))))
    plus=rng.multinomial(m,p/p.sum(1,keepdims=True))[:,:-1]
    return np.where(plus>0.4*m*a*a,a,-a).astype(np.float32)
def run(model,ids,h,profile=None,m=None,rng=None,all_last=False):
    t0=clock()
    emb,pos,blocks,out=model
    n=len(ids);d=emb.shape[1];k=d//h
    x=unit(emb[ids]+pos[:n])
    mask=np.triu(np.full((n,n),-np.inf,np.float32),1)
    t1=clock()
    worst=0.
    for i,(wq,wk,wv,wo,w1,w2) in enumerate(blocks):
        last=i==len(blocks)-1 and not all_last
        qx=x[-1:] if last else x
        def split(y):
            return y.reshape(-1,h,k).transpose(1,0,2)
        q=split(qx@wq); key=split(x@wk); val=split(x@wv)
        # Each input row has norm 1. All head matrices use common valid
        # Frobenius upper bound stored in model_info. Divisor is N*alpha_w^2.
        aw=ALPHA[id(wq),h]
        a=(q@key.transpose(0,2,1))/np.float32(n*aw*aw)
        if not last: a+=mask
        if profile is not None:
            z=np.exp(a.astype('float64')).sum(-1).min(0)
        a-=a.max(-1,keepdims=True);np.exp(a,out=a); a/=a.sum(-1,keepdims=True)
        y=(a@val).transpose(1,0,2).reshape(-1,d)
        if h>1: y=y@wo
        u,s1=ln(qx+y)
        f=u@w1
        f*=ndtr(f)
        x,s2=ln(u+f@w2)
        if profile is not None:
            am=max(float(np.linalg.norm(w)) for w in (w1,w2))
            for j,(zz,r,rp) in enumerate(zip(z,s1,s2)):
                profile.append(dict(N=n,H=h,L=len(blocks),d=d,layer=i+1,row=n if last else j+1,
                    alpha_s=sqrt(n),alpha_w=aw,alpha_m=am,Z_min_head=zz,
                    centered_norm1=float(r),centered_norm2=float(rp)))
        if m is not None:
            noisy=tomo(x,m,rng);worst=max(worst,float(abs(noisy-x).max()));x=noisy
    t2=clock()
    logits=out@x[-1]
    idx=int(logits.argmax());t3=clock()
    return idx,logits,(t1-t0,t2-t1,t3-t2,t3-t0),worst
ALPHA={}
def register(model,h):
    for wq,wk,wv,*_ in model[2]:
        ALPHA[id(wq),h]=max(float(np.linalg.norm(a)) for w in (wq,wk,wv) for a in np.split(w,h,axis=1))
def prep(n,d,reps=3):
    # FP64 host tree construction only, no arbitrary precision, routing or QROM compilation.
    x=np.random.default_rng(SEED).normal(size=(n,d));timings=[]
    for _ in range(reps+1):
        t=clock()
        s=np.packbits(x<0)
        mass=np.pad(x*x,((0,0),(0,2**(d-1).bit_length()-d)))
        angles=[]
        for _stage in range(2):
            while mass.shape[1]>1:
                l,r=mass[:,::2],mass[:,1::2]
                angles.append(np.arctan2(np.sqrt(r),np.sqrt(l)))
                mass=l+r
            mass=mass.T
        timings.append(clock()-t)
        del angles
    return timings[1:]
def quality(model,h,n,trials,errs):
    d=model[0].shape[1];l=len(model[2]);v=len(model[0])
    register(model,h)
    for i in range(trials):
        ids=np.random.default_rng(SEED+100+i).integers(v,size=n)
        base,b,_,_=run(model,ids,h)
        b=b.astype(float); gap=np.sort(b)[-1]-np.sort(b)[-2]
        for delta in errs:
            m=shots(d,delta)
            noisy,c,_,worst=run(model,ids,h,m=m,rng=np.random.default_rng([SEED,i,m,n,h]))
            yield dict(N=n,d=d,H=h,L=l,V=v,prompt=i,delta=delta,m_per_stage=m,
                       ref_top1=base,sampled_top1=noisy,agreement=int(base==noisy),ref_margin=gap,
                       logit_linf=float(abs(c-b).max()),worst_local_linf=worst,
                       margin_cert=int(2*abs(c-b).max()<gap))
def main():
    model=net(D,L,V)
    raw=[];profiles=[];pre=[];quality_data=[]
    for h,n in [(1,2048),(12,128),(12,512),(12,2048)]:
        register(model,h)
        ids=np.random.default_rng(SEED+100).integers(V,size=n)
        ref=run(model,ids,h,profile=profiles)[0]
        run(model,ids,h)
        for i in range(9):
            idx,logits,ts,_=run(model,ids,h);assert idx==ref
            raw.append(dict(N=n,H=h,d=D,L=L,V=V,repeat=i+1,top1=idx,
                input_s=ts[0],blocks_s=ts[1],head_s=ts[2],total_s=ts[3]))
        print(n,h,'median',np.median([x['total_s'] for x in raw[-9:]]),flush=True)
        save('cpu_trials',raw);save('layer_inputs',profiles)
        if h==12:
            for i,t in enumerate(prep(n,D)):pre.append(dict(N=n,d=D,repeat=i+1,host_tree_s=t))
            save('host_tree',pre)
    quality_data.extend(quality(model,12,2048,3,[.01]))
    save('readout_mc',quality_data)
    print('large readout trials done',flush=True)
    small=net(64,4,512)
    quality_data.extend(quality(small,4,32,100,[.1,.03,.01]))
    save('readout_mc',quality_data)
    cpu=next((s.split(':')[-1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in s),'unknown') if Path('/proc/cpuinfo').exists() else platform.processor()
    pools=[{k:v for k,v in p.items() if k!='filepath'} for p in threadpool_info()]
    meta=dict(cpu=cpu,python=sys.version,numpy=np.__version__,scipy=scipy.__version__,blas=pools,
        seed=SEED,platform=platform.platform(),precision='float32',timing='perf_counter, 2 warmups + 9 timed, batch 1, no cache, synthetic weights resident',device='CPU')
    (DATA/'environment.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()
