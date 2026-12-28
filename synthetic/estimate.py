"""End-to-end feasibility screens. All quantum outputs are CONDITIONAL MODELS.
Recompute from measured CSVs with Python 3.10+ and NumPy. No network needed.
"""
import csv
from math import ceil,log,log2,sqrt,pi
from pathlib import Path
from functools import lru_cache
import numpy as np
from .qrom_budget import sequence_tables,lookup_options
DATA=Path(__file__).resolve().parents[1]/'data'
def read(name):
    with (DATA/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def save(name,rows):
    with (DATA/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def num(rows,k):
    return np.array([float(r[k]) for r in rows])
def shots(d,delta):return ceil(36*log(d)/delta**2)
def rows_needed(n,l):return (l-1)*n+1
def waves(n,l,m,p):
    # Stage 2 needs the measured magnitude distribution of stage 1.
    # Pool all independent copies in a stage, barrier across stages and layers.
    return 2*((l-1)*ceil(n*m/p)+ceil(m/p))
def group(rows,*keys):
    out={}
    for r in rows:out.setdefault(tuple(int(r[k]) for k in keys),[]).append(r)
    return out
def timings():
    out=[];scans=[]
    for (n,h,d,l,v),rs in group(read('cpu_trials'),'N','H','d','L','V').items():
        total=num(rs,'total_s');med=float(np.median(total))
        rec=dict(N=n,H=h,d=d,L=l,V=v,median_s=med,p25_s=np.quantile(total,.25),
                 p75_s=np.quantile(total,.75),input_s=np.median(num(rs,'input_s')),
                 blocks_s=np.median(num(rs,'blocks_s')),head_s=np.median(num(rs,'head_s')),
                 top1=rs[0]['top1'],runs=len(rs))
        out.append(rec)
        for delta in (.1,.03,.01,.003):
            m=shots(d,delta);r=rows_needed(n,l);jobs=r*2*m
            for p in (1,1000,100000,1000000):
                w=waves(n,l,m,p)
                for us in (.001,1.,10.):
                    secs=w*us*1e-6
                    scans.append(dict(N=n,H=h,L=l,d=d,delta=delta,rows=r,per_stage=m,
                        state_calls=jobs,engines=p,us_per_completed_copy=us,waves=w,
                        readout_path_s=secs,cpu_s=med,cpu_over_path=med/secs,
                        required_aggregate_copies_s=jobs/med,break_even_ns_per_engine_copy=med/w*1e9,
                        raw_measurement_bits= r*m*(2*ceil(log2(d))+1),
                        dynamic_reload_scalars=(l-1)*n*d))
    save('cpu_summary',out);save('crossover',scans)
    return out
@lru_cache(None)
def matrix(r,c,b,B,reference=False):
    """One real matrix block encoding; Table 2 leading terms, coherent inverse.
    Reference is positive, so omit the sign; width includes address.
    """
    tabs=sequence_tables(r,c,b)
    if reference:tabs=tabs[:-1]
    t=dep=width=0
    for tab in tabs:
        opt=min((o for o in lookup_options(tab) if o.width<=B),
            key=lambda o:(o.pair_t_cost,o.width))
        t+=opt.pair_t_cost;width=max(width,opt.width)
        if tab.words>1:dep+=2*(ceil(tab.words/opt.block_size)+int(log2(opt.block_size)))
    angles=ceil(log2(r))+ceil(log2(c))
    # Controlled Ry -> two synthesized rotations and two CNOTs per angle bit.
    # log2 precision padded for the number of elementary rotations.
    rotations=2*angles*b
    t_rot=rotations*3*(b+ceil(log2(max(rotations,1))))
    return np.array([t,t_rot,dep+t_rot,width,sum(tab.words*tab.bits for tab in tabs),2*rotations],float)
def query_profile(prof,eps,n,d,norm='l2'):
    """S12 RHS, not an equality or a lower bound. Use measured row data.
    Return a proxy per row. n here is context length. All logs base 2.
    """
    s,w,a,z,u,v=prof.T
    if norm=='std':u=u/sqrt(d);v=v/sqrt(d)
    k=(-8*log2(eps)+4*log2(d)+14*np.log2(a)+6*np.log2(s)+6*np.log2(w)
        -2*np.log2(u)-8*np.log2(v)+.5*np.log2(n/z))
    k=np.maximum(2,np.ceil(k))
    ell=ceil(log2(n))*(k-1)
    q=d*s*w*a**3*ell*np.sqrt(n/z)*k/(u*v)
    return k,q
def ft(t,dep,logical,phys_error,cycle_s,factories,fail=.01):
    """Uniform-distance tile model, independent leading-order terms, ideal pipeline.
    A machine with one data block, not the many-engine readout sweep.
    """
    levels=0;err=phys_error;yield_rate=1.
    while t*err>fail/2:
        yield_rate*=1-15*err
        err=35*err**3;levels+=1
    # enough lower stages for a nominal output every 11 steps per top factory
    fac_tiles=11*sum(15**i for i in range(levels))*factories
    tiles=ceil(1.5*logical)+fac_tiles
    demand=11*t/(factories*yield_rate)
    steps=max(dep,demand)
    for dist in range(3,401,2):
        cycles=dist*steps
        p=0.1*(100*phys_error)**((dist+1)/2)
        if tiles*cycles*p<=fail/2:break
    else:raise ValueError('distance out of range')
    return dict(p_phys=phys_error,cycle_us=cycle_s*1e6,factories=factories,levels=levels,
        logical_patches_proxy=logical,factory_tiles=fac_tiles,tiles=tiles,distance=dist,
        physical_qubits_proxy=2*dist**2*tiles,magic_error_proxy=t*err,
        patch_error_proxy=tiles*cycles*p,depth_s=dep*dist*cycle_s,
        factory_s=demand*dist*cycle_s,ft_core_s=cycles*cycle_s,
        bottleneck='depth' if dep>=demand else 'T supply')
def run_model(cpu):
    profiles=group(read('layer_inputs'),'N','H')
    tree=group(read('host_tree'),'N')
    results=[];layers=[];ext=[]
    for item in cpu:
        n,h,d,l=[item[k] for k in ('N','H','d','L')]
        rs=profiles[n,h]
        r=rows_needed(n,l);assert len(rs)==r
        arr=np.column_stack([num(rs,key) for key in ('alpha_s','alpha_w','alpha_m','Z_min_head','centered_norm1','centered_norm2')])
        host=np.median(num(tree[n,],'host_tree_s'))*l
        for norm,eps in [('l2',.01),('std',.01),('l2',.001)]:
            bits,q=query_profile(arr,eps,n,d,norm)
            k=int(bits.max());b=k+ceil(log2(4*pi*(ceil(log2(n))+ceil(log2(4*d)))))
            for idx in range(l):
                sl=slice(idx*n,min((idx+1)*n,r))
                layers.append(dict(N=n,H=h,L=l,layer=idx+1,norm=norm,state_eps=eps,
                    rows=len(q[sl]),k_max=int(max(bits[sl])),angle_bits=b,query_proxy_sum=q[sl].sum(),
                    query_proxy_min=q[sl].min(),query_proxy_max=q[sl].max()))
            for B in (512,1024,4096,8192,16384):
                # One assumed macro-round, not a traced call graph. S for Q,K,V
                # in each head and one skip. One projection per head and type.
                S=matrix(n,d,b,B);W=matrix(d,d//h,b,B);O=matrix(d,d,b,B)
                M1=matrix(d,4*d,b,B);M2=matrix(4*d,d,b,B)
                ref=matrix(1,d,b,B,True)
                macro=(3*h+1)*S+3*h*W+(h>1)*O+M1+M2
                peak=int(max(x[3] for x in (S,W,M1,M2,ref,*([O] if h>1 else []))))
                # Static tables are distinct; S and tomography reference are dynamic.
                static=l*(3*h*W[4]+(h>1)*O[4]+M1[4]+M2[4])
                dynamic=l*S[4]+r*ref[4]
                settings=[(.01,'qrom',1.,1.,1.,1e-3,1.,16)]
                if B==4096 and norm=='l2' and eps==.01:
                    # delta, memory, query prefactor, nonoracle T multiplier,
                    # relative cost of controlled U, p, cycle in us, factories
                    settings += [(.01,'free_lookup',1,1,1,1e-3,1,16),
                                 (.01,'qrom',.001,0,1,1e-4,.1,256),
                                 (.01,'qrom',1,0,1,1e-3,1,16),
                                 (.01,'qrom',1,9,2,1e-3,1,16),
                                 (.01,'qrom',1,1,1,1e-4,.1,256),
                                 (.1,'qrom',1,1,1,1e-3,1,16),
                                 (.03,'qrom',1,1,1,1e-3,1,16),
                                 (.003,'qrom',1,1,1,1e-3,1,16)]
                for delta,mem,c,extra,ctrl,p,us,F in settings:
                    m=shots(d,delta);rounds=m*(1+ctrl)*np.maximum(1,np.ceil(c*q)).sum()
                    look=mem=='qrom'
                    s_t=(3*h+1)*S[0]*rounds*look
                    w_t=(macro[0]-(3*h+1)*S[0])*rounds*look
                    rot=macro[1]*rounds
                    # Placeholder non-loading work relative to rotation cost,
                    # constant across B. Includes untraced compute/control work.
                    other=extra*rot
                    aux=r*m*(ref[0]*look+ref[1])
                    t=s_t+w_t+rot+other+aux
                    dep=rounds*(macro[2] if look else macro[1])+other+r*m*(ref[2] if look else ref[1])
                    # S12 workspace scaling proxy with coefficient one; no QRAM hardware.
                    ell=ceil(log2(n))*(k-1)
                    logical=ceil(ell*(ceil(log2(n))+2*(ceil(log2(n))+ceil(log2(d))+2))+
                                 ceil(log2(4*d))+ceil(log2(d))+2+(peak if look else b))
                    hw=ft(t,dep,logical,p,us*1e-6,F)
                    raw=r*m*(2*ceil(log2(d))+1)
                    # Sequential1-engine, host-side controls. Only a transfer scenario.
                    bw=1e11
                    io=(raw+(dynamic if look else 32*(l*n*d+r*d)))/(8*bw)
                    reset=2*r*m*us*1e-6
                    setup=host if look else 0
                    total=item['input_s']+setup+io+reset+hw['ft_core_s']+item['head_s']
                    results.append(dict(N=n,d=d,H=h,L=l,norm=norm,state_eps=eps,delta=delta,
                        B=B,memory=mem,query_prefactor=c,extra_over_rotation=extra,controlled_cost=ctrl,
                        angle_bits=b,peak_lookup=int(peak) if look else 0,
                        row_outputs=r,state_calls=2*m*r,macro_rounds_proxy=rounds,
                        S_lookup_T=s_t,weight_lookup_T=w_t,rot_T=rot,other_T_scenario=other,
                        ref_state_T=aux,T_proxy=t,T_depth_proxy=dep,partial_CNOT=rounds*macro[5]+m*r*ref[5],
                        S_fraction=s_t/t,static_table_bits=static if look else 0,
                        dynamic_table_bits=dynamic if look else 0,raw_bits=raw,bandwidth_Bps=bw,
                        host_tree_s=setup,io_s=io,reset_s=reset,**hw,scenario_s=total,
                        cpu_s=item['median_s'],speedup_scenario=item['median_s']/total))
        if n==2048 and h==12:
            for B in (165,512,1024,2048,4096,8192):
                s=matrix(n,d,125,B)
                ext.append(dict(N=n,d=d,b=125,B=B,peak=int(s[3]),lookup_pair_T=int(s[0]),
                             T_depth_lookup_proxy=int(s[2]-s[1])))
    save('resource_scenarios',results);save('layer_queries',layers);save('qrom_extension',ext)
def quality_summary():
    out=[]
    for (n,h,d,l,m),rs in group(read('readout_mc')+read('readout_extra'),'N','H','d','L','m_per_stage').items():
        y=num(rs,'agreement');p=y.mean();z=1.96;k=len(y)
        den=1+z*z/k;mid=(p+z*z/(2*k))/den;half=z*sqrt(p*(1-p)/k+z*z/(4*k*k))/den
        out.append(dict(N=n,H=h,L=l,d=d,delta=rs[0]['delta'],per_stage=m,trials=k,
                        matches=int(y.sum()),agreement=p,wilson_low=max(0.,mid-half),wilson_high=min(1.,mid+half),
                        max_local_error=max(num(rs,'worst_local_linf')),margin_certified=int(sum(num(rs,'margin_cert')))))
    save('quality_summary',out)
if __name__=='__main__':
    cpu=timings();run_model(cpu);quality_summary()
