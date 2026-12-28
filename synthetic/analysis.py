"""Run python -m synthetic.analysis from the repository root. Input: archived data. Output: figures and numeric checks."""
from .deadline import cap
from .estimate import waves,shots,rows_needed
import csv, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
base=Path(__file__).resolve().parents[1]
path=base/'outputs'
path.mkdir(exist_ok=True)
def data(n):
    with (base/'data'/(n+'.csv')).open() as f:return list(csv.DictReader(f))
def save(n,rows):
    with (path/(n+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
host={int(r['N']):float(r['median_s']) for r in data('cpu_summary') if r['H']=='12'}
for n,t in host.items():
    times=[float(r['total_s']) for r in data('cpu_trials') if int(r['N'])==n and r['H']=='12']
    assert len(times)==9 and abs(np.median(times)-t)<1e-10
mcap=cap(128,12,1000,1,host[128])
ms=[shots(768,.1),mcap,shots(768,.03),shots(768,.01)]
assert ms==[23918,65039,265752,2391765]
assert waves(128,12,mcap,1000) <= host[128]*1e6 < waves(128,12,mcap+1,1000)
colors=['#176965','#246499','#ae532b']
ink='#1c3447'
plt.rcParams.update({'font.size':9,'axes.labelcolor':ink,'text.color':ink,'axes.edgecolor':'#9aafba',
    'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','xtick.color':ink,'ytick.color':ink,
    'axes.titlelocation':'left','font.family':'DejaVu Sans','pdf.fonttype':42,'axes.axisbelow':True})
def need(n,m,time):
    a,b=0,n*m
    if waves(n,12,m,b)>time*1e6: return None
    while b-a>1:
        p=(a+b)//2
        if waves(n,12,m,p)<=time*1e6:b=p
        else:a=p
    return b
sc=[]
for n,t in host.items():
    for m in ms:
        j=2*rows_needed(n,12)*m
        sc.append(dict(N=n,cpu_s=t,m=m,J=j,required_per_s=j/t,min_engines_at_one_us=need(n,m,t),
             model_s_at_1000=waves(n,12,m,1000)*1e-6,cap_full=cap(n,12,1000,1,t),
             cap_90pct=cap(n,12,1000,1,t*.9),cap_50pct=cap(n,12,1000,1,t*.5)))
save('break_even',sc)
fig,ax=plt.subplots(figsize=(6.48,2.50))
vals=np.geomspace(8000,4e6,200)
for (n,t),c,mk in zip(host.items(),colors,['o','s','^']):
    ax.plot(vals,2*rows_needed(n,12)*vals/t/1e9,lw=1.6,color=c,label=f'{n:,} input tokens')
    ax.scatter(ms,2*rows_needed(n,12)*np.array(ms)/t/1e9,s=28,marker=mk,c=c,ec='white',lw=.6,zorder=4)
ax.set(xscale='log',yscale='log',ylim=(.04,115),xlim=(8500,4.1e6),ylabel='Required rate (billions/s)',xlabel='Samples per stage per row')
ax.set_xticks([1e4,1e5,1e6,4e6],['10,000','100,000','1,000,000','4,000,000'])
ax.set_yticks([.1,1,10,100],['0.1','1','10','100'])
ax.minorticks_off()
ax.axhline(1,lw=1,ls='--',color=ink)
ax.text(3.8e6,1.25,'1,000 engines at 1 μs per sample',ha='right',fontsize=8)
ax.grid(axis='y',color='#d7e0e4',lw=.55)
ax.legend(frameon=False,loc='upper left',fontsize=8.2,ncol=1,handlelength=1.8)
fig.tight_layout(pad=.45);fig.savefig(path/'rate.pdf');plt.close(fig)
r=data('deadline_trials')
assert len(r)==400
keys={(int(x['seed']),int(x['prompt']),int(x['m'])):x for x in r}
assert len(keys)==400
a=np.zeros((4,25,4),int);gaps=[];certs=[]
for s in range(4):
    for i in range(25):
        trial=[keys[20261207+s,i,m] for m in ms]
        assert len({(x['ref_id'],x['gap']) for x in trial})==1
        for j,x in enumerate(trial):
            assert int(x['match'])==(x['ref_id']==x['sampled_id'])
            assert int(x['margin_cert'])<=int(x['match'])
            a[s,i,j]=int(x['match'])
        gaps.append(float(trial[0]['gap']))
        certs.append([int(x['margin_cert']) for x in trial])
gaps=np.array(gaps);certs=np.array(certs)
rng=np.random.default_rng(20261211)
boot=sum(a[s][rng.integers(25,size=(50000,25))].sum(axis=1) for s in range(4))
ci=np.percentile(boot,[2.5,97.5],axis=0)
gap50=np.median(gaps); assert (gaps<gap50).sum()==50
x=a.reshape(100,4)
summary=[]
for j,m in enumerate(ms):
    secs=waves(128,12,m,1000)/1e6
    summary.append(dict(m=m,calls=m*2818,ms=secs*1000,cpu_multiple=secs/host[128],match_pct=int(x[:,j].sum()),
             low_pct=ci[0,j],high_pct=ci[1,j],**{f'seed_{s+1}_of_25':int(a[s,:,j].sum()) for s in range(4)},
             lower_half_of_50=int(x[gaps<gap50,j].sum()),upper_half_of_50=int(x[gaps>=gap50,j].sum()),
             certified=int(certs[:,j].sum())))
save('agreement',summary)
delt=boot[:,3]-boot[:,1]
gains=int(((x[:,3]==1)&(x[:,1]==0)).sum());losses=int(((x[:,3]==0)&(x[:,1]==1)).sum())
diffci=np.percentile(delt,[2.5,97.5])
print(summary, 'paired changes', gains,losses,diffci, 'median gap',gap50)
print('mode frequencies per seed',[max(sum(z['ref_id']==row['ref_id'] for z in r if row['seed']==z['seed'] and int(z['m'])==mcap) for row in r if int(row['seed'])==20261207+s) for s in range(4)])
from collections import Counter
modes=[]
for s in range(4):
    ref=[keys[20261207+s,i,mcap]['ref_id'] for i in range(25)]
    top=Counter(ref).most_common()
    assert top[0][1]>top[1][1]
    modes.extend([z==top[0][0] for z in ref])
mask=np.array(modes)
assert mask.sum()==75 and x[mask].sum(0)[[1,3]].tolist()==[61,74]
assert x[~mask].sum(0)[[1,3]].tolist()==[15,24]
save('diagnostics',[dict(m=m,modal_matches=int(x[mask,j].sum()),modal_n=int(mask.sum()),
    other_matches=int(x[~mask,j].sum()),other_n=int((~mask).sum()),median_logit_gap=gap50)
    for j,m in enumerate(ms)])
save('paired_change',[dict(baseline_m=ms[1],comparison_m=ms[3],gains=gains,losses=losses,
    difference_pp=gains-losses,lo_pp=diffci[0],hi_pp=diffci[1])])
fig,(left,right)=plt.subplots(1,2,figsize=(6.48,2.50),gridspec_kw={'width_ratios':[1.16,1]})
v=np.array([q['cpu_multiple'] for q in summary]);hit=x.sum(0)
left.set_xscale('log');left.set_xlim(.23,65);left.set_ylim(-2,106)
left.axvspan(.23,1,color='#e1f1ec')
left.axvline(1,c=colors[0],lw=1.1,ls='--')
left.text(1.18,6,'CPU deadline',fontsize=7.8,color=colors[0])
left.axhline(95,c='#758790',lw=.9,ls=':')
left.errorbar(v,hit,yerr=np.abs(ci-hit),fmt='o',ls='none',capsize=3,ms=6,c=ink,ecolor=ink)
left.set_xticks([.37,1,4.09,36.77],['0.37','1','4.09','36.77']);left.minorticks_off()
left.set(xlabel='Modeled time / CPU median',ylabel='Top-1 agreement (%)')
left.set_title('A   Decision agreement',fontsize=9.4,pad=6)
right.set_title('B   Effect of the logit gap',fontsize=9.4,pad=6)
right.set_ylim(-2,106);right.set_xlim(-.6,3.6)
for ax in [left,right]:
    ax.set_yticks([0,25,50,75,100]);ax.grid(axis='y',color='#d7e0e4',lw=.55)
for j,subset in enumerate([gaps<gap50,gaps>=gap50]):
    right.bar(np.arange(4)+(j-.5)*.37,x[subset].mean(0)*100,width=.35,color=[colors[2],colors[0]][j],label=['Small gap','Large gap'][j])
right.set_xticks(range(4),['24k','65k','266k','2.39M'])
right.set_xlabel('Samples per stage per row')
right.legend(ncol=2,fontsize=7.3,loc='upper center',bbox_to_anchor=(.5,-.275),frameon=False,columnspacing=1,handlelength=1)
fig.subplots_adjust(left=.085,right=.988,top=.85,bottom=.30,wspace=.29)
fig.savefig(path/'agreement.pdf');plt.close(fig)
commands={'deadlineHits':hit[1],'fineHits':hit[3],'coarseHits':hit[0],'middleHits':hit[2],
'pairGain':gains,'pairLoss':losses,'pairDiff':gains-losses,'ciLow':round(diffci[0]),'ciHigh':round(diffci[1]),
'smallGap':summary[1]['lower_half_of_50'],'largeGap':summary[1]['upper_half_of_50'],
'certHit':summary[1]['certified'],'gapUnits':f'{gap50*1e3:.3f}'}
(path/'numbers.tex').write_text(''.join('\\newcommand{\\'+k+'}{'+str(v)+'}\n' for k,v in commands.items()))
with open(path/'table.tex','w') as f:
    for q in summary:
        cells=[f"{q['m']:,}",f"{q['ms']:,.2f}"]+[str(q[f'seed_{i}_of_25']) for i in range(1,5)]+[str(q['match_pct'])+'\\%',f"{q['low_pct']:.0f}--{q['high_pct']:.0f}\\%"]
        f.write(' & '.join(cells)+' \\\\ \n')
