"""Pretrained GPT-2 Small pilot, independent of the historical Table 13.

Run from repository root with Python 3.12 on Linux:
pip install -r requirements.txt
pip install torch transformers==4.57.3 tokenizers==0.22.2 pyarrow safetensors
python gpt2_readout.py --count 100 --workers 5
The first run downloads about 530 MiB into a local cache. Never commit the cache.
Use --cache DIR to reuse files. Results are separate from data/ and outputs/.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse, csv, hashlib, json, multiprocessing, platform, time, urllib.request
from pathlib import Path
from importlib.metadata import version
import numpy as np
import torch
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from transformers import GPT2LMHeadModel
from benchmark import tomo, shots
from deadline import cap
from estimate import waves

N, L, P, SEED = 128, 12, 1000, 20261227
FILES = {
    'model.safetensors':'248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707',
    'config.json':'0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4',
    'tokenizer.json':'8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6',
    'test.parquet':'74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7',
}

def prepare(root):
    root.mkdir(parents=True,exist_ok=True)
    for name, digest in FILES.items():
        path=root/name
        url=('datasets/cais/mmlu/resolve/main/all/test-00000-of-00001.parquet'
             if name=='test.parquet' else 'openai-community/gpt2/resolve/main/'+name)
        if not path.exists():
            urllib.request.urlretrieve('https://huggingface.co/'+url,path)
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                raise ValueError('Unexpected file checksum: '+name)

def prompts(root,count):
    tok=Tokenizer.from_file(str(root/'tokenizer.json'))
    questions=pq.read_table(root/'test.parquet',columns=['question'])['question'].to_pylist()
    seen=set()
    for i in np.random.default_rng(SEED).permutation(len(questions)):
        ids=tok.encode(questions[i]).ids
        prefix=tuple(ids[:N])
        if len(ids)<=N or prefix in seen:
            continue
        j=len(seen)
        seen.add(prefix)
        yield 'mmlu',j,int(i),prefix
        u=np.random.default_rng([SEED,1,j]).integers(0,50257,N)
        yield 'random',j,-1,tuple(map(int,u))
        if len(seen)==count:
            return
    raise ValueError('Insufficient distinct long prompts')

@torch.inference_mode()
def predict(ids,projected=True,m=None,rng=None):
    # Per-head projected Q,K Frobenius norms over each visible prefix.
    # Keep GPT-2 residuals, learned biases, MLP, final LN and tied head.
    t=model.transformer
    x=t.wte(ids)+t.wpe(torch.arange(N))
    for i,b in enumerate(t.h):
        q,k,v=[a.reshape(1,N,12,64).transpose(1,2)
               for a in b.attn.c_attn(b.ln_1(x)).chunk(3,dim=-1)]
        scores=q@k.transpose(-1,-2)
        if projected:
            def norms(a):
                return a.square().sum(-1).cumsum(-1).sqrt().unsqueeze(-1)
            scores=scores/(norms(q)*norms(k)).clamp_min(1e-20)
        else:
            scores=scores/8
        y=scores.masked_fill(mask,-torch.inf).softmax(-1)@v
        x=x+b.attn.c_proj(y.transpose(1,2).reshape(1,N,768))
        x=x+b.mlp(b.ln_2(x))
        if i==L-1:
            x=x[:,-1:]
        if m is not None:
            # Ideal side information: restore the exact incoming row norm.
            scale=x.norm(dim=-1,keepdim=True)
            x=torch.from_numpy(tomo(x[0].numpy(),m,rng))[None]*scale
    return model.lm_head(t.ln_f(x))[0,-1]

def tv(a,b):
    return float((a.softmax(-1)-b.softmax(-1)).abs().sum()/2)

def trial(job):
    group,j,row,seq=job
    ids=torch.tensor([seq])
    a=predict(ids,False)
    b=predict(ids)
    gap=b.topk(2).values
    records=[]
    for m in budgets:
        rng=np.random.default_rng([SEED,2,int(group=='random'),j,m])
        c=predict(ids,True,m,rng)
        records.append(dict(group=group,index=j,mmlu_row=row,m=m,native=int(a.argmax()),
            projected=int(b.argmax()),sampled=int(c.argmax()),gap=float(gap[0]-gap[1]),
            tv_ab=tv(a,b),tv_bc=tv(b,c),tv_ac=tv(a,c)))
    return records

def main():
    global model,mask,budgets
    ap=argparse.ArgumentParser()
    ap.add_argument('--cache',type=Path,default=Path.home()/'.cache'/'gpt2-readout')
    ap.add_argument('--replay-ms',type=float,help='Use archived CPU deadline in ms for budget selection and ratios')
    ap.add_argument('--count',type=int,default=100)
    ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--out',type=Path,default=Path('gpt2_results'))
    args=ap.parse_args()
    if min(args.count,args.workers)<1:
        ap.error('count and workers must be positive')
    prepare(args.cache)
    torch.set_num_threads(1)
    model=GPT2LMHeadModel.from_pretrained(str(args.cache),local_files_only=True,
        use_safetensors=True,attn_implementation='eager').eval()
    mask=torch.ones(N,N,dtype=torch.bool).triu(1)
    jobs=list(prompts(args.cache,args.count))
    checks=[]
    for job in jobs[:6]:
        ids=torch.tensor([job[-1]])
        with torch.inference_mode():
            hf=model(ids,use_cache=False).logits[0,-1]
        manual=predict(ids,False)
        torch.testing.assert_close(manual,hf,rtol=1e-5,atol=0.001)
        assert manual.argmax()==hf.argmax()
        checks.append(float((manual-hf).abs().max()))
    # Matched projected FP32 CPU baseline; no tokenization or model load.
    ids=torch.tensor([jobs[0][-1]])
    for _ in range(3):
        predict(ids).argmax()
    times=[]
    for _ in range(9):
        start=time.perf_counter()
        predict(ids).argmax()
        times.append(time.perf_counter()-start)
    cpu=float(np.median(times))
    if args.replay_ms is not None:
        if not np.isfinite(args.replay_ms) or args.replay_ms<=0:
            ap.error('Replay deadline must be finite and positive')
        cpu=args.replay_ms/1000
    deadline=cap(N,L,P,1,cpu)
    budgets=sorted({shots(768,d) for d in (.1,.03,.01)}|{deadline})
    meta=dict(seconds=times,median=float(np.median(times)),reference_seconds=cpu,deadline=deadline,checks=checks,budgets=budgets,
              cpu=platform.platform(),python=platform.python_version(),seed=SEED,
              packages={k:version(k) for k in ['numpy','torch','transformers','pyarrow','tokenizers','safetensors','scipy']})
    print(meta,flush=True)
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'run.json').write_text(json.dumps(meta,indent=2))
    with multiprocessing.get_context('fork').Pool(args.workers) as pool, (args.out/'trials.csv').open('w') as f:
        data=[]
        for batch in pool.imap(trial,jobs):
            if not data:
                writer=csv.DictWriter(f,fieldnames=batch[0].keys())
                writer.writeheader()
            writer.writerows(batch)
            f.flush()
            data+=batch
    summary=[]
    for group in ['mmlu','random']:
        for m in budgets:
            rows=[r for r in data if r['group']==group and r['m']==m]
            us=waves(N,L,m,P)
            line=dict(group=group,m=m,n=len(rows),projected_ms=us/1000,cpu_ratio=us/1e6/cpu)
            for pair,x,y in [('ab','native','projected'),('bc','projected','sampled'),('ac','native','sampled')]:
                line['matches_'+pair]=sum(r[x]==r[y] for r in rows)
                line['mean_tv_'+pair]=float(np.mean([r['tv_'+pair] for r in rows]))
            summary.append(line)
            print(line)
    with (args.out/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=summary[0].keys())
        w.writeheader()
        w.writerows(summary)

if __name__=='__main__':
    main()
