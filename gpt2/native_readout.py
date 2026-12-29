"""D: replay the archived budgets using native GPT-2 attention with readout.

Run python -m gpt2.native_readout audit for the paired archive check.
Run python -m gpt2.readout prepare before replaying the model.
"""
from . import readout as r
import argparse
import csv
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np

GROUPS = {"news": 1, "pg19": 2, "random": 3}
GRID = tuple(r.ARCHIVED["grid"])


def trial(job, grid=GRID):
    import torch
    group, doc, position, seq = job
    n = 256
    prefix = seq[-n - 1 : -1]
    target = seq[-1]
    x = torch.tensor([prefix])
    a = r.forward(x, project=False).double().log_softmax(-1)
    first, second = a.topk(2).values
    rows = []
    for m in grid:
        # Reset to C's seed. State-dependent multinomial draws can diverge.
        rng = np.random.default_rng([r.SEED, GROUPS[group], int(doc), n, m])
        d = r.forward(x, project=False, m=m, rng=rng).double().log_softmax(-1)
        rows.append(dict(group=group, doc=doc, position=position,
                         prefix=r.digest(prefix), target=target, m=m,
                         a=int(a.argmax()), d=int(d.argmax()),
                         gap_a=float(first-second), tv_ad=r.tv(a,d),
                         nll_a=-float(a[target]), nll_d=-float(d[target])))
    return rows


def run(path, workers):
    import torch
    if path.exists():
        raise FileExistsError(path)
    jobs = json.loads(Path("base.json").read_text()) + list(r.news("gpt2", 100))
    assert len(set((g,doc) for g,doc,_,_ in jobs)) == len(jobs) == 300
    r.load("gpt2")
    for group in GROUPS:
        seq = next(t[3] for t in jobs if t[0] == group)
        x = torch.tensor([seq[-257:-1]])
        a = r.forward(x, project=False)
        with torch.inference_mode():
            ref = r.net(x, use_cache=False).logits[0, -1]
        assert ref.argmax() == a.argmax() and float((ref-a).abs().max()) < .002
    print("starting", flush=True)
    with mp.get_context("fork").Pool(workers) as pool, path.open("x", newline="") as out:
        for i, rows in enumerate(pool.imap(trial, jobs)):
            if i == 0:
                writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            out.flush()
            if i % 10 == 0:
                print(i+1, r.time.ctime(), flush=True)


def read_rows(path, grid=GRID):
    rows = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            k = row["group"], row["doc"], int(row["m"])
            if k in rows or k[0] not in GROUPS or k[2] not in grid:
                raise ValueError(f"Unexpected or duplicate key {k}")
            rows[k] = row
    if len(rows) != 100 * len(GROUPS) * len(grid):
        raise ValueError(f"Incomplete file: {path}, {len(rows)} rows")
    return rows


def audit(path, summary_path, *, projected_path=None, model="gpt2",
          grid=GRID, vocab_size=50257):
    """AD minus BC, in percentage points. Resample whole inputs within group."""
    if projected_path is None:
        projected_path = r.TRIALS / "projected_trials.csv"
    src, dst = read_rows(projected_path, grid), read_rows(path, grid)
    if src.keys() != dst.keys():
        raise ValueError("Input or budget mismatch")
    for k, row in src.items():
        d = dst[k]
        if row["model"] != model or row["n"] != "256":
            raise ValueError(k)
        for name in ["position", "prefix", "target", "a"]:
            if row[name] != d[name]:
                raise ValueError((k, name))
        if not abs(float(row["nll_a"]) - float(d["nll_a"])) < 1e-4:
            raise ValueError((k, "native baseline changed"))
        if not (0 <= int(d["d"]) < vocab_size and 0 <= float(d["tv_ad"]) <= 1
                and 0 <= float(row["tv_bc"]) <= 1):
            raise ValueError(k)
        for col in ("gap_a", "nll_a", "nll_d"):
            v = float(d[col])
            if not np.isfinite(v) or v < 0:
                raise ValueError((k, col))
    summary = []
    for g in ("pg19", "news", "random"):
        docs = [doc for group, doc, m in src if group == g and m == grid[0]]
        if len(docs) != 100 or len({src[g,doc,grid[0]]["prefix"] for doc in docs}) != 100:
            raise ValueError(g)
        for doc in docs:
            for col in ("prefix", "target", "position", "a", "b"):
                if len({src[g,doc,m][col] for m in grid}) != 1:
                    raise ValueError((g, doc, col))
        ix = np.random.default_rng(784319).integers(0, 100, (10000, 100))
        for m in grid:
            rows = [{**src[g,doc,m], **dst[g,doc,m]} for doc in docs]

            def values(field):
                return np.array([float(x[field]) for x in rows])

            def ci(y):
                return np.percentile(y[ix].mean(axis=1), [2.5, 97.5])

            ad, bc = values("a") == values("d"), values("b") == values("c")
            delta = 100 * (ad.astype(int) - bc.astype(int))
            tv = values("tv_ad") - values("tv_bc")
            lo, hi = ci(delta)
            tlo, thi = ci(tv)
            alo, ahi = ci(100 * ad)
            summary.append(dict(
                group=g, m=m, n_inputs=len(rows),
                ad_hits=ad.sum(), ad_lo_pct=alo, ad_hi_pct=ahi,
                bc_hits=bc.sum(), ad_only=(ad & ~bc).sum(), bc_only=(bc & ~ad).sum(),
                ad_minus_bc_pp=delta.mean(), lo_pp=lo, hi_pp=hi,
                tv_ad=values("tv_ad").mean(), tv_bc=values("tv_bc").mean(),
                tv_delta=tv.mean(), tv_lo=tlo, tv_hi=thi,
                nll_a=values("nll_a").mean() if g != "random" else "",
                nll_d=values("nll_d").mean() if g != "random" else "",
            ))
    summary_path.parent.mkdir(exist_ok=True)
    with summary_path.open("w", newline="") as out:
        writer = csv.DictWriter(out, list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    print(f"Matched {len(src):,} prompt-budget pairs. Wrote {summary_path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "audit"])
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--trials", type=Path, help="Path to custom native trials")
    args = parser.parse_args()
    path = args.trials.resolve() if args.trials else r.TRIALS / "native_trials.csv"
    if args.action == "run":
        if args.trials is None:
            path = r.WORK / "native_replay.csv"
        r.use_workdir()
        run(path, args.workers)
    if path == r.TRIALS / "native_trials.csv":
        summary_path = r.RESULTS / "native_summary.csv"
    else:
        summary_path = path.with_name(path.stem + "_summary.csv")
    audit(path, summary_path)
