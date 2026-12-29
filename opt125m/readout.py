"""Paired OPT-125M study. Run python -m opt125m.readout --help at the repo root."""

import argparse
import csv
import json
import math
import multiprocessing as mp
from itertools import islice
import platform
import tempfile
from pathlib import Path
from statistics import median

from gpt2 import readout as r
from gpt2 import native_readout as native
from .inputs import JOBS_SHA256, MODEL, N, REVISION, ROOT, VOCAB, WORK, load_jobs, prepare

# Fingerprint of sorted (group, document, position, prefix digest, target) keys.
# An audit can verify the paired inputs without loading a tokenizer or a checkpoint.
KEYS_SHA256 = "a7cf0b0f8ef16c3133cf1f022bf78f0fdb24b20cf8ebf2fb7d77e62ca4648ee5"


def grid_for(deadline):
    if deadline < 1:
        raise ValueError("No complete two-stage readout fits the CPU median")
    return sorted({r.shots(768, d) for d in (0.1, 0.03, 0.01)} | {deadline})


def validate_timing(info):
    """Recompute the grid from the nine measured B latencies, in seconds."""
    times = info["times"]
    if len(times) != 9 or not all(math.isfinite(t) and t > 0 for t in times):
        raise ValueError("Expected nine positive CPU measurements")
    t = median(times)
    m = r.cap(N, 12, 1000, 1, t)
    required = dict(model=MODEL, revision=REVISION, inputs=JOBS_SHA256,
                    n=N, deadline=m, grid=grid_for(m), reference="B",
                    threads=1, timed_book="10146")
    if (any(info[k] != value for k, value in required.items())
            or not math.isclose(info["ms"], t * 1000, rel_tol=0, abs_tol=1e-8)
            or not r.waves(N, 12, m, 1000) * 1e-6 <= t < r.waves(N, 12, m + 1, 1000) * 1e-6):
        raise ValueError("Checkpoint, inputs or measured deadline disagree with the grid")
    return info


def preflight(jobs):
    """Check the native shortcut against the full causal language model."""
    import torch
    r.load(MODEL, checkpoint=WORK / "opt")
    c = r.net.config
    if (c.model_type, c.num_hidden_layers, c.num_attention_heads,
            c.hidden_size, c.vocab_size) != ("opt", 12, 12, 768, VOCAB):
        raise ValueError("Unexpected OPT configuration")
    # Two inputs per group keep both margin strata nonempty in the smoke audit.
    probes = [job for g in native.GROUPS for job in islice(
        (item for item in jobs if item[0] == g), 2
    )]
    for group, doc, _, seq in probes:
        x = torch.tensor([seq[:-1]])
        a = r.forward(x, project=False)
        with torch.inference_mode():
            ref = r.net(x, use_cache=False).logits[0, -1]
        if a.argmax() != ref.argmax() or not float((a - ref).abs().max()) < 0.002:
            raise ValueError(f"Native logit check failed for {group}/{doc}")
    return probes


def calibrate(jobs):
    import torch
    import transformers
    book = next(x for x in jobs if x[0] == "pg19")
    info = r.cpu(book[-1][:-1])
    info.update(model=MODEL, n=N, revision=REVISION, inputs=JOBS_SHA256,
                reference="B", timed_book=book[1], grid=grid_for(info["deadline"]),
                threads=torch.get_num_threads(), torch=str(torch.__version__),
                numpy=r.np.__version__, transformers=transformers.__version__,
                platform=platform.platform(), python=platform.python_version())
    return validate_timing(info)


def paired_trial(task):
    job, grid = task
    projected = r.trial((*job, N, grid))
    control = native.trial(job, grid)
    for p, d in zip(projected, control, strict=True):
        if any(p[k] != d[k] for k in ("group", "doc", "position", "prefix", "target", "m", "a")):
            raise ValueError("A/B/C and A/D runs have different keys or reference choices")
        if not abs(p["nll_a"] - d["nll_a"]) < 1e-4:
            raise ValueError("Native reference changed between paired passes")
    return projected, control


def record(jobs, info, trials, workers):
    """Reserve a new directory. A partial run can never replace an existing log."""
    trials.mkdir(exist_ok=False)
    (trials / "timing.json").write_text(json.dumps(info, indent=2) + "\n")
    tasks = [(job, info["grid"]) for job in jobs]
    with (mp.get_context("fork").Pool(workers) as pool,
          (trials / "projected_trials.csv").open("x", newline="") as fp,
          (trials / "native_trials.csv").open("x", newline="") as fn):
        for i, pair in enumerate(pool.imap(paired_trial, tasks), 1):
            if i == 1:
                writers = [csv.DictWriter(f, list(batch[0]), lineterminator="\n")
                           for f, batch in zip((fp, fn), pair)]
                for w in writers:
                    w.writeheader()
            for w, batch in zip(writers, pair):
                w.writerows(batch)
            fp.flush()
            fn.flush()
            if i % 10 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} prefixes", flush=True)


def timing(root):
    return validate_timing(json.loads((root / "trials/timing.json").read_text()))


def check_keys(projected, grid):
    rows = native.read_rows(projected, grid)
    keys = []
    for (group, doc, m), row in rows.items():
        if (not all(0 <= int(row[k]) < VOCAB for k in ("a", "b", "c"))
                or row["model"] != MODEL or int(row["n"]) != N):
            raise ValueError(f"Invalid OPT row at {group}/{doc}/{m}")
        if m == grid[0]:
            keys.append([group, doc, int(row["position"]), row["prefix"], int(row["target"])])
    if r.sha(json.dumps(sorted(keys)).encode()) != KEYS_SHA256:
        raise ValueError("Unexpected OPT document, position, prefix or target")


def audit(root=ROOT):
    """Build the same four tables as the GPT-2 study from verified OPT logs."""
    from .report import calculator
    info = timing(root)
    grid = info["grid"]
    trials = root / "trials"
    projected = trials / "projected_trials.csv"
    check_keys(projected, grid)
    results = r.audit([(projected, info)])
    out = root / "results"
    native.audit(trials / "native_trials.csv", out / "native_summary.csv",
                 projected_path=projected, model=MODEL, grid=grid, vocab_size=VOCAB)
    r.write_summary(results, out)
    r.joint_feasibility(results, out, grid=grid)
    calculator(results, root / "feasibility.html")


def check(probes, info):
    """Run every path at all budgets on six inputs, without publishing results."""
    grid = info["grid"]
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        folder = Path(tmp) / "trials"
        record(probes, info, folder, workers=2)
        summaries = r.audit([(folder / "projected_trials.csv", info)])
        if (len(summaries) != len(native.GROUPS) * len(grid)
                or any(row["size"] != 2 for row in summaries)):
            raise ValueError("Incomplete smoke test")
        with (folder / "native_trials.csv").open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != len(probes) * len(grid) or any(
                not (0 <= float(d["tv_ad"]) <= 1 and 0 <= int(d["d"]) < VOCAB
                     and math.isfinite(float(d["nll_d"]))) for d in rows):
            raise ValueError("Invalid native readout in smoke test")
    print(f"Checked {len(rows)} paired cases. No study results written.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check", "run", "replay", "audit"))
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    if not __debug__ or args.workers < 1:
        parser.error("Use at least one worker and keep Python assertions enabled")
    if args.action == "prepare":
        return prepare()
    if args.action == "audit":
        return audit()
    if args.action == "run" and any((ROOT / item).exists() for item in (
            "trials", "results", "feasibility.html")):
        parser.error("Existing OPT trials found. Use audit or replay to preserve them.")
    replay = args.action == "replay"
    info = timing(ROOT) if replay else None
    jobs = load_jobs()
    probes = preflight(jobs)
    if not replay:
        info = calibrate(jobs)
    if args.action == "check":
        return check(probes, info)
    out = Path(tempfile.mkdtemp(prefix="replay-", dir=WORK)) if replay else ROOT
    print(f"Writing {MODEL} to {out} at budgets {info['grid']}", flush=True)
    record(jobs, info, out / "trials", args.workers)
    audit(out)


if __name__ == "__main__":
    main()
