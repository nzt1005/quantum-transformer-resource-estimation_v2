"""Frozen GPT-2 and paired readout evaluation. Run from the repository root.
See gpt2/README.md for commands and assumptions. No model fitting or QPU execution.
"""

import os

for k in ("QT_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[k] = "1"
from pathlib import Path
import csv
import hashlib
import json
import math
import random
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
import numpy as np

from .sampling import cap, shots, tomo, waves

ROOT = Path(__file__).resolve().parent
TRIALS = ROOT / "trials"
RESULTS = ROOT / "results"
WORK = ROOT / "work"


def use_workdir():
    """Keep checkpoints, source corpora and new runs out of the archived results."""
    WORK.mkdir(exist_ok=True)
    os.chdir(WORK)


hf = "https://huggingface.co/"


def fetch(x):
    name, url = x
    p = Path(name)
    if not p.exists():
        p.parent.mkdir(exist_ok=True, parents=True)
        for i in range(3):
            try:
                urllib.request.urlretrieve(url, name + ".part")
                Path(name + ".part").rename(p)
                break
            except OSError:
                if i == 2:
                    raise
                time.sleep(2)
    with p.open("rb") as f:
        return name + " " + hashlib.file_digest(f, "sha256").hexdigest()


def acquire(models):
    urls = {
        "news.parquet": hf
        + "datasets/abisee/cnn_dailymail/resolve/main/3.0.0/test-00000-of-00001.parquet",
        "books": hf + "datasets/deepmind/pg19/resolve/main/data/test_files.txt",
    }
    fetch(("books", urls["books"]))
    books = Path("books").read_text().splitlines()
    assert len(set(books)) == 100
    for b in books:
        assert (
            b.startswith("test/")
            and Path(b).stem.isdigit()
            and b == "test/" + Path(b).stem + ".txt"
        )
        urls[b] = "https://storage.googleapis.com/deepmind-gutenberg/" + b
    for model in models:
        repo = {
            "gpt2": "openai-community/gpt2",
            "opt": "facebook/opt-125m",
            "pythia": "EleutherAI/pythia-160m",
        }[model]
        files = ["config.json", "tokenizer.json", "model.safetensors"]
        if model == "opt":
            files = ["config.json", "merges.txt", "vocab.json", "pytorch_model.bin"]
        for f in files:
            urls[model + "/" + f] = hf + repo + "/resolve/main/" + f
    with ThreadPoolExecutor(6) as pool:
        sums = "\n".join(sorted(pool.map(fetch, urls.items()))) + "\n"
    return sums


SEED = 20261227


def sha(x):
    return hashlib.sha256(x).hexdigest()


def digest(ids):
    return sha(",".join(map(str, ids)).encode())


def make(model):
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(model + "/tokenizer.json")

    def enc(text):
        return t.encode(text, add_special_tokens=False)

    # One fixed interior target per PG-19 test book. Cross-tokenizer alignment by character.
    for path in sorted(Path("test").glob("*.txt")):
        text = path.read_text()
        # Find the nearest word boundary to the middle of the book.
        start = max(0, len(text) // 2 - 16384)
        e = enc(text[start : len(text) // 2 + 8192])
        positions = {
            a: i
            for i, (off, b) in enumerate(e.offsets)
            for a in [off + start]
            if i >= 1024
            and b > off
            and text[a : a + 1] == " "
            and text[a + 1 : a + 2].isalpha()
        }
        if model == "gpt2":
            a = min(positions, key=lambda a: abs(a - len(text) // 2))
        else:
            a = pg_offsets[path.stem]
        j = positions[a]
        yield "pg19", path.stem, a, e.ids[j - 1024 : j + 1]
    for j in range(100):
        ids = np.random.default_rng([SEED, 1, j]).integers(0, t.get_vocab_size(), 1025)
        yield "random", str(j), -1, list(map(int, ids))


def news(model, count):
    from .news100 import independent
    return independent(model, count)


def attention(module, query, key, value, attention_mask=None, **kw):
    global calls
    calls += 1
    q, k = query.double(), key.double()

    def f(x):
        return x.square().sum(-1).cumsum(-1).sqrt()

    den = f(q) * f(k)
    assert den.min() > 0
    z = ((q @ k.transpose(-1, -2)) / den.unsqueeze(-1)).tril()
    w = z.exp().tril()
    p = (w / w.sum(-1, True)).to(value.dtype)
    return (p @ value).transpose(1, 2).contiguous(), p


def hook(block, args, out):
    import torch
    global rows
    if noise is None:
        return
    # No later cross-position mixing after the final block.
    x = out[0]
    y = x[:, -1:] if block is layers[-1] else x
    rows += y.size(1)
    m, rng = noise
    scale = y.norm(dim=-1, keepdim=True)
    assert scale.min() > 0
    rec = torch.from_numpy(tomo(y[0].numpy(), m, rng))[None] * scale
    if y.size(1) == 1:
        rec = torch.cat((x[:, :-1], rec), 1)
    return (rec,) + out[1:]


def load(name, *, checkpoint=None):
    import torch
    from transformers import AutoModelForCausalLM, AttentionInterface
    AttentionInterface.register("projected", attention)
    global net, layers, model
    model = name
    torch.set_num_threads(1)
    net = AutoModelForCausalLM.from_pretrained(
        checkpoint if checkpoint is not None else name,
        local_files_only=True, attn_implementation="eager", dtype=torch.float32
    ).eval()
    layers = (
        net.transformer.h
        if name == "gpt2"
        else net.model.decoder.layers if net.config.model_type == "opt" else net.gpt_neox.layers
    )
    assert len(layers) == 12 and net.config.hidden_size == 768
    for b in layers:
        b.register_forward_hook(hook)


def forward(ids, project=True, m=None, rng=None):
    import torch
    with torch.inference_mode():
        return _forward(ids, project, m, rng)


def _forward(ids, project, m, rng):
    global calls, noise, rows
    calls = rows = 0
    noise = None if m is None else (m, rng)
    net.config._attn_implementation = "projected" if project else "eager"
    out = net.base_model(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
    logits = net.get_output_embeddings()(out)[0]
    assert calls == 12 * int(project) and rows == (11 * ids.shape[-1] + 1 if m else 0)
    return logits


def cpu(seq):
    import torch
    x = torch.tensor([seq])
    for _ in range(3):
        forward(x).argmax()
    times = []
    for _ in range(9):
        start = time.perf_counter()
        forward(x).argmax()
        times.append(time.perf_counter() - start)
    d = cap(len(seq), 12, 1000, 1, np.median(times))
    return dict(times=times, deadline=d, ms=float(np.median(times)) * 1000)


def tv(a, b):
    return float((a.exp() - b.exp()).abs().sum() / 2)


def trial(job):
    import torch
    g, doc, pos, seq, n, budgets = job
    ids = torch.tensor([seq[-n - 1 : -1]])
    y = seq[-1]
    a = forward(ids, False).double().log_softmax(-1)
    b = forward(ids).double().log_softmax(-1)
    gap = b.topk(2).values
    base = dict(
        model=model,
        group=g,
        doc=doc,
        position=pos,
        n=n,
        prefix=digest(ids[0].tolist()),
        target=y,
        a=int(a.argmax()),
        b=int(b.argmax()),
        gap=float(gap[0] - gap[1]),
        tv_ab=tv(a, b),
        nll_a=-float(a[y]),
        nll_b=-float(b[y]),
    )
    result = []
    for m in budgets:
        rng = np.random.default_rng(
            [SEED, {"news": 1, "pg19": 2, "random": 3}[g], int(doc), n, m]
        )
        c = forward(ids, True, m, rng).double().log_softmax(-1)
        result.append(
            dict(
                **base,
                m=m,
                c=int(c.argmax()),
                tv_bc=tv(b, c),
                tv_ac=tv(a, c),
                nll_c=-float(c[y])
            )
        )
    return result


def run(name, n, count, workers, tag, extra=(), replay=None, start=0, only_news=False):
    import torch
    global pg_offsets
    if name in ("opt", "opt-125m"):
        raise ValueError("Use python -m opt125m.readout run for paired OPT inputs.")
    load(name)
    base = json.load(open("base.json"))
    pg_offsets = {d: a for g, d, a, _ in base if g == "pg19"}
    data = base if name == "gpt2" else list(make(name))
    if n == 256:
        data += list(news(name, count))
    if only_news:
        data = data[200 + start :]
    for g in sorted(set(z[0] for z in data)):
        z = next(z for z in data if z[0] == g)
        x = torch.tensor([z[-1][-n - 1 : -1]])
        a = forward(x, False)
        with torch.inference_mode():
            ref = net(x, use_cache=False).logits[0, -1]
        assert ref.argmax() == a.argmax() and float((ref - a).abs().max()) < 0.002
    timing = json.load(open(replay)) if replay else cpu(data[0][-1][-n - 1 : -1])
    grid = sorted(
        set(
            [shots(768, d) for d in (0.1, 0.03, 0.01)]
            + [timing["deadline"]]
            + list(extra)
        )
    )
    timing.update(model=name, n=n, grid=grid, workers=workers)
    print(timing, flush=True)
    Path(tag + ".json").write_text(json.dumps(timing))
    jobs = [(*z, n, grid) for z in data]
    with mp.get_context("fork").Pool(workers) as pool, open(tag + ".csv", "x") as f:
        for j, batch in enumerate(pool.imap(trial, jobs)):
            if j == 0:
                writer = csv.DictWriter(f, fieldnames=batch[0])
                writer.writeheader()
            writer.writerows(batch)
            f.flush()
            if j % 10 == 0:
                print(j + 1, time.ctime(), flush=True)


def engines(n, m, seconds):
    lo, hi = 0, n * m
    if waves(n, 12, m, hi) > seconds * 1e6:
        return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if waves(n, 12, m, mid) <= seconds * 1e6:
            hi = mid
        else:
            lo = mid
    return hi


def audit(logs):
    groups = defaultdict(dict)
    times = {}
    for log, info in logs:
        name, n = info["model"], info["n"]
        t = float(np.median(info["times"]))
        assert (
            abs(t * 1000 - info["ms"]) < 1e-8
            and cap(n, 12, 1000, 1, t) == info["deadline"]
        )
        assert times.setdefault((name, n), t) == t
        seen = set()
        with log.open(newline="") as f:
            for r in csv.DictReader(f):
                assert r["model"] == name and int(r["n"]) == n
                k = (name, n, r["group"])
                row = (r["doc"], int(r["m"]))
                assert row not in groups[k] and row[1] in info["grid"]
                groups[k][row] = r
                seen.add((k, row[0]))
                for x in ["tv_ab", "tv_ac", "tv_bc"]:
                    assert 0 <= float(r[x]) <= 1
                for x in ["nll_a", "nll_b", "nll_c", "gap"]:
                    assert math.isfinite(float(r[x])) and float(r[x]) >= 0
        for k, d in seen:
            assert all((d, m) in groups[k] for m in info["grid"])
    results = []
    for (name, n, g), r in groups.items():
        docs = list(dict.fromkeys(d for d, m in r))
        ms = sorted({m for d, m in r})
        for d in docs:
            assert (
                len(
                    {
                        tuple(
                            r[d, m][c]
                            for c in ["a", "b", "prefix", "target", "position", "gap"]
                        )
                        for m in ms
                    }
                )
                == 1
            )
        assert len({r[d, ms[0]]["prefix"] for d in docs}) == len(docs)
        t = times[name, n]
        for m in ms:
            rows = [r[d, m] for d in docs]

            def values(col):
                return np.array([float(x[col]) for x in rows])

            matched = values("b") == values("c")
            b = values("b")
            boot = (
                np.random.default_rng(784319)
                .choice(matched, (10000, len(rows)))
                .mean(1)
            )
            lo, hi = np.percentile(boot, [2.5, 97.5])
            order = np.argsort(values("gap"), kind="stable")
            half = len(order) // 2
            msq = waves(n, 12, m, 1000) / 1000
            out = dict(
                model=name,
                n=n,
                group=g,
                size=len(docs),
                m=m,
                deadline=m == cap(n, 12, 1000, 1, t),
                cpu_ms=t * 1000,
                projected_ms=msq,
                ratio=msq / (1000 * t),
                engines=engines(n, m, t),
                engines_10pct_reserved=engines(n, m, 0.9 * t),
                engines_50pct_reserved=engines(n, m, 0.5 * t),
                sample_ns_at_1000=t * 1e9 / waves(n, 12, m, 1000),
                remaining_ms=t * 1000 - msq,
                ab=(values("a") == b).mean(),
                bc=matched.mean(),
                lo=lo,
                hi=hi,
                ac=(values("a") == values("c")).mean(),
                low_gap=matched[order[:half]].mean(),
                high_gap=matched[order[half:]].mean(),
                median_gap=np.median(values("gap")),
                modal_share=max(Counter(b).values()) / len(rows),
            )
            for key in ["tv_ab", "tv_bc", "tv_ac", "nll_a", "nll_b", "nll_c"]:
                out[key] = values(key).mean()
            results.append(out)
    return results


TARGETS = (0.80, 0.85, 0.90, 0.95, 0.99)


def write_summary(results, output):
    output.mkdir(exist_ok=True)
    with (output / "projected_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    with (output / "thresholds.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "model",
                "length",
                "group",
                "target",
                "lowest_tested_m",
                "ratio",
                "engines_at_1us",
            ]
        )
        for k in sorted({(r["model"], r["n"], r["group"]) for r in results}):
            for a in TARGETS:
                first = next(
                    (
                        r
                        for r in results
                        if (r["model"], r["n"], r["group"]) == k and r["bc"] >= a
                    ),
                    None,
                )
                w.writerow(
                    [
                        *k,
                        a,
                        *(
                            [first["m"], first["ratio"], first["engines"]]
                            if first
                            else ["NA"] * 3
                        ),
                    ]
                )


def joint_feasibility(results, output, *, grid=None):
    """Require a single tested m to pass separately in every selected group."""
    index = {(r["group"], r["m"]): r for r in results}
    grid = ARCHIVED["grid"] if grid is None else grid
    groups = ("pg19", "news", "random")
    expected = {(g, m) for g in groups for m in grid}
    if set(index) != expected or len(results) != len(expected):
        raise ValueError("Incomplete or duplicated result grid")
    scopes = {g: (g,) for g in groups}
    scopes["both_real_text"] = ("pg19", "news")
    with (output / "joint_feasibility.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["target_pct", "scope", "status", "lowest_tested_m",
                         "min_agreement_pct", "modeled_ms", "cpu_ms"])
        for target in TARGETS:
            for label, selected in scopes.items():
                candidates = []
                for m in sorted(grid):
                    rows = [index[g, m] for g in selected]
                    agreement = min(r["bc"] for r in rows)
                    if agreement < target:
                        continue
                    fits = all(r["projected_ms"] <= r["cpu_ms"] for r in rows)
                    candidates.append((fits, m, agreement, rows[0]["projected_ms"]))
                limit = index[selected[0], grid[0]]["cpu_ms"]
                if not candidates:
                    values = ["miss", "", "", ""]
                else:
                    fits, m, rate, ms = next((r for r in candidates if r[0]), candidates[0])
                    values = ["fit" if fits else "late", m, round(100 * rate, 8), ms]
                writer.writerow([round(100 * target), label, *values, limit])


ARCHIVED = {
    "times": [
        1.3140087530000528,
        1.0388057519999165,
        0.9469482599999992,
        0.9955161929999576,
        0.8771390570000221,
        0.8944997450000756,
        0.9899073629999293,
        0.9302684760000375,
        0.9796989339999982,
    ],
    "deadline": 173886,
    "ms": 979.6989339999982,
    "model": "gpt2",
    "n": 256,
    "grid": [23918, 173886, 265752, 2391765],
    "workers": 7,
}


def prepare():
    sums = acquire(["gpt2"])
    assert (
        hashlib.sha256(sums.encode()).hexdigest()
        == "701504d94d0321354259f155b375cac3ce8e26556c43856833b97c54b43a7b1c"
    )
    data = list(make("gpt2"))
    assert len(data) == 200
    Path("base.json").write_text(json.dumps(data))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "replay", "fresh", "audit"])
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    if args.action == "audit":
        if not __debug__:
            raise RuntimeError("Run without -O so archive checks remain active")
        results = audit([(TRIALS / "projected_trials.csv", ARCHIVED)])
        if any(r["size"] != 100 for r in results):
            raise ValueError("Expected 100 prefixes per group")
        write_summary(results, RESULTS)
        joint_feasibility(results, RESULTS)
        print("Checked 1,200 projected trials. Wrote summaries in gpt2/results/.")
    else:
        use_workdir()
        if args.action == "prepare":
            prepare()
        else:
            if args.action == "replay":
                Path("common.json").write_text(json.dumps(ARCHIVED))
            run("gpt2", 256, 100, args.workers, args.action,
                replay="common.json" if args.action == "replay" else None)
