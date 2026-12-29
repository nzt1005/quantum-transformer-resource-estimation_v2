"""Reconstruct matched 256-token inputs without downloading GPT-2 weights."""

import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from gpt2 import readout as r

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
REVISION = "27dcfa74d334bc871f3234de431e71c6eeba5dd6"
ASSETS_SHA256 = "7573f8d563772e99983c86794468df57cd1dfc3f6b3596b6ac6d19e2059b1ca5"
JOBS_SHA256 = "a41333a2f15cb65d382be64042af102c2f2c7da54c1eb2842bdaefc355421644"
N = 256
MODEL = "opt-125m"
VOCAB = 50272  # output dimension, including padded logits


def assets(download):
    """Check checkpoint, tokenizers and exact corpus files before use."""
    base = r.hf + f"facebook/opt-125m/resolve/{REVISION}/"
    parts = ("config.json", "merges.txt", "vocab.json", "tokenizer_config.json",
             "special_tokens_map.json", "pytorch_model.bin")
    urls = {"opt/" + name: base + name for name in parts}
    urls.update({
        "gpt2/tokenizer.json": r.hf + "openai-community/gpt2/resolve/main/tokenizer.json",
        "news.parquet": r.hf + "datasets/abisee/cnn_dailymail/resolve/main/3.0.0/test-00000-of-00001.parquet",
        "books": r.hf + "datasets/deepmind/pg19/resolve/main/data/test_files.txt",
    })

    def checksum(name):
        path = WORK / name
        if download and not path.exists():
            r.fetch((str(path), urls[name]))
        with path.open("rb") as f:
            return name + " " + hashlib.file_digest(f, "sha256").hexdigest()

    checksum("books")
    books = (WORK / "books").read_text().splitlines()
    if len(books) != 100 or len(set(books)) != 100:
        raise ValueError("Expected 100 different PG-19 test books")
    for b in books:
        if not Path(b).stem.isdigit() or b != f"test/{Path(b).stem}.txt":
            raise ValueError(f"Unexpected PG-19 filename {b}")
        urls[b] = "https://storage.googleapis.com/deepmind-gutenberg/" + b
    with ThreadPoolExecutor(6) as pool:
        manifest = "\n".join(sorted(pool.map(checksum, urls))) + "\n"
    if r.sha(manifest.encode()) != ASSETS_SHA256:
        raise ValueError("Source files changed. Check the OPT checkpoint and corpus versions.")
    if {p.name for p in (WORK / "opt").iterdir()} != set(parts):
        raise ValueError("Unexpected file in the OPT checkpoint directory")


def anchors():
    """Preserve source order, article IDs and character positions across models."""
    rows = {}
    with (r.TRIALS / "projected_trials.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["group"], row["doc"]
            value = int(row["position"]), row["prefix"], int(row["target"])
            if row["model"] != "gpt2" or int(row["n"]) != N or rows.setdefault(key, value) != value:
                raise ValueError(f"Inconsistent GPT-2 reference at {key}")
    if len(rows) != 300 or any(sum(k[0] == g for k in rows) != 100
                               for g in ("pg19", "news", "random")):
        raise ValueError("Expected 100 anchors in each input group")
    return rows


def window(tokenizer, text, offset):
    encoded = tokenizer.encode(text, add_special_tokens=False)
    for j, (a, b) in enumerate(encoded.offsets):
        if a == offset and b > a and j >= N:
            return encoded.ids[j - N:j + 1]
    raise ValueError(f"No aligned target at character {offset}")


def make_jobs():
    import numpy as np
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    gpt = Tokenizer.from_file(str(WORK / "gpt2/tokenizer.json"))
    opt = AutoTokenizer.from_pretrained(
        WORK / "opt", use_fast=True, local_files_only=True
    ).backend_tokenizer
    # The two byte-level BPE vocabularies assign different IDs to the same pieces.
    translate = [opt.token_to_id(gpt.id_to_token(i)) for i in range(gpt.get_vocab_size())]
    if None in translate or len(set(translate)) != 50257:
        raise ValueError("Incomplete shared byte-level vocabulary")
    news = pq.read_table(WORK / "news.parquet", columns=["article"])["article"]
    for (group, doc), (position, prefix, target) in anchors().items():
        if group == "random":
            rng = np.random.default_rng([r.SEED, 1, int(doc)])
            src = rng.integers(0, len(translate), 1025).tolist()[-N - 1:]
            seq = [translate[i] for i in src]
        else:
            if group == "news":
                text = news[int(doc)].as_py()
                start = 0
            else:
                text = (WORK / "test" / (doc + ".txt")).read_text()
                mid = len(text) // 2
                start = max(0, mid - 16384)
                text = text[start:mid + 8192]
            src = window(gpt, text, position - start)
            seq = window(opt, text, position - start)
        if r.digest(src[:-1]) != prefix or src[-1] != target:
            raise ValueError(f"GPT-2 anchor mismatch at {group}/{doc}")
        if seq != [translate[i] for i in src]:
            raise ValueError(f"Different token pieces at {group}/{doc}")
        yield group, doc, position, seq


def prepare():
    WORK.mkdir(exist_ok=True)
    assets(download=True)
    payload = json.dumps(list(make_jobs())).encode()
    if r.sha(payload) != JOBS_SHA256:
        raise ValueError("Prepared OPT inputs changed")
    (WORK / "inputs.json").write_bytes(payload)
    print("Verified 100 books, 100 news articles and 100 random controls.")


def load_jobs():
    assets(download=False)
    payload = (WORK / "inputs.json").read_bytes()
    if r.sha(payload) != JOBS_SHA256:
        raise ValueError("Unexpected OPT input data. Run prepare again.")
    return json.loads(payload)
