# OPT-125M · 256-token readout study

[Overview](../README.md) · [Inputs](inputs.py) · [Paired experiment](readout.py) · [Checks](test_readout.py) · [Calculator builder](report.py) · [GPT-2 protocol](../gpt2/README.md#protocol)

**Which tested budgets preserve the first-token decision on both books and news within OPT's CPU time?** This directory contains the code and validation steps for a second pretrained decoder. Full OPT-125M results are pending. The short check exercises the code without publishing estimates.

## Paired design

Keep the [pretrained OPT-125M checkpoint](https://huggingface.co/facebook/opt-125m/tree/27dcfa74d334bc871f3234de431e71c6eeba5dd6) fixed. For each prefix, compute two noiseless references and one noisy trajectory per reference and budget.

| Attention rule | Reference | With simulated readout | What the pair measures |
|---|---|---|---|
| Native OPT-125M | A | D | Preservation of the original model's decision |
| Projected scores | B | C | Preservation of the modified model's decision |

Compare A with B to measure the effect of changing the scores. Compare B with C to isolate the effect of readout on the modified decoder. A–C measures the combined change. A–D checks whether the native decoder responds differently at equal sample counts. Agreement measures whether the top token stays the same. NLL uses the observed next token, and total variation (TV) measures the change in the output distribution.

### Matched inputs

Use the [recorded GPT-2 input IDs and positions](../gpt2/trials/projected_trials.csv) to identify 300 targets. Each prefix contains 256 tokens, with no added special tokens.

| Input | Count | How the targets match |
|---|---:|---|
| PG-19 | 100 | One position per test book, near the midpoint |
| CNN/DailyMail 3.0.0 | 100 | Same independently selected test articles and character offsets |
| Random | 100 | Same seeded sequences, mapped by token piece into the OPT vocabulary |

The two tokenizers assign different numeric IDs to shared pieces. Preparation verifies the GPT-2 prefix digest and target, then checks every OPT prefix and target by token piece. Random sequences use the shared 50,257 pieces. The OPT output layer has 50,272 logits. Random inputs serve as a control for agreement. Their targets carry no linguistic meaning.

### Sampling and timing

Both models share the [score and readout implementation](../gpt2/readout.py), [native control](../gpt2/native_readout.py) and [sampling schedule](../gpt2/sampling.py). B uses a causal query–key dot product divided by the product of the projected Frobenius norms over the visible prefix. Scores use FP64 and values use FP32. C and D reconstruct signed hidden directions in two stages and restore the exact row norm at zero modeled cost. Each path reads all 256 rows of blocks 1–11 and one row of block 12, or 2,817 rows in total.

- The three fixed counts are 23,918, 265,752 and 2,391,765 samples per row per stage, from `ceil(36 ln(768) / δ²)` for δ in {0.1, 0.03, 0.01}.
- OPT gets its own CPU deadline. Time B on the first book (10146) with batch size one and one thread. Use the median of nine runs after three warmups. The timed step includes greedy selection and excludes data preparation and model loading.
- The fourth count is the largest integer that fits that median under 1,000 parallel engines, 1 μs per complete sample and zero other costs. A count equal to a fixed count is evaluated once. D uses the same counts as C and has no independent timing baseline.
- Compare B–C agreement with targets of 80%, 85%, 90%, 95% and 99%. The joint test requires a single count to qualify in each real-text group separately. Report the lowest qualifying count tested. Intermediate counts remain unobserved.
- Resample input IDs within each group 10,000 times for marginal 95% intervals. C and D start from the same seed for each input and count. Draws can diverge as hidden states change. The intervals condition on one noisy trajectory per path.

Only CPU inference is timed. The sampling schedule models hypothetical parallel hardware. Use the fixed counts for equal-budget comparisons across models and interpret each CPU-calibrated count on its own host.

## Reproduce

Run from the repository root on Linux with Python 3.12. The offline tests use temporary fixtures and NumPy. They check the budget grid, paired logs, output schemas and protection against overwriting a run.

```bash
python -m pip install -r requirements.txt
python -m unittest -v opt125m.test_readout
```

### Prepare and check with real weights

```bash
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.3 tokenizers==0.22.2 safetensors==0.8.0 pyarrow==25.0.1
python -m opt125m.readout prepare
python -m opt125m.readout check
```

Preparation downloads the OPT weights, tokenizers and corpora into the ignored `opt125m/work/` directory. It verifies the source files and all 300 inputs. The check compares native logits and top choices with a direct forward pass, then runs two inputs per group through A–D at every budget. Temporary trial files are removed automatically.

### Full run and offline audit

```bash
python -m opt125m.readout run --workers 7
python -m opt125m.readout audit
```

The full run measures a fresh CPU deadline, records both paths and runs the audit. With four distinct counts it creates 1,200 paired cases and 2,400 noisy trajectories. Reduce the worker count if memory is limited. Existing study outputs are protected. Once the trials are available, the audit can rebuild the tables and offline calculator using NumPy alone.

| Generated file under `opt125m/` | Contents |
|---|---|
| `trials/timing.json` | Nine CPU measurements, deadline, sample counts, checkpoint and input identifiers |
| `trials/projected_trials.csv` | Paired A, B and C predictions, losses and TV |
| `trials/native_trials.csv` | A and D at the same inputs and budgets |
| `results/projected_summary.csv` | Agreement, intervals, loss, TV and modeled sampling costs |
| `results/native_summary.csv` | A–D and B–C agreement and paired differences |
| `results/thresholds.csv` | Lowest count tested that reaches each target by group |
| `results/joint_feasibility.csv` | Agreement and deadline checks by group and across both text groups |
| `feasibility.html` | Offline calculator populated with the audited OPT observations |

To repeat inference at a recorded grid after preparation, run `python -m opt125m.readout replay --workers 7`. Replay reads the saved timing record and writes to a new directory under `opt125m/work/`. Floating-point differences can affect predictions and subsequent draws.
