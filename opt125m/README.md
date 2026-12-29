# OPT-125M · 256-token readout study

[Overview](../README.md) · [Inputs](inputs.py) · [Paired experiment](readout.py) · [Checks](test_readout.py) · [Calculator builder](report.py) · [GPT-2 protocol](../gpt2/README.md#protocol)

[Trial logs](trials/) · [CPU timings](trials/timing.json) · [Result tables](results/) · [Offline calculator](feasibility.html) · [Reproduce](#reproduce)

**Can layerwise readout preserve 95% of projected first-token decisions on both books and news within the CPU deadline?** No tested budget reached 95% on books. The largest on-time budget preserved 88 of 100 book decisions and 85 of 100 news decisions. The largest tested budget preserved 93 and 97, respectively, at 10.84 times the CPU median in the sampling model.

## First-token agreement

Each cell in the last three columns gives **projected / native** matches out of 100. The projected comparison pairs the modified decoder B with its noisy version C. The native control pairs the original OPT decoder A with its noisy version D. Sampling time uses 1,000 engines at 1 μs per complete sample with zero other costs. Only B has a measured CPU deadline.

| Samples per row per stage | Sampling (ms) | Time / CPU | PG-19 | CNN/DailyMail | Random |
|---:|---:|---:|---:|---:|---:|
| 23,918 | 134.776 | 0.10839× | 51 / 80 | 60 / 73 | 44 / 36 |
| 220,703 | 1,243.442 | 0.99999× | 88 / 89 | 85 / 90 | 83 / 78 |
| 265,752 | 1,497.258 | 1.20411× | 80 / 92 | 92 / 91 | 84 / 83 |
| 2,391,765 | 13,475.208 | 10.83691× | 93 / 99 | 97 / 98 | 97 / 92 |

The median of [nine CPU measurements](trials/timing.json) on one book prefix was 1,243.455 ms. The 220,703-sample setting leaves about 13.35 μs for all other work. The deadline comparison is sensitive to the reference timing and overhead assumptions.

**Why did book agreement fall from 88 to 80?** At 265,752 samples, 13 previously matching books lost their match and five gained one. Mean B–C total variation fell from 0.04746 to 0.04228. The two budgets use separate noise draws. This observation alone cannot establish a decline in expected agreement. See the [per-input log](trials/projected_trials.csv) and [projected estimates](results/projected_summary.csv).

**Which prediction is preserved?** Before readout, A and B agreed on seven books and one news article. At the largest budget, C reproduced seven native book predictions and one native news prediction. D preserved 99 and 98 native predictions at that count. These comparisons measure fidelity to different references. See the [native trials](trials/native_trials.csv) and [paired intervals](results/native_summary.csv).

## Joint feasibility

A budget must reach the stated B–C agreement target separately on both real-text groups. The random control is reported separately. The table uses observed proportions and the lowest qualifying count among those tested.

| Target | Lowest tested count meeting both targets | Books / news | Sampling time / CPU | Outcome |
|---|---:|---:|---:|---|
| 80% | 220,703 | 88% / 85% | 0.99999× | Fit |
| 85% | 220,703 | 88% / 85% | 0.99999× | Fit |
| 90% | 2,391,765 | 93% / 97% | 10.84× | Late |
| 95% | — | — | — | Miss |
| 99% | — | — | — | Miss |

**Fit** satisfies both constraints. **Late** reaches the target only after the deadline. **Miss** means no tested count reached the target in both groups. Untested budgets remain open. For books, the marginal 95% bootstrap interval at the largest count was 88%–98%, which includes 95%.

[Thresholds by group](results/thresholds.csv) · [Joint outcomes](results/joint_feasibility.csv) · [Download the calculator](feasibility.html) and open it locally to vary engine count, sample time and reserved time.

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
python -m opt125m.readout audit
```

### Prepare and check with real weights

```bash
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.3 tokenizers==0.22.2 safetensors==0.8.0 pyarrow==25.0.1
python -m opt125m.readout prepare
python -m opt125m.readout check
```

Preparation downloads the OPT weights, tokenizers and corpora into the ignored `opt125m/work/` directory. It verifies the source files and all 300 inputs. The check compares native logits and top choices with a direct forward pass, then runs two inputs per group through A–D at every budget. Temporary trial files are removed automatically.

### Replay the recorded experiment

After preparation, run the following command to repeat inference on all 300 prefixes at the recorded budgets. It writes two logs, four summary tables and a calculator to a new directory under `opt125m/work/`.

```bash
python -m opt125m.readout replay --workers 7
```

Replay uses the original CPU measurements and the same per-input seeds. It tests reproducibility, leaving variation across seeds and machines unmeasured. Reduce the worker count if memory is limited. Floating-point differences can affect predictions and draws.

The offline audit above regenerates the summaries and calculator directly from the committed trials. The `run` command measures a new deadline and refuses to overwrite these outputs. For a fresh calibration, use a separate copy of the repository with the generated paths below absent.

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
