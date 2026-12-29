# First-token readout in quantum transformers

**Zitian Ni** · Quantum transformer resource estimation

[GPT-2 Small · results](gpt2/README.md) · [OPT-125M · results](opt125m/README.md) · [Resource estimation reconciliation](docs/Resource_Estimation_Reconciliation.md)

The two experiments use the same 300 prefixes and next-token targets, matched by token piece. Each model uses its own pretrained weights and CPU calibration. The joint test requires the same sample count to reach the agreement target on books and news separately. Agreement compares the projected decoder B with its noisy counterpart C.

| Checkpoint | CPU median | Largest on-time count | Books / news at that count | Joint 95% target |
|---|---:|---:|---:|---|
| [GPT-2 Small](gpt2/results/joint_feasibility.csv) | 979.699 ms | 173,886 | 84% / 92% | Reached at 13.75× CPU time |
| [OPT-125M](opt125m/results/joint_feasibility.csv) | 1,243.455 ms | 220,703 | 88% / 85% | Unreached at all tested counts |

Both studies use the same three fixed counts plus a separately calibrated deadline count. The time ratios compare modeled sampling time with each checkpoint's measured CPU median. No quantum device was timed. The paired native control A–D has no separate timing baseline.

## OPT-125M results

[Methods and data](opt125m/README.md) · [Results](opt125m/results/) · [Paired trials](opt125m/trials/) · [Hardware calculator](opt125m/feasibility.html)

At the largest tested count, projected readout preserved 93 of 100 book decisions and 97 of 100 news decisions. The setting took 10.84 times the CPU median in the sampling model. It was the only tested count to reach 90% on both groups. The 95% target remained unmet on books.

## GPT-2 Small results

[Methods and data](gpt2/README.md) · [Results](gpt2/results/) · [Paired trials](gpt2/trials/) · [Paper tables](paper/gpt2_results.tex) · [Hardware calculator](gpt2/feasibility.html)

**Can layerwise readout preserve 95% of first-token decisions on both books and news within the CPU time budget?** None of the four tested settings met both conditions. At the largest budget that fit, readout reproduced 84 of 100 decisions on books and 92 of 100 on news. The only tested setting that reached 95% in each group preserved 98 decisions in each and took **13.75 times the CPU median** in the sampling model.

![First-token agreement with the projected decoder across four sampling budgets. The largest on-time setting gives 84% on books, 92% on news and 64% on random inputs.](paper/agreement.svg)

### Which prediction is preserved?

Each of 300 prefixes contains 256 tokens. The three groups contain 100 PG-19 books, 100 CNN/DailyMail articles and 100 random sequences. The same pretrained weights are used throughout.

| Attention rule | Reference | With simulated readout | What the pair measures |
|---|---|---|---|
| Native GPT-2 | A | D | Preservation of the original model's decision |
| Projected scores | B | C | Preservation of the modified model's decision |

The chart compares **B and C**. Changing the score rule already changed the predicted token on 94 books and all 100 news inputs. At the largest budget, C matched A on only 5 books and no news inputs. Applying readout directly to native attention preserved 95 of 100 decisions in each text group. These comparisons measure agreement between predictions. The [native control](gpt2/results/native_summary.csv) has no separate CPU timing baseline.

### From an agreement target to a time budget

We test each sample count against both text groups separately. A count qualifies only if both reach the target. We then compare sampling time with the CPU median for B.

| Target | Smallest qualifying count tested | Books / news | Sampling time | Within CPU time? |
|---|---:|---:|---:|---|
| 80% | 173,886 | 84% / 92% | 979.678 ms | Yes |
| 85% | 265,752 | 89% / 92% | 1,497.258 ms | No |
| 90% | 2,391,765 | 98% / 98% | 13,475.208 ms | No |
| 95% | 2,391,765 | 98% / 98% | 13,475.208 ms | No |
| 99% | None | — | — | — |

The CPU median was **979.699 ms** across nine runs on a single book prefix. At 173,886 samples per row per stage, just **20.934 microseconds** remain for other work. Sampling times assume 1,000 parallel engines, one microsecond per complete sample and zero other costs. No quantum device was timed. Intermediate counts remain untested, so 13.75× describes one tested schedule. It does not bound the fastest possible implementation.

[Joint feasibility](gpt2/results/joint_feasibility.csv) · [Thresholds by group](gpt2/results/thresholds.csv) · [Timing and uncertainty](gpt2/results/projected_summary.csv)

## Reproduce the GPT-2 results

Run the following from the repository root with Python 3.12.

```bash
python -m pip install -r requirements.txt
python -m gpt2.readout audit
python -m gpt2.native_readout audit
```

The audits pair 1,200 input–budget combinations and regenerate four result tables from the trial logs. They run offline once dependencies are installed. For inference with model weights, see [replay instructions](gpt2/README.md#replay-with-model-weights).

| Task | File |
|---|---|
| Inspect row reconstruction and the integer schedule | [sampling.py](gpt2/sampling.py) |
| Check the projected baseline, sampling budgets and timing observations | [readout.py](gpt2/readout.py) |
| Reproduce native attention at the same sample counts | [native_readout.py](gpt2/native_readout.py) |
| Inspect news selection and exclusions | [news100.py](gpt2/news100.py) |
| Change the hardware assumptions at fixed observed agreement | Download [feasibility.html](gpt2/feasibility.html) and open it locally |
| Use the two manuscript tables | Include [gpt2_results.tex](paper/gpt2_results.tex) with the booktabs package |

## Reproduce the OPT-125M results

Follow the [OPT-125M instructions](opt125m/README.md#reproduce) to verify the input alignment and run the paired controls with pretrained weights. To test the timing logic and regenerate the four tables and calculator from the committed trial logs after installing NumPy, run the following from the repository root.

```bash
python -m unittest -v opt125m.test_readout
python -m opt125m.readout audit
```

[Reproduction archive](archive/)
