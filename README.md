# First-token readout in quantum transformers

**Zitian Ni** · Resource estimation · GPT-2 Small

How many samples can a decoder afford within its CPU deadline, and how many does it need to reproduce a chosen fraction of its first-token decisions? This repository compares those requirements for a decoder that reconstructs hidden vectors after every block.

[Study and methods](gpt2/README.md) · [Feasibility table](gpt2/results/joint_feasibility.csv) · [Raw trials](gpt2/trials/) · [Offline calculator](gpt2/feasibility.html) · [Historical study](synthetic/README.md)

## Current results

The current study uses pretrained GPT-2 Small, 256-token prefixes and four sampling budgets. Each source contributes 100 inputs. For each input and budget we simulate readout under two score rules, giving 1,200 pairs of trials.

| Agreement with the projected decoder | PG-19 books | CNN/DailyMail news | Random tokens |
|---|---:|---:|---:|
| Largest budget within the CPU median · 173,886 samples | 84% | 92% | 64% |
| Largest tested budget · 2,391,765 samples | 98% | 98% | 94% |

**One budget for both real-text groups.** The highest observed on-time agreement in the weaker group was 84%. Only the largest tested budget reached 95% on both text sources. Its projected sampling time was 13.75 times the measured CPU median. Intermediate budgets remain untested.

**Reference model.** At the largest budget the same projected path matched native GPT-2 on just 5 of 100 books and 0 of 100 news articles. Direct readout under native attention preserved 95 decisions in each group at that sample count. Only the projected decoder has a measured CPU baseline.

The budget counts samples per hidden row per stage. The time model assumes 1,000 engines, 1 μs per complete sample and no other costs. The 979.699 ms deadline is the median of nine CPU runs on one book prefix. All quantum times are estimates.

## Find the evidence

| Question | Files |
|---|---|
| How do I reproduce the current study? | [Protocol and commands](gpt2/README.md#reproduce) · [Projected readout](gpt2/readout.py) · [Native control](gpt2/native_readout.py) · [News sampling](gpt2/news100.py) |
| Which inputs and predictions were paired? | [Projected trials](gpt2/trials/projected_trials.csv) · [Native trials](gpt2/trials/native_trials.csv) |
| What changed under native attention? | [Projected estimates](gpt2/results/projected_summary.csv) · [Paired differences](gpt2/results/native_summary.csv) |
| Which budgets meet both constraints? | [Agreement thresholds](gpt2/results/thresholds.csv) · [Agreement and latency](gpt2/results/joint_feasibility.csv) |
| What if the hardware assumptions change? | Download [feasibility.html](gpt2/feasibility.html) and open it locally. It works offline and holds the observed decisions fixed. |

## Check the archived results

Use Python 3.12 in a clean environment. Run from the repository root.

```bash
python -m pip install -r requirements.txt
python -m gpt2.readout audit
python -m gpt2.native_readout audit
```

These commands regenerate the four result tables from archived records without downloading weights or corpora. For a full inference replay, follow [the model setup](gpt2/README.md#replay-with-model-weights). Downloaded assets and new runs stay in the ignored `gpt2/work/` directory.

## Earlier synthetic study

The [synthetic decoder](synthetic/README.md) uses random weights and 128-token prompts for its paired experiment. Its inputs, manuscript and outputs remain at their original paths for reproducibility.

| Directory | Historical material |
|---|---|
| [synthetic/](synthetic/) | Benchmark, latency model, QROM analysis, validation and figure scripts. The GPT-2 code reuses the signed sampling and timing routines. |
| [data/](data/) | Synthetic inputs, CPU timings, pilot records and resource scenarios |
| [outputs/](outputs/) | Synthetic tables, figures and threshold calculations |
| [latex/](latex/) | Earlier manuscript section and figures |

The random-token group in the current study uses pretrained weights. Keep it separate from the earlier random-weight study. For the original flat file layout cited in the draft, see [the pinned experiment archive](https://github.com/nzt1005/quantum-transformer-resource-estimation_v2/tree/52c96e1).
