# Synthetic decoder · historical 128-token experiment

[Repository overview](../README.md) · [Current GPT-2 study](../gpt2/README.md) · [Data](../data/) · [Outputs](../outputs/) · [Original LaTeX files](../latex/)

This directory preserves the earlier random-weight decoder used for the original Table 13. Its 183.30 ms CPU baseline and 65,039-sample deadline apply only to that experiment. The paper and table numbers below refer to the original standalone write-up.

This package reproduces the working paper from archived inputs. It includes CPU timings and synthetic token IDs, idealized sampling simulations and conditional resource projections. No GPU, quantum processor, trained weights or external corpus is needed.

## Reproduce the reported analysis

Use Python 3.12 in a clean virtual environment. From the repository root, run

```sh
python -m pip install -r requirements.txt
python -m synthetic.validate
python -m synthetic.analysis
python -m synthetic.accuracy_budget
```

The first script checks the resource model, the last-row optimization and the earlier pilot. The second checks the 400 paired-experiment records, the four-thread CPU medians, both sides of the integer deadline, and the modal-token diagnostic. It regenerates the tables, paired bootstrap and figures in `outputs/`. The four agreement counts should be 54, 76, 87 and 98 out of 100. The finest budget gains 23 matches and loses one against the deadline budget. The bootstrap conditions on the four fixed weight sets.

The last command reproduces [the synthetic agreement thresholds](../outputs/accuracy_budget_results.csv). All data, output and LaTeX paths on this page are relative to the repository root. The current GPT-2 audit also reuses the reconstruction, wave-count and deadline functions in this directory.

## Map from the independent working paper to data

| Paper | Files | Interpretation |
|---|---|---|
| Table 1 | data/cpu_trials.csv, cpu_summary.csv, environment.json | Seconds, four threads, nine timed repetitions per shape. Filter H=12 for the main comparison. |
| Table 2 and Figure 1 | data/deadline_trials.csv, outputs/agreement.csv, outputs/agreement.pdf | Four budgets on each of 100 weight–prompt pairs. Each row in the input reports one noisy run. |
| Section 4 | outputs/paired_change.csv | Changes in percentage points from the 65,039 budget to 2,391,765. |
| Table 3 and Figure 2 | outputs/break_even.csv, outputs/rate.pdf | Per-stage per-row budget m. J counts both stages. Required rate is in samples per second. |
| Table 4 | data/qrom_extension.csv | Paired lookups for the sequence table alone at 125 bits. |
| Section 6.2 | outputs/diagnostics.csv | Reference modes computed separately within each weight set. |
| Appendix A | data/layer_inputs.csv, layer_queries.csv, host_tree.csv, resource_scenarios.csv | Conditional circuit and hardware proxies. The reported lookup comparison uses N=2048, H=12, c=1, controlled cost 1, state error and delta 0.01, and 16 factories. |
| Appendix B | data/readout_mc.csv, readout_extra.csv, quality_summary.csv | Separate exploratory pilot. Do not pool these rows with the paired experiment. |

The older crossover.csv and confidence.csv are auxiliary sensitivity calculations. In deadline_trials.csv, the identifiers seed and prompt index a pair. The gap is the difference between the two largest reference logits. err_inf is the largest absolute logit change. margin_cert is a sufficient test for an unchanged winner. A zero certificate does not imply disagreement.

## Regenerate simulations or change the machine

Work in a copy. Running the scripts below replaces data. To resimulate the 400 runs against the frozen CPU deadline, run `python -m synthetic.deadline` and then `python -m synthetic.analysis`. The simulation takes several minutes or longer and fixes BLAS to one thread. Small differences in numerical libraries can change discrete draws or winners. The script simulates histograms directly and never times an actual quantum circuit.

To reconstruct the earlier benchmark and sensitivity data, run `python -m synthetic.benchmark`, `python -m synthetic.more_trials`, `python -m synthetic.estimate`, `python -m synthetic.confidence`, then `python -m synthetic.validate` in that order. Retiming changes the deadline. Save the original file set first. For a new experiment, regenerate deadline_trials.csv and review the frozen-budget and modal-count assertions in analysis.py, graph ticks and manuscript text. Those checks deliberately protect the archived paper from silently mixing results from different machines.

## Historical manuscript section

Copy the three files in `latex/` to the same folder as the parent manuscript. Its preamble needs amsmath, amssymb, booktabs, graphicx and hyperref. Keep the existing progress input under the personal status heading. Include the complete contribution once at the desired top-level position.

~~~tex
\clearpage
\input{zitian_readout}
~~~

The section contains its own labels and a local list of eleven linked sources. It has no dependency on another contributor's text. Its tables cover CPU latency, paired agreement, break-even budgets and QROM cost. The two figure files reproduce outputs/agreement.pdf and outputs/rate.pdf. Copy refreshed plots with the same zitian_ prefix if you change the results. Tables and interpretations must also be updated when inputs change.

The synthetic decoder has width 768 and 12 heads at lengths 128, 512 and 2,048. Agreement in the paired experiment is evaluated at 128 tokens. The one-microsecond per-sample assumption is independent of the fault-tolerance sensitivity calculation. The latter is a conditional resource model.
