# Resource estimation reconciliation

**Zitian Ni · Proposed integration for manuscript v5 · 29 December 2026**

**Recommendation.** Use the pretrained GPT-2 Small and OPT-125M study to replace the readout experiment in draft 4.1, §11. Connect it to the frozen-checkpoint results in §8.2 through a shared score rule, and to §9 through a shared measure of native predictive quality. The timing calculation answers a narrower question about preserving the projected decoder.

References to §2 and §§8–12 follow joint draft 4.1. “Section 7” denotes Zitian Ni’s standalone readout study.

## 1. Which evidence belongs together?

| Source | What the record establishes | Treatment in v5 |
|---|---|---|
| §11 and Table 13, p. 22, with Appendix D, pp. 29–30 | The draft attributes the synthetic readout simulation to Z.N. The team checked its timing arithmetic. | Replace the study and its methods together. Count the readout study once. Retire the old counts, CPU calibration and weight-set bootstrap. |
| Phase 13, §3 and Table 1, also reported in §8.2, Table 7 | The same 32-article replay supplies the first three rows of Table 7. The Qwen and Gemma rows come from separate book experiments. | Refer to Table 7 once. Compare the common OPT-125M result across article sets. Keep the longer-context book results separate. |
| §9, Table 9, and §10, Tables 10–12 | The team evaluated sampling inside an attention head and priced particular access models. | Carry over the native-quality criteria. Keep the unit costs specific to each operation. |
| Phase 5 team brief and Phase 6 physical estimate | The brief records modeling choices and leaves the Zitian column blank. The physical estimate lists assumptions for review. | Treat these as design records. The documents alone cannot establish who originated each assumption or whether it has been independently verified. |

## 2. A common reference for the two experiments

The third output contract in §2 asks whether the returned token agrees with the original checkpoint. **A** denotes that native decoder. **B** uses the projected score rule of §8.2. **C** applies two-stage readout after each block of B. **D** applies the same readout to A as a control. We evaluate all four paths on the same prefixes within each checkpoint.

For a query at position $t$ and a visible key at $i\leq t$, B uses the Phase 13 rule for each head

$$
z_{ti}=\frac{q_t^\top k_i}{\lVert Q_{1:t}\rVert_F\,\lVert K_{1:t}\rVert_F}.
$$

Both studies compute the projected scores and normalization in FP64 and mix values in FP32. A uses native FP32 attention. A–B therefore includes the precision change. The visible-prefix denominator varies with position, so the global normalization in the Phase 5 brief does not establish a global $1/N$ bound for this rule.

### OPT-125M on news at 256 tokens

Both experiments evaluate **A–B before readout**. Each row reports the mean total variation (TV) between next-token distributions and the increase in negative log likelihood (NLL) on observed continuations.

| Evidence | Articles | Mean TV, A–B | Mean NLL of B minus A, nats |
|---|---:|---:|---:|
| Phase 13, Table 1, also in draft Table 7 | 32 | 0.90381 | +5.748 |
| Section 7, OPT-125M news | 100 | 0.90182 | +5.156 |

Both samples show substantial changes in the output distribution and increased loss after projection. The article sets differ, so we report the estimates separately. Table 7 has no corresponding GPT-2 row.

The interventions **after** projection differ. Phase 13 approximates projected softmax with polynomials. Section 7 keeps projected softmax and reconstructs intermediate hidden rows from samples. At the largest count, OPT on news had mean TV of 0.01303 between B and C and 0.90186 between A and C. This is the distinction in §2 between accurately reproducing a modified computation and recovering the original prediction.

### Applying the native-quality criteria from §9

Section 9 compares predictions with native inference using mean TV at most 0.05 and mean NLL increase at most 0.10 nat. We applied these thresholds **retrospectively** to the logged Section 7 results. For each model, source and budget, we averaged TV(A,C) and the difference NLL(C) − NLL(A) over the same 100 targets.

Across the 16 real-text settings (two checkpoints, two sources and four budgets), mean A–C TV ranged from 0.822 to 0.904 and mean NLL increased by 4.027 to 6.785 nats. All 16 exceeded both limits. As a control, at the largest count D met both limits on the sample means in all four checkpoint–source pairs. This comparison uses one draw per prefix and budget. It carries no simultaneous confidence guarantee or native timing claim.

Table 9 samples $K$ values inside each head at the final position using a cached native prefix. Section 7 takes $m$ samples per hidden row per stage during a full prefill. A row already combines all heads. The two budgets cannot be compared by dividing $m$ by $K$, and the per-head costs in §10 cannot be multiplied directly by the Section 7 sample count.

## 3. Proposed Table 13 and interpretation

**First-token agreement at the deadline and the largest tested budget.** The three agreement columns give matching greedy predictions per 100 prefixes in **books / news** order. Both models use the same PG-19 and CNN/DailyMail positions. The additional 100 random sequences serve as a separate control. The time ratio compares modeled sampling with measured CPU time for B.

| Checkpoint | Samples per row per stage | A–B | A–C | B–C | Sampling time / CPU time for B |
|---|---:|---:|---:|---:|---:|
| GPT-2 Small | 173,886 | 6 / 0 | 5 / 0 | 84 / 92 | 1.00× |
| GPT-2 Small | 2,391,765 | 6 / 0 | 5 / 0 | 98 / 98 | 13.75× |
| OPT-125M | 220,703 | 7 / 1 | 8 / 3 | 88 / 85 | 1.00× |
| OPT-125M | 2,391,765 | 7 / 1 | 7 / 1 | 93 / 97 | 10.84× |

The first row for each model uses the largest count within the deadline under the benchmark below. The two ratios rounded to 1.00 are slightly below one. The second row gives the largest tested count. The supplement should retain all four budgets, the per-source bootstrap intervals and the paired D results.

**Suggested text for §11**

> We first tested the end-to-end criterion of §2 using the frozen-checkpoint rule of §8.2. Across all tested budgets, the projected decoder with readout recovered at most eight of 100 native predictions in any real-text group. Most decisions had already changed before readout. On GPT-2 news, the two noiseless decoders disagreed on every prefix. At the largest budget, readout reproduced 98 projected choices and none of the native choices.
>
> The contrast with native readout helps locate this discrepancy. Applying the same simulated readout directly to native attention at the largest count preserved 95 of 100 GPT-2 decisions on each source and 99 and 98 OPT decisions on books and news, respectively. We have no native timing baseline for this control.
>
> We then held the projected rule fixed and asked how much sampling would preserve its predictions within its CPU time. We assumed 1,000 parallel engines, one microsecond per complete draw and zero additional overhead. A single count had to meet the target separately on books and news. The highest agreement attained on both sources within the deadline was 84% for GPT-2 and 85% for OPT. GPT-2 reached 95% on both sources only at the largest count, with a modeled sampling time of 13.75 times its CPU median. OPT reached at most 93% on books. These estimates concern the projected reference alone.

### What the timing model can establish

We measured CPU inference time for B alone. The optimistic benchmark allows 1,000 engines, 1 µs per complete draw and no extra overhead. Nine single-threaded runs on one book prefix after three warm-ups gave medians of 979.699 ms for GPT-2 and 1,243.455 ms for OPT. A speed comparison at equal native fidelity remains unresolved. No tested C setting reached even 80% agreement with A on real text, and D has no native CPU calibration.

The first 11 blocks return all 256 rows and the final block returns one. Two reconstruction stages give $J(m)=2m(11\times256+1)$ draws. For $P$ engines and duration $\tau$ per complete draw, the stages and blocks run in sequence.

$$
T(m)=2\tau\left(11\left\lceil\frac{256m}{P}\right\rceil+\left\lceil\frac{m}{P}\right\rceil\right)+T_{\rm extra}.
$$

At 90% B–C agreement on both sources, the only qualifying tested count for either checkpoint was 2,391,765. Its 13,475,204,010 draws divided by each CPU deadline give the necessary rates below. The engine and duration thresholds include partially filled batches. All three columns assume zero additional overhead.

| Checkpoint | Required rate, billion samples/s | Minimum engines at 1 µs | Maximum sample time at 1,000 engines |
|---|---:|---:|---:|
| GPT-2 Small | 13.75 | 13,755 | 72.70 ns |
| OPT-125M | 10.84 | 10,838 | 92.28 ns |

At 95% the GPT-2 row still applies. The OPT data supply no qualifying budget at that target. The grid cannot identify a minimum between tested counts.

**Suggested link in §12**

> The frozen-checkpoint comparisons in §8.2 and the layerwise readout study in §11 expose the same dependence on the reference. A polynomial approximation and a sampled reconstruction can each closely preserve the projected decoder even when projection has changed most native predictions. The resource requirements in §11 quantify the cost of preserving projected decisions under a specified sampling schedule. The cost of reproducing native decisions at the same fidelity remains open.

## 4. How the original checklist applies to Section 7

The item numbers refer to the 28 rows in §2 of the Phase 5 team brief. The groupings below identify where each assumption enters the **current** study. Circuit-level estimates remain separate from the empirical comparison.

| Items | Topic | Treatment in the joint manuscript |
|---|---|---|
| 1 | Source version | Keep Guo et al. v3 numbering and cite the two-stage reconstruction procedure separately. |
| 2 | Attention scale | Use the visible-prefix rule in §8.2 for B and C. Retain native scores in A and D. |
| 3–7 | Normalization constants | Derive the denominator from each head’s visible queries and keys. Omit the Phase 5 unit-row and weight assumptions from the pretrained study. |
| 8–9 | Error definitions | Distinguish circuit error, reconstruction tolerance and observed token agreement. Report TV and NLL against A. |
| 10–13 | Polynomial degrees and coefficients | Reference §8.2 for polynomial approximation. C evaluates projected softmax directly before sampling the block output. |
| 14–18 | Amplification, subroutine calls and ancillas | Section 7 simulates measurement outcomes. A compiled state-preparation schedule would be needed to infer these counts. |
| 19–22 | Data access, controls, rotations and T gates | Keep §10’s assumptions local to its access models. Section 7 assumes controlled preparation and access to exact row norms. |
| 23 | Tomography | The same budget formula serves different goals. Phase 5 sets a relative row tolerance. Section 7 tests three fixed counts and one deadline count. |
| 24 | Classical baseline | Compare B–C with the full CPU prefill of B. Exclude single-head operation counts from this time ratio. |
| 25–26 | LayerNorm, heads, output maps and biases | Retain the frozen checkpoints’ operations. Apply readout after the complete block. |
| 27 | Multilayer output | Start with an empty cache, reconstruct 2,817 rows, and propagate their errors through later blocks. |
| 28 | Speed model | Report the throughput required at a qualifying count. Keep logical T rates separate from completed draws per second. |

**Budget convention for item 23.** With $d=768$, the rule $m=\lceil36\ln(d)/\delta^2\rceil$ gives 23,918, 265,752 and 2,391,765 for $\delta=0.1,0.03,0.01$. Section 7 uses $m$ in **each** stage. The fourth count maximizes $m$ under the deadline. Phase 5 uses $\delta=0.1/\sqrt{768}$, which gives about 18.37 million under the same formula. This choice alone implies no token agreement rate. Confirm how both stages enter any proposed circuit total.

### Phase 6 and the scope of v5

Phase 6 assigns 1 µs to a surface-code cycle. The same duration in Section 7 covers state preparation, circuit execution, measurement and reset for a complete draw. The cycle assumption cannot establish this draw time. A factory supplies magic states, whereas an engine must execute the full sampling circuit.

**Proposed scope.** Report conditional break-even requirements in v5. Defer device runtimes and physical-qubit totals. A joint estimate would require a common circuit and agreement on the five Phase 6 choices covering error rates and cycle units, layout and routing, scheduled T-depth, distillation capacity, and parallel execution of copies.

## 5. Integration and verification

- [ ] Update §11, the data statement on p. 24 and the readout method in Appendix D on pp. 29–30 together. Describe resampling by document within each group and the fixed noise draws. Retain the distinction between available records and independent replication.
- [ ] In §12, link the A–B result to §8.2 and the A–C result to §9. Label the threshold comparison as exploratory. Keep the B–C time ratio conditional on accepting the projected reference.
- [ ] Ask a second author to regenerate the summaries and record the revision checked. A fresh inference run and new CPU timing measurements are separate checks.

**Reproduction record.** The [GPT-2][gpt] and [OPT-125M][opt] offline audits regenerated eight CSV summaries byte for byte from the supplied records. For the §8.2 comparison, use the OPT news row of `projected_summary.csv` once, since A and B are fixed across budgets. For §9, use `tv_ac` and `nll_c - nll_a` in that file and `tv_ad` and `nll_d - nll_a` in `native_summary.csv`. Exclude random targets. The joint draft supplies the earlier results through §8.2 and Appendix D.

Run these checks in a clean copy of the [readout revision][study] with its dependencies installed.

```bash
python -m gpt2.readout audit
python -m gpt2.native_readout audit
python -m opt125m.readout audit
git diff --exit-code -- gpt2/results opt125m/results
```

[study]: https://github.com/nzt1005/quantum-transformer-resource-estimation_v2/tree/530547f9f37a0f720d471bebe1b7e3202070ee38
[gpt]: https://github.com/nzt1005/quantum-transformer-resource-estimation_v2/tree/530547f9f37a0f720d471bebe1b7e3202070ee38/gpt2
[opt]: https://github.com/nzt1005/quantum-transformer-resource-estimation_v2/tree/530547f9f37a0f720d471bebe1b7e3202070ee38/opt125m
