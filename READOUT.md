# GPT-2 Small · 256-token readout study

At the 979.699 ms CPU deadline, readout preserved 92 of 100 projected news predictions, 84 book predictions and 64 random predictions. In news, native and projected choices already differed on every input before adding readout. Thus 92% measures fidelity to the modified model, not native accuracy. Neither projected setting within the deadline met the 95% target in any group.

All groups use the same checkpoint and the same four sampling schedules. A uses native FP32 attention, B uses the projected score rule, C adds readout to B, and D adds the same readout protocol to A. Each target is a single next token.

| Input | m | ms | B–C matches | 95% interval | TV B–C | A–B matches | A–C matches |
|---|---:|---:|---:|---:|---:|---:|---:|
| pg19 | 23,918 | 134.776 | 48/100 | 38.0%–58.0% | 0.32016 | 6/100 | 2/100 |
| pg19 | 173,886 | 979.678 | 84/100 | 77.0%–91.0% | 0.08283 | 6/100 | 5/100 |
| pg19 | 265,752 | 1497.258 | 89/100 | 82.0%–95.0% | 0.06168 | 6/100 | 7/100 |
| pg19 | 2,391,765 | 13475.208 | 98/100 | 95.0%–100.0% | 0.01729 | 6/100 | 5/100 |
| random | 23,918 | 134.776 | 33/100 | 24.0%–43.0% | 0.41382 | 0/100 | 0/100 |
| random | 173,886 | 979.678 | 64/100 | 54.0%–73.0% | 0.13097 | 0/100 | 0/100 |
| random | 265,752 | 1497.258 | 73/100 | 64.0%–82.0% | 0.09941 | 0/100 | 1/100 |
| random | 2,391,765 | 13475.208 | 94/100 | 89.0%–98.0% | 0.02834 | 0/100 | 0/100 |
| news | 23,918 | 134.776 | 54/100 | 44.0%–64.0% | 0.32941 | 0/100 | 1/100 |
| news | 173,886 | 979.678 | 92/100 | 86.0%–97.0% | 0.08946 | 0/100 | 0/100 |
| news | 265,752 | 1497.258 | 92/100 | 86.0%–97.0% | 0.06548 | 0/100 | 0/100 |
| news | 2,391,765 | 13475.208 | 98/100 | 95.0%–100.0% | 0.01890 | 0/100 | 0/100 |

[Joint feasibility under a CPU deadline](#joint-feasibility-under-a-cpu-deadline) compares the agreement and time constraints at five targets.

## Native attention control D

At each sample count, compare A with D and B with C on the same prompts. Positive differences favor native attention. Each count is out of 100. The difference is in percentage points with a paired 95% percentile interval. TV compares each noisy output distribution with its own noiseless reference.

| Input | m | A–D | B–C | AD minus BC [95% interval] | TV A–D | TV B–C |
|---|---:|---:|---:|---:|---:|---:|
| Books | 23,918 | 55 | 48 | +7 [-6, 20] | 0.3737 | 0.3202 |
| Books | 173,886 | 90 | 84 | +6 [-4, 16] | 0.0945 | 0.0828 |
| Books | 265,752 | 85 | 89 | -4 [-14, 6] | 0.0764 | 0.0617 |
| Books | 2,391,765 | 95 | 98 | -3 [-8, 2] | 0.0229 | 0.0173 |
| News | 23,918 | 60 | 54 | +6 [-7, 19] | 0.3649 | 0.3294 |
| News | 173,886 | 82 | 92 | -10 [-19, -1] | 0.0881 | 0.0895 |
| News | 265,752 | 90 | 92 | -2 [-10, 6] | 0.0659 | 0.0655 |
| News | 2,391,765 | 95 | 98 | -3 [-8, 2] | 0.0225 | 0.0189 |
| Random | 23,918 | 25 | 33 | -8 [-21, 5] | 0.3201 | 0.4138 |
| Random | 173,886 | 75 | 64 | +11 [-1, 23] | 0.1195 | 0.1310 |
| Random | 265,752 | 82 | 73 | +9 [-2, 20] | 0.0931 | 0.0994 |
| Random | 2,391,765 | 90 | 94 | -4 [-11, 3] | 0.0303 | 0.0283 |

At m = 173,886, the A–D minus B–C gap was +6 points for books, −10 for news, and +11 for random inputs. Only the news comparison at this setting excluded zero among 12 marginal agreement intervals. Treat it as exploratory. At the largest budget, both real-text groups had 95 native and 98 projected matches with a paired difference interval of [−8, 2] points. This does not establish a consistent advantage for either score rule, or equivalence.

On books, native TV exceeded projected TV at every budget, including two settings with higher native agreement. Top-1 agreement and distributional error answer different questions. At m = 173,886, D had mean NLLs of 5.084 for books and 3.859 for news, compared with 9.570 and 10.288 for C. The noiseless native choices and losses matched the archive on all inputs.

The deadline is calibrated on B. The comparison for D holds sample counts fixed and makes no assumption about the cost of preparing native attention states. Each D trajectory uses the same seed rule as C. State-dependent draws can differ. We resample paired input IDs 10,000 times within each group (seed 784319). Intervals are marginal and do not measure repeated noise draws on fixed inputs.

[Trial log](native_trials.csv) · [Paired estimates](native_summary.csv) · [Code](native_readout.py)

## Projected readout at the CPU deadline

| Input | Low gap B–C | High gap B–C | TV A–B | NLL A | NLL B | NLL C |
|---|---:|---:|---:|---:|---:|---:|
| pg19 | 68.0% | 100.0% | 0.8220 | 4.9984 | 9.5612 | 9.5699 |
| random | 40.0% | 88.0% | 0.8695 | 12.0057 | 17.9787 | 17.9035 |
| news | 88.0% | 96.0% | 0.8778 | 3.7970 | 10.2085 | 10.2877 |

Low and high refer to equal halves of the gap between the two largest B logits within each group. This diagnostic uses the exact reference after the fact.

## Sampling-only break-even

| m | CPU multiple | Engines at 1 μs | 10% time reserved | 50% time reserved | Max ns per sample at 1,000 engines |
|---:|---:|---:|---:|---:|---:|
| 23,918 | 0.1376 | 138 | 153 | 276 | 7269.09 |
| 173,886 | 1.0000 | 1000 | 1112 | 2001 | 1000.02 |
| 265,752 | 1.5283 | 1529 | 1699 | 3057 | 654.33 |
| 2,391,765 | 13.7544 | 13755 | 15283 | 27511 | 72.70 |

## Observed B–C agreement thresholds

Lowest **tested** m meeting the point threshold. A dash means no tested setting reached it. These are neither minimum requirements nor confidence guarantees.

| Input | 80% | 85% | 90% | 95% | 99% |
|---|---:|---:|---:|---:|---:|
| pg19 | 173886 | 265752 | 2391765 | 2391765 | — |
| random | 2391765 | 2391765 | 2391765 | — | — |
| news | 173886 | 173886 | 173886 | 2391765 | — |

## Joint feasibility under a CPU deadline

Given a target agreement with the projected decoder B, which tested sample counts meet it within B's CPU time? The unit of budget `m` is samples per hidden row per stage. We compare the measured CPU median with modeled sampling time for 1,000 engines, 1 μs per complete sample and zero other costs. Control D tests native fidelity at equal sample counts. It has no native timing baseline.

| Target | Books | News | Random | Both real-text groups at one budget |
|---|---|---|---|---|
| 80% | Fit | Fit | Late | Fit |
| 85% | Late | Fit | Late | Late |
| 90% | Late | Fit | Late | Late |
| 95% | Late | Late | Miss | Late |
| 99% | Miss | Miss | Miss | Miss |

**Fit** means at least one tested budget meets both constraints. **Late** means at least one budget reaches the agreement target, but every such budget exceeds the deadline. **Miss** means no tested budget reaches the agreement target, regardless of time. The last column requires the target in each real-text group separately, with the same budget. It is a descriptive check on the existing runs. No group averages are pooled.

The best on-time agreement in the weaker of the two real-text groups was 84% (84% books, 92% news). At 95%, the only qualifying tested budget for both groups was 2,391,765, giving 98% in each and taking 13.75 times the CPU median in the sampling model. This ratio applies to that setting. Intermediate budgets remain untested. At the same budget, C matched native A on 5 books and 0 news inputs out of 100 each.

After `python readout.py audit`, run this check from the repository root. It reports the lowest qualifying tested budget in parentheses for Fit and Late. Use the full timing columns to assess feasibility. The ratio rounded to 1.00 at 173,886 hides only 20.934 μs of remaining time.

```python
import csv

with open("summary.csv", newline="") as f:
    rows = {(r["group"], int(r["m"])): r for r in csv.DictReader(f)}
grid = sorted({m for group, m in rows})
groups = ("pg19", "news", "random")
assert len(grid) == 4 and len(rows) == 12

def status(groups, target):
    qualified = [m for m in grid
                 if all(float(rows[g, m]["bc"]) >= target for g in groups)]
    if not qualified:
        return "miss"
    for m in qualified:
        if all(float(rows[g, m]["projected_ms"]) <= float(rows[g, m]["cpu_ms"])
               for g in groups):
            return f"fit({m})"
    return f"late({qualified[0]})"

for pct in (80, 85, 90, 95, 99):
    print(pct, *(status([g], pct / 100) for g in groups),
          status(["pg19", "news"], pct / 100))
```

## Protocol

- Frozen GPT-2 Small. A uses native attention, B uses projected scores, C and D add two-stage readout to B and A respectively. B divides each head's query–key dot product by the product of the two projected Frobenius norms over the visible prefix. No extra temperature factor. As in [Phase 13](https://github.com/sane-wu-berkeley/quantum-transformer-qre/blob/285715c4e9ce54ca618e85104def25529e02c875/Phase13/replay.py), the score calculation and normalization use FP64, with FP32 value mixing. See also [Kerger's rollout protocol](https://github.com/PhillipKerger/quantum-transformer-qre/tree/ee49364/rollout_5090).
- PG-19 uses all 100 test books. For each, fix the space before an alphabetic word nearest the book midpoint and take the preceding 256 tokens. Each book supplies one target. These are fresh positions, different from Kerger's Qwen targets. The random control takes a 256-token suffix and next ID from each of 100 seeded uniform sequences. Its target is arbitrary. Do not interpret random NLL as language quality.
- CNN/DailyMail 3.0.0 test uses 100 independent articles. Exclude the 253 known document IDs from the cross-family anchors, Phases 11C, 11D, 12 validation and 15B manifests, plus identical article hashes. Shuffle with seed 20261227. Select one eligible word boundary after at least 256 tokens per article of at least 900 characters. The fixed sample is identified by doc, position and prefix digest in common.csv. Use these same 100 news targets for future comparisons.
- Simulate readout at each block output before the next block or final LayerNorm. Recover signed directions with the baseline two multinomial stages, restoring the exact pre-readout row norm for free. Read all positions in blocks 1–11 and only the last in block 12. Each prompt gets one seeded noisy path per score rule and budget. Each path recomputes subsequent hidden states. The simulation itself runs on a CPU.
- The reference is B, batch one, one thread, AMD EPYC 9V74, nine repeats of the first book prefix after three warmups. Timing includes greedy selection and excludes downloading, loading and tokenization. This is a research implementation with FP64 score calculations and validation checks. No optimized native inference benchmark is implied.
- Three fixed budgets use ceil(36 ln(768)/δ²) for δ = 0.1, 0.03 and 0.01. A fourth maximizes m within the CPU median. Sampling alone takes 2 × [11 × ceil(256m/P) + ceil(m/P)] waves, with P = 1,000 parallel engines and 1 μs per complete sample. Free access, no communication delay or other costs. Parallel-engine thresholds are discrete schedule estimates. The 10% and 50% reserves are sensitivity checks from the original baseline.
- TV is half the sum of absolute differences of normalized probabilities. NLL uses the actual next ID in nats. A–B measures the scaling intervention. B–C isolates simulated readout relative to B. A–C measures joint fidelity to A. Top-1 agreement is not ground-truth accuracy. The intervals resample documents within each group 10,000 times, with paired indices across budgets. They condition on the observed runs and do not address repeated noise draws or multiple comparisons.

## Reproduce

Use Linux, Python 3.12, and the repository root. Copy the repository to a fresh working directory before downloading public assets. Do not commit the cache.

```bash
python -m pip install -r requirements.txt
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.3 tokenizers==0.22.2 safetensors==0.8.0 pyarrow==25.0.1
python readout.py audit
python readout.py prepare
python readout.py replay
```

Audit regenerates summary.csv and thresholds.csv using the archived trials and raw timing constants embedded in the script. Prepare verifies the combined SHA-256 manifest before reconstructing inputs. Replay uses the archived budget and writes replay.csv. Use `python readout.py fresh` instead to measure a new CPU deadline and write fresh.csv. The run refuses to replace a trial file. Floating-point differences across builds can affect multinomial trajectories.

### Audit and replay D

Run these in the same environment. The audit joins all 1,200 archived rows on group, document and budget. It checks prefix digest, position, target, native top choice and native loss. The run uses the prepared checkpoint and inputs and eight worker processes as in the archived D run. Use a fresh filename for the replay. The audit regenerates native_summary.csv, so use a working copy to preserve the archived summary.

```bash
python native_readout.py audit
python readout.py prepare
python native_readout.py run --workers 8 --trials native_replay.csv
```

The full design contains 300 prefixes × 4 budgets × 2 noisy paths = 2,400 trajectories. A and B are deterministic references. Columns ad_only and bc_only count inputs where only the indicated path preserves its own reference. The native and projected paths also differ in score arithmetic precision as described above. Differences cannot by themselves establish an attention-entropy mechanism.
