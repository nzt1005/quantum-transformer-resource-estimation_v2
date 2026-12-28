# GPT-2 Small readout pilot

This experiment uses frozen pretrained weights throughout. It supplements the historical synthetic study at commit 5369c2c. Keep the original Table 13 separate.

## Design

- A is native GPT-2 Small. B divides each causal attention dot product by the product of the Q and K Frobenius norms on that head's visible prefix, in place of the usual square root of the head dimension. This is a projected-score variant in the spirit of the team's Phase 13 comparison.
- C applies the same B computation with ideal two-stage readout after each residual block. All 128 rows are reconstructed in blocks 1–11 and only the final row in block 12, before final layer normalization. Each incoming row norm is assumed known exactly and restored for free. One noisy draw per input and budget. The state preparation and quantum computation are not simulated at the circuit level.
- Real inputs are 100 distinct 128-token prefixes of long questions from the [MMLU test split](https://huggingface.co/datasets/cais/mmlu), without answer choices. Random inputs are 100 independent uniform vocabulary sequences of length 128 including special IDs. No training or answer grading. [Guo et al.](https://arxiv.org/pdf/2402.16714) use these two input types for matrix norm studies in Fig. 2 and Fig. S2. This pilot measures prediction fidelity with its own selection and sampling rules.
- The CPU reference is a projected B forward pass with argmax, batch one, FP32, one thread, AMD EPYC 9V74, first real prefix, three warmups and nine repeats. The median is 377.352415 ms. Model loading and tokenization are excluded. Native top-1 matched Hugging Face eager inference on six checks.
- Time estimates count only sampling waves on 1,000 parallel engines at 1 microsecond per complete sample with zero other overhead. They are illustrative projections. Quantities below are counts out of 100 and mean next-token TV. B–C isolates readout. A–B measures the scaling change. A–C combines both.

| Input | m per stage per row | ms | CPU multiple | A–B matches | B–C matches | A–C matches | TV A–B | TV B–C | TV A–C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mmlu | 23918 | 67.412 | 0.179 | 8 | 40 | 1 | 0.85762 | 0.33183 | 0.88591 |
| mmlu | 133906 | 377.348 | 1.000 | 8 | 74 | 6 | 0.85762 | 0.10482 | 0.85825 |
| mmlu | 265752 | 748.906 | 1.985 | 8 | 86 | 7 | 0.85762 | 0.06725 | 0.86038 |
| mmlu | 2391765 | 6739.996 | 17.861 | 8 | 96 | 8 | 0.85762 | 0.01898 | 0.85745 |
| random | 23918 | 67.412 | 0.179 | 1 | 20 | 2 | 0.86757 | 0.41639 | 0.85438 |
| random | 133906 | 377.348 | 1.000 | 1 | 72 | 1 | 0.86757 | 0.15856 | 0.86584 |
| random | 265752 | 748.906 | 1.985 | 1 | 79 | 0 | 0.86757 | 0.10095 | 0.86716 |
| random | 2391765 | 6739.996 | 17.861 | 1 | 95 | 1 | 0.86757 | 0.02995 | 0.86752 |

## Interpretation

At the measured deadline, C retained 74 of 100 projected choices on MMLU and 72 of 100 on random tokens. Only the largest tested budget reached 95 observed matches in both groups. The minimum remains unknown. In particular, on MMLU that budget preserved 96 projected choices but only 8 native choices. The large A–B difference precedes sampling. Fidelity to B alone cannot establish preservation of native language behavior.

## Reproduction

Use the installation instructions in [gpt2_readout.py](gpt2_readout.py). The script checks SHA-256 for the checkpoint, tokenizer, configuration and test split. Run on Linux in a new output directory.

```bash
python gpt2_readout.py --workers 5 --count 100 --replay-ms 377.352415
```

Omit the replay flag to choose the deadline budget on a new CPU. Check [gpt2_trials.csv](gpt2_trials.csv) for the archived token IDs, MMLU row indices, logit gaps and distances. Each group has 100 inputs repeated across four budgets. Differences between groups are descriptive. No minimum budget or universal hardware bound is inferred.

## Archived run metadata

```json
{
  "seconds": [
    0.3911389730001247,
    0.3666029389999039,
    0.3770665239999289,
    0.3914830940000229,
    0.3657100039999932,
    0.3773524149999048,
    0.4391369349998513,
    0.3777047000000948,
    0.37233888900004786
  ],
  "median": 0.3773524149999048,
  "deadline": 133906,
  "checks": [
    0.00011444091796875,
    6.103515625e-05,
    0.00018310546875,
    6.103515625e-05,
    0.0001220703125,
    6.866455078125e-05
  ],
  "budgets": [
    23918,
    133906,
    265752,
    2391765
  ],
  "cpu": "Linux-6.18.64-x86_64-with-glibc2.41",
  "python": "3.12.16",
  "seed": 20261227,
  "packages": {
    "numpy": "2.3.5",
    "torch": "2.16.0+cpu",
    "transformers": "4.57.3",
    "pyarrow": "25.0.1",
    "tokenizers": "0.22.2",
    "safetensors": "0.8.0",
    "scipy": "1.17.0"
  }
}
```
