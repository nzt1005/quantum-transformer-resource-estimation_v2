"""Historical synthetic study (128 tokens): smallest tested budget meeting each first-token agreement target.

Run from the repository root with python -m synthetic.accuracy_budget
Uses observed agreement on 100 synthetic pairs, not a statistical guarantee.
"""
import csv
from pathlib import Path
from math import ceil

# Section 7.6: samples per row per stage -> observed top-1 agreement (%).
# These observations use synthetic weights. Keep the GPT-2 results separate.
AGREEMENT = {23918: 54, 65039: 76, 265752: 87, 2391765: 98}
TARGETS = [80, 85, 90, 95, 99]
CPU_MS = 183.30


def latency_ms(m):
    # Eq. (6): 12 layers, 128 tokens, 1,000 parallel engines.
    # Two stages at 1 microsecond each, no additional overhead.
    waves = 11 * ceil(128 * m / 1000) + ceil(m / 1000)
    return 2 * waves / 1000


def estimate(target):
    for m, agreement in sorted(AGREEMENT.items()):
        if agreement >= target:
            time = latency_ms(m)
            return [target, m, agreement, time, round(time / CPU_MS, 2),
                    "within deadline" if time <= CPU_MS else "over deadline"]
    return [target, None, None, None, None, "target not reached"]


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "outputs" / "accuracy_budget_results.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["target_pct", "min_tested_m", "observed_pct",
                         "modeled_ms", "ratio_to_cpu", "status"])
        for target in TARGETS:
            row = estimate(target)
            writer.writerow(row)
            print(*row)
