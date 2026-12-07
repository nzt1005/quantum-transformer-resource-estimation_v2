"""Analytic QROM T-count estimates for one sequence-matrix block encoding.

Source: Low, Kliuchnikov and Schaeffer, Quantum 8, 1375 (2024),
Table 2 (Select and SelSwap) and Sec. 3 (lookup/use/unlookup).
Run with Python 3.10+. Matplotlib is needed only for --plot.
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Table:
    name: str
    words: int
    bits: int

    @property
    def address_bits(self):
        return (self.words - 1).bit_length()


@dataclass(frozen=True)
class Lookup:
    block_size: int
    width: int
    pair_t_cost: int


def sequence_tables(context, dimension, angle_bits):
    """One table per binary-tree level, plus the real-valued sign lookup."""
    row_levels = (context - 1).bit_length()
    feature_levels = (dimension - 1).bit_length()
    padded_context = 1 << row_levels
    padded_dimension = 1 << feature_levels
    return [
        *[Table(f"row angle {level}", padded_context << level, angle_bits)
          for level in range(feature_levels)],
        *[Table(f"row-norm angle {level}", 1 << level, angle_bits)
          for level in range(row_levels)],
        Table("entry sign", padded_context * padded_dimension, 1),
    ]


def lookup_options(table):
    """Full Table 2 lookup width, including the address and word registers."""
    for exponent in range(table.address_bits + 1):
        block_size = 1 << exponent
        width = table.bits * block_size + 2 * table.address_bits
        if block_size == 1:
            forward_t_cost = 0 if table.words == 1 else 4 * table.words
        else:
            groups = (table.words + block_size - 1) // block_size
            forward_t_cost = 4 * groups + 8 * table.bits * block_size
        yield Lookup(block_size, width, 2 * forward_t_cost)


def sweep(tables, calls=1, other_t_cost=None):
    """Optimal envelope within the enumerated family under each feasible cap."""
    options_by_table = [list(lookup_options(table)) for table in tables]
    minimum_budget = max(options[0].width for options in options_by_table)
    budgets = sorted({option.width for options in options_by_table
                      for option in options if option.width >= minimum_budget})
    baseline = sum(options[0].pair_t_cost for options in options_by_table)
    previous_t = baseline + 1
    for budget in budgets:
        choices = [
            min((option for option in options if option.width <= budget),
                key=lambda option: (option.pair_t_cost, option.width))
            for options in options_by_table
        ]
        pair_t = sum(choice.pair_t_cost for choice in choices)
        if pair_t >= previous_t:
            continue
        previous_t = pair_t
        cumulative_t = calls * pair_t
        total_t = "" if other_t_cost is None else cumulative_t + other_t_cost
        share = cumulative_t / total_t if total_t else ""
        yield {
            "lookup_width_cap": budget,
            "select_only_t_cost_per_call": baseline,
            "peak_selected_lookup_width": max(choice.width for choice in choices),
            "lookup_t_cost_per_block_encoding": pair_t,
            "reduction_vs_select_only_pct": f"{100 * (1 - pair_t / baseline):.6f}",
            "block_encoding_calls_assumed": calls,
            "cumulative_lookup_t_cost": cumulative_t,
            "other_t_cost_assumed": "" if other_t_cost is None else other_t_cost,
            "modeled_total_t_cost": total_t,
            "lookup_fraction_of_modeled_t_cost": share,
            "selected_block_sizes": " | ".join(
                f"{table.name}={choice.block_size}"
                for table, choice in zip(tables, choices)
            ),
        }


def plot_frontier(rows, context, dimension, angle_bits, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import EngFormatter, FixedLocator, StrMethodFormatter

    fig, ax = plt.subplots(figsize=(7.7, 4.2), layout="constrained")
    widths = [row["peak_selected_lookup_width"] for row in rows]
    costs = [row["lookup_t_cost_per_block_encoding"] for row in rows]
    ax.axhline(rows[0]["select_only_t_cost_per_call"], color="#77838a",
               linewidth=1.2, linestyle="--", label="Select-only reference")
    ax.step(widths, costs, where="post", color="#115c79", linewidth=2,
            label="Best modeled cost at each budget")
    ax.scatter([widths[0], widths[-1]], [costs[0], costs[-1]],
               color="#115c79", zorder=3)
    for x, y, offset, align in [
        (widths[0], costs[0], (9, 8), "left"),
        (widths[-1], costs[-1], (-7, -14), "right"),
    ]:
        ax.annotate(f"{x:,} qubits · {y:,} T", (x, y), xytext=offset,
                    textcoords="offset points", ha=align)
    ax.set(xscale="log", yscale="log",
           xlabel="Peak logical qubits in the lookup circuit",
           ylabel="Modeled QROM T-count per block-encoding call")
    base = 1 << (widths[0] - 1).bit_length()
    ticks = []
    while base <= widths[-1] * 1.2:
        ticks.append(base)
        base *= 2
    if len(ticks) > 8:
        ticks = ticks[::2]
    if ticks:
        ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(EngFormatter())
    ax.margins(y=0.1)
    ax.grid(which="major", color="#dde6e9")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.93), frameon=False)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(
        f"Sequence matrix lookup cost under a qubit cap\n"
        f"{context:,} tokens · {dimension:,} features · {angle_bits} bits per angle",
        loc="left",
    )
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=positive_int, default=2048)
    parser.add_argument("--dimension", type=positive_int, default=768)
    parser.add_argument("--angle-bits", type=positive_int, default=125)
    parser.add_argument("--calls", type=positive_int, default=1)
    parser.add_argument("--other-t-cost", type=int,
                        help="Optional aggregate T-count estimate for all other operations.")
    parser.add_argument("--csv", type=Path, default=Path("qrom_budget_results.csv"))
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    if args.context == args.dimension == 1:
        parser.error("use at least two context positions or features")
    if args.other_t_cost is not None and args.other_t_cost < 0:
        parser.error("--other-t-cost must be nonnegative")

    tables = sequence_tables(args.context, args.dimension, args.angle_bits)
    rows = list(sweep(tables, args.calls, args.other_t_cost))
    with args.csv.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if args.plot:
        plot_frontier(rows, args.context, args.dimension, args.angle_bits, args.plot)


if __name__ == "__main__":
    main()
