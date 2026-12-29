"""Build an offline calculator from the audited OPT rows and the study layout."""

import json

from gpt2 import readout as r


def calculator(results, output):
    """Keep the hardware controls and scheduling code common across models."""
    index = {(x["m"], x["group"]): x for x in results}
    budgets = sorted({m for m, _ in index})
    groups = ("pg19", "news", "random")
    if (not budgets or len(index) != len(results)
            or set(index) != {(m, g) for m in budgets for g in groups}
            or any(x["model"] != "opt-125m" or x["size"] != 100 for x in results)):
        raise ValueError("Expected complete OPT observations")
    cpu, = {x["cpu_ms"] for x in results}
    observations = [
        dict(m=m, **{g: round(100 * index[m, g]["bc"]) for g in groups})
        for m in budgets
    ]
    template = (r.ROOT / "feasibility.html").read_text()
    # Replace whole study-specific blocks, including the numerical interpretation.
    def replace_block(page, start, stop, body):
        left = page.index(start)
        right = page.index(stop, left)
        return page[:left] + body + page[right:]

    page = replace_block(
        template, "<p>Change the agreement", "</p>",
        f"<p>Change the agreement target or sampling schedule. The observed agreement rates "
        f"stay fixed. The measured CPU median for B is {cpu:,.3f} ms."
    )
    page = replace_block(
        page, "<p>B applies", "</p>",
        "<p>B applies projected attention to pretrained OPT-125M. C adds two stages of "
        "readout at each block. Agreement measures how often C reproduces B's greedy "
        "choice. The native control D uses the same sample counts without a native deadline."
    )
    page = replace_block(
        page, "const observations =", "function sampling(",
        "const observations = " + json.dumps(observations, allow_nan=False) +
        ";\nconst cpu=" + json.dumps(cpu, allow_nan=False) + ";\n"
    )
    page = page.replace("GPT-2 Small", "OPT-125M").replace("Archived GPT-2", "OPT-125M")
    page = page.replace("calculate the four schedules", "calculate the schedules")
    if "GPT-2" in page:
        raise ValueError("Check study-specific labels in the calculator template")
    output.write_text(page)
