#!/usr/bin/env python3
"""Wrap the unchanged nonterminal kernel with a kernel-only terminal row prototype.

There is no generated model code. Exact anchors fail closed when the parent changes.
This avoids a second manually maintained copy of the nonterminal execution path.
"""

import argparse
from pathlib import Path


def generate(parent):
    source = parent.read_text()
    signature = "template <class Real, int W, int TerminalMode = 0, class Moment = Real, int Residency = 0>"
    start = source.index(signature)
    end = source.index("\n#endif", start)
    kernel = source[start:end]
    replacements = [
        ("typename std::common_type<Moment>::type", "Real"),
        ("std::is_same<Real, Moment>::value", "true"),
        (signature, "template <class Real, int W, bool SoA, bool Parallel = false>"),
        ("reverse_planned(", "reverse_terminal_rows("),
        (
            "const TerminalWeights<Real> *terminal = nullptr",
            "const TerminalRows<Real> *terminal = nullptr",
        ),
        (
            "    using V = LaneVector<Real, W>;",
            "    constexpr int TerminalMode = 2, Residency = 0;\n    using V = LaneVector<Real, W>;",
        ),
        (
            "        if constexpr (TerminalMode == 2)\n        {\n            if (block.terminal)\n            {",
            """        if constexpr (TerminalMode == 2)
        {
            if (block.terminal)
            {
                if (block.kind == ReversePlan::right_input)
                {
                    accumulate_terminal_singletons<Real,W>(*terminal, block.begin, block.end,
                                                           batch, grad);
                    continue;
                }
                if (block.kind == ReversePlan::left_input)
                {
                    if constexpr (Parallel)
                        accumulate_terminal_rows_parallel<Real,W,SoA>(*terminal, block.begin,
                                                                     block.end, batch, grad);
                    else
                        accumulate_terminal_rows<Real,W,SoA>(*terminal, block.begin, block.end,
                                                            batch, grad);
                    continue;
                }""",
        ),
    ]
    for before, after in replacements:
        if kernel.count(before) != 1:
            raise ValueError(f"Parent kernel anchor changed: {before!r}")
        kernel = kernel.replace(before, after)
    # Mode 1's flat cache does not exist in the row prototype. These references
    # are unreachable with TerminalMode=2 but still undergo C++ name lookup.
    if kernel.count("terminal->flat[i]") != 2:
        raise ValueError("Parent flat-cache branches changed")
    kernel = kernel.replace("terminal->flat[i]", "Real(0)")
    return (
        '#pragma once\n#include "terminal_rows.h"\n'
        '#ifdef MTP_OPT_LAB_GRAPH_VECTOR\nnamespace MLIPOptGraphCPU\n{\n' + kernel + '\n}\n#endif\n'
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parent",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "opt/mtp_graph_reverse_plan.h",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(generate(args.parent))
