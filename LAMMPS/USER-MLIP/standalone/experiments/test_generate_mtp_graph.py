#!/usr/bin/env python3
"""Check compact graph matching and generated forward/reverse kernels."""

import subprocess
import tempfile
import unittest
from pathlib import Path

from generate_mtp_graph import generate, groups_for

MODEL = """MTP
potential_tag = {"type":"MTP","model":"linear"}
alpha_moments_count = 8
alpha_index_basic_count = 2
alpha_index_times_count = 8
alpha_index_times = {{0,0,1,2}, {0,1,2,2}, {2,0,1,3}, {4,1,1,5},
                     {5,1,1,4}, {4,2,1,4}, {2,4,1,4}, {4,4,1,4}}
alpha_scalar_moments = 2
alpha_moment_mapping = {3, 4}
"""

DRIVER = r"""
#include <algorithm>
#include <cmath>
#include "kernel.h"
struct Input { int l1, l2, c, id; };
template <class Real, int W> int check() {
    Input in[] = {{0,0,1,2}, {0,1,2,2}, {2,0,1,3}, {4,1,1,5},
                  {5,1,1,4}, {4,2,1,4}, {2,4,1,4}, {4,4,1,4}};
    if (!MLIPOptGraphLab::matches(in, 8, 2, 8)) return 1;
    in[2].c++; if (MLIPOptGraphLab::matches(in, 8, 2, 8)) return 2; in[2].c--;
    if (MLIPOptGraphLab::matches(in, 7, 2, 8) ||
        MLIPOptGraphLab::matches(in, 8, 3, 8) ||
        MLIPOptGraphLab::matches(in, 8, 2, 9)) return 3;
    Real ref[8*W] = {}, got[8*W] = {}, adj[8*W], expected[8*W];
    for (int lane=0; lane<W; ++lane) {
        ref[lane] = got[lane] = Real(0.4 + 0.01*lane);
        ref[W+lane] = got[W+lane] = Real(-0.3 + 0.02*lane);
    }
    for (int i=0; i<8*W; ++i) adj[i] = expected[i] = Real(0.01*(i+1));
    for (const auto &r : in)
        for (int lane=0; lane<W; ++lane)
            ref[r.id*W+lane] += r.c * ref[r.l1*W+lane] * ref[r.l2*W+lane];
    MLIPOptGraphLab::forward_prefix<Real,W>(got);
    int first = MLIPOptGraphLab::prefix_groups == 0 ? 0 :
                MLIPOptGraphLab::prefix_groups == 1 ? 2 :
                MLIPOptGraphLab::prefix_groups == 2 ? 3 :
                MLIPOptGraphLab::prefix_groups == 3 ? 4 : 8;
    for (int i=first; i<8; ++i) {
        auto r=in[i];
        for (int lane=0; lane<W; ++lane)
            got[r.id*W+lane] += r.c * got[r.l1*W+lane] * got[r.l2*W+lane];
    }
    for (int i=0; i<8*W; ++i) if (got[i] != ref[i]) return 4;
    for (int i=7; i>=0; --i) {
        auto r=in[i];
        for (int lane=0; lane<W; ++lane)
            expected[r.l2*W+lane] += expected[r.id*W+lane] * r.c * ref[r.l1*W+lane];
        for (int lane=0; lane<W; ++lane)
            expected[r.l1*W+lane] += expected[r.id*W+lane] * r.c * ref[r.l2*W+lane];
    }
    MLIPOptGraphLab::reverse_suffix<Real,W>(got, adj);
    for (int i=7-MLIPOptGraphLab::reverse_terms; i>=0; --i) {
        auto r=in[i];
        for (int lane=0; lane<W; ++lane)
            adj[r.l2*W+lane] += adj[r.id*W+lane] * r.c * got[r.l1*W+lane];
        for (int lane=0; lane<W; ++lane)
            adj[r.l1*W+lane] += adj[r.id*W+lane] * r.c * got[r.l2*W+lane];
    }
    for (int i=0; i<8*W; ++i) if (adj[i] != expected[i]) return 5;
    return 0;
}
int main() { return check<double,2>() || check<double,4>() || check<float,8>(); }
"""


class GeneratedGraphTest(unittest.TestCase):
    def test_group_dependencies_and_self_reference(self):
        terms = [(0, 0, 1, 2), (2, 0, 1, 3), (4, 0, 1, 5), (5, 0, 1, 4), (4, 4, 1, 4)]
        self.assertEqual(
            groups_for(2, 6, terms),
            [(0, 1, 2, True), (1, 2, 3, True), (2, 3, 5, True), (3, 5, 4, False)],
        )

    def test_validation(self):
        for model in (
            MODEL.replace("alpha_moments_count = 8", "alpha_moments_count = 65537"),
            MODEL.replace("{0,0,1,2}", "{0,0,32768,2}"),
        ):
            with self.assertRaises(ValueError):
                generate(model, "test")
        for limit in (-1, 8193):
            with self.assertRaises(ValueError):
                generate(MODEL, "test", limit)

    def test_compiled_kernels_and_mismatch(self):
        for limit in (0, 3, 512):
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                (path / "kernel.h").write_text(generate(MODEL, "test", limit))
                (path / "main.cpp").write_text(DRIVER)
                subprocess.run(
                    [
                        "c++",
                        "-std=c++17",
                        "-O2",
                        "-ffp-contract=off",
                        "-DMTP_OPT_LAB_GRAPH_AOT",
                        "main.cpp",
                        "-o",
                        "check",
                    ],
                    cwd=path,
                    check=True,
                    capture_output=True,
                )
                subprocess.run([str(path / "check")], cwd=path, check=True)


if __name__ == "__main__":
    unittest.main()
