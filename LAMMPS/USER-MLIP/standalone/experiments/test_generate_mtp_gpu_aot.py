#!/usr/bin/env python3
"""Host checks for the generated topology and derivative schedule."""

import unittest

from generate_mtp_gpu_aot import (
    analyze_graph,
    basic_layout,
    generate,
    normalize_reverse_levels,
    schedule,
    test_fixture,
)


def deep_fixture():
    # Six levels, with long reductions concentrated at depths 5 and 6.
    rules = []
    previous = 0
    for level, terms in enumerate((3, 5, 2, 7, 257, 97), 1):
        output = level + 1
        rules += [(previous, 1, 1, output)] * terms
        previous = output
    return 2, 8, rules, [2, 5, 6, 7]


class GpuAotTests(unittest.TestCase):
    def test_radial_shape_is_independent_of_graph_topology(self):
        for n in (6, 7, 8, 12):
            with self.subTest(radial_size=n):
                code, report = generate(*test_fixture(), "fixture", radial_shape=(n, 2))
                self.assertTrue(report["radial_shape_supported"])
                self.assertEqual(report["radial_shape"], [n, 2])
                self.assertIn(f"constexpr int radial_size = {n};", code)

    def test_split_reverse_kernel_launches_cover_each_tile_once(self):
        rules = [(0, 1, 1, 3), (1, 2, 1, 4)]
        rules += [(3, 0, 1, 5)] * 4 + [(4, 2, 1, 6)]
        rules += [(5, 1, 1, 7)] * 5 + [(6, 2, 1, 8)]
        graph = (3, 9, rules, [7, 8])
        base, info = generate(*graph, "fixture")
        code, split = generate(*graph, "fixture", reverse_split_row_terms=2)
        for level in (2, 3):
            for index, suffix in enumerate(("short", "long")):
                kernel = f"reverse_level_{level}_{suffix}"
                self.assertEqual(split["reverse_split_tiles"][kernel], 1)
                body = code.split(f"void {kernel}(", 1)[1].split("\n}", 1)[0]
                self.assertIn(f"case 0: reverse_{level}_{index}(", body)
                self.assertEqual(code.count(f"{kernel}<<<"), 1)
        only_three, selected = generate(
            *graph, "fixture", reverse_split_row_terms=2, reverse_split_levels=[3]
        )
        self.assertIn("reverse_level_2<<<", only_three)
        self.assertEqual(
            set(selected["reverse_split_tiles"]), {"reverse_level_3_short", "reverse_level_3_long"}
        )
        self.assertIn("reverse_level_1<<<", code)
        self.assertEqual(
            info["mixed_workspace_bytes_per_center"], split["mixed_workspace_bytes_per_center"]
        )
        self.assertEqual(base, generate(*graph, "fixture", reverse_split_row_terms=1000)[0])

    def test_terminal_partial_preserves_rounding_and_duplicate_coefficients(self):
        graph = test_fixture()
        base = generate(*graph, "fixture", mixed_overlay=True)[1]
        code, result = generate(*graph, "fixture", mixed_overlay=True, fuse_terminal_energy=True)
        self.assertEqual(result["fused_scalar_entries"], 2)
        self.assertGreater(result["fused_terminal_tiles"], 0)
        self.assertIn("static_cast<MomentReal>(sum)", code)
        self.assertIn("tile_energy += c[4] * rounded;", code)
        self.assertIn("tile_energy += c[7] * rounded;", code)
        self.assertLessEqual(
            result["mixed_workspace_bytes_per_center"], base["mixed_workspace_bytes_per_center"]
        )

    def test_compact_fp64_fusion_covers_tile_partials_and_fallback(self):
        rules = [(0, 1, 1, dst) for dst in range(2, 66)]
        graph = (2, 66, rules, list(range(2, 66)), "fixture")
        for limit, expected in ((16, 6), (256, 4)):
            opts = dict(limit=limit, mixed_overlay=True, fuse_terminal_energy=True)
            base, full = generate(*graph, **opts)
            compact, info = generate(*graph, **opts, compact_fused_fp64=True)
            self.assertEqual(info["moment_workspace"], expected)
            self.assertEqual(
                info["mixed_moment_floats_per_center"], full["mixed_moment_floats_per_center"]
            )
            self.assertEqual(
                base.replace("int moment_workspace = 66;", f"int moment_workspace = {expected};"),
                compact,
            )
        # A tile per long row exhausts the mixed fusion overlay. Both precisions
        # must keep the full layout when the generator falls back.
        long_rows = [rule for rule in rules for _ in range(16)]
        _, fallback = generate(
            2,
            66,
            long_rows,
            list(range(2, 66)),
            "fixture",
            limit=16,
            fuse_terminal_energy=True,
            compact_fused_fp64=True,
        )
        self.assertFalse(fallback["compact_fused_fp64"])
        self.assertEqual(fallback["moment_workspace"], 66)
        with self.assertRaisesRegex(ValueError, "requires terminal energy fusion"):
            generate(*graph, compact_fused_fp64=True)

    def test_only_source_adjoints_on_second_reverse_level_are_shared(self):
        graph = (2, 6, [(0, 1, 1, 2), (0, 0, 1, 3), (2, 3, 1, 4), (4, 3, 1, 5)], [5])
        code, result = generate(*graph, "fixture", reverse_adjoint_cache=2)
        self.assertEqual(result["reused_adjoint_count"], 1)
        self.assertEqual(code.count("const double adj_4 ="), 1)
        self.assertEqual(code.count("(adj_4 * 1.0)"), 2)

    def test_cross_row_operands_are_shared_only_inside_selected_reverse_tile(self):
        # Destinations 0 and 1 both read m[2] on the first reverse level.
        graph = (3, 6, [(0, 2, 1, 3), (1, 2, 2, 4), (3, 4, 1, 5)], [5])
        plain, _ = generate(*graph, "fixture")
        code, report = generate(*graph, "fixture", reverse_reuse_level=1, mixed_overlay=True)
        self.assertNotIn("cached_2", plain)
        self.assertEqual(report["reused_operand_count"], 1)
        self.assertEqual(code.count("const MomentReal cached_2 ="), 1)
        self.assertEqual(code.count("* cached_2;"), 2)
        for level in (-1, 3, True):
            with self.assertRaises(ValueError):
                generate(*graph, "fixture", reverse_reuse_level=level)

    def test_force_radial_transpose_covers_full_and_partial_angular_tiles(self):
        code, _ = generate(
            *test_fixture(),
            "fixture",
            angular_rows=[(0, 1, 1, 0), (1, 1, 1, 0), (0, 0, 0, 2)],
            angular_grouped=True,
            force_radial_transpose=True,
        )
        self.assertIn("#define MTP_GPU_FORCE_RADIAL_TRANSPOSE 1", code)
        self.assertIn("val += a * vm[1 * blockDim.x];", code)
        self.assertIn("const double dm_1 = dm[1 * blockDim.x];", code)
        self.assertNotIn("= dm[1];", code)

    def test_readonly_parameter_generation_and_mutable_radial_rejection(self):
        for mode in ("const", "grid-constant"):
            code, report = generate(*test_fixture(), "fixture", parameter_mode=mode)
            self.assertEqual(report["parameter_mode"], mode)
            self.assertIn("#define MTP_GPU_AOT_PARAMETER const", code)
            if mode == "grid-constant":
                self.assertIn("__grid_constant__", code)
            with self.assertRaises(ValueError):
                generate(*test_fixture(), "fixture", parameter_mode=mode, basic_radial="shared")

    def test_basic_balancing_preserves_moment_groups(self):
        rows = [
            (mu, degree, 0, 0)
            for degree, count in enumerate((11, 2, 9, 3, 8, 1))
            for mu in range(count)
        ]
        for warps in (2, 4, 8):
            layout = basic_layout(rows, warps, True)
            indices = [i for group in layout for _, entries in group for i, _ in entries]
            self.assertEqual(sorted(indices), list(range(len(rows))))
            for group in layout:
                for angular, entries in group:
                    self.assertEqual(
                        entries, [(i, row[0]) for i, row in enumerate(rows) if row[1:] == angular]
                    )
        old = basic_layout(rows)
        balanced = basic_layout(rows, 4, True)
        peak = lambda layout: max(sum(len(entries) for _, entries in group) for group in layout)
        self.assertLess(peak(balanced), peak(old))
        for warps in (0, 3, 16, True):
            with self.assertRaises(ValueError):
                basic_layout(rows, warps)

    def test_grouped_force_and_large_basic_layout(self):
        rows = [(0, i, 0, 0) for i in range(300)]
        _, report = generate(
            300, 300, [], [0], "large", angular_rows=rows, basic_warps=8, basic_balance=True
        )
        self.assertTrue(report["basic_register_supported"])
        self.assertLessEqual(max(report["basic_slots_per_lane"]), 64)
        _, fallback = generate(300, 300, [], [0], "large", angular_rows=rows)
        self.assertFalse(fallback["basic_register_supported"])
        code, _ = generate(
            *test_fixture(),
            "fixture",
            angular_rows=[(0, 1, 1, 0), (1, 1, 1, 0), (0, 0, 0, 2)],
            angular_grouped=True,
        )
        self.assertIn("blockDim.y != 4 || begin != 0 || end < 3", code)
        self.assertIn("const double vm_0 = vm[0]", code)
        self.assertIn("angular_force_generic(adj", code)

    def test_reverse_length_order_preserves_each_row(self):
        import re

        old, before = generate(*test_fixture(), "fixture")
        new, after = generate(*test_fixture(), "fixture", reverse_row_order="length")
        # Whole independent rows may move; arithmetic within a row must not.
        pattern = r"double sum0 = 0.0;(.*?)a\[(\d+) \* n\] (?:\+?=)"
        self.assertEqual(
            sorted(re.findall(pattern, old, re.DOTALL)), sorted(re.findall(pattern, new, re.DOTALL))
        )
        self.assertEqual(
            before["mixed_workspace_bytes_per_center"], after["mixed_workspace_bytes_per_center"]
        )
        with self.assertRaises(ValueError):
            generate(*test_fixture(), "fixture", reverse_row_order="typo")

    def test_deep_graph_arbitrary_levels_and_derivatives(self):
        import re

        graph = deep_fixture()
        original, before = generate(*graph, "deep")
        code, after = generate(
            *graph,
            "deep",
            reverse_levels={
                "1": {"threads": 256},
                "5": {"threads": 64, "chunk": 32},
                "6": {"tile_terms": 16, "chunk": 64},
            },
        )
        self.assertEqual(after["levels"], 6)
        self.assertEqual(after["tiles"]["forward"], before["tiles"]["forward"])
        self.assertEqual(
            after["workspace_doubles_per_center"], before["workspace_doubles_per_center"]
        )
        self.assertIn("reverse_level_5<<<dim3((n + 63) / 64", code)
        self.assertIn("reverse_level_1<<<dim3((n + 255) / 256", code)
        self.assertEqual(
            re.findall(r"sum0 \+= ([^;]+);", original), re.findall(r"sum0 \+= ([^;]+);", code)
        )
        analysis = analyze_graph(*graph)
        self.assertEqual(analysis["layers"][4]["reverse"]["terms"], 514)
        self.assertEqual(analysis["layers"][4]["reverse"]["max_row_terms"], 257)
        self.assertEqual(analysis["layers"][4]["reverse"]["long_rows_over_128"], 2)

        basic, count, rules, mapping = graph
        _, reverse, used, _ = schedule(*graph)

        def values(x):
            m = list(x) + [0.0] * (count - basic)
            for left, right, c, dest in rules:
                m[dest] += c * m[left] * m[right]
            return m

        x = [0.2, -0.3]
        m = values(x)
        seeds = [float(i in mapping) for i in range(count)]
        adjoints = seeds.copy()
        for rows in reversed(reverse):
            for dest, entries in rows:
                adjoints[dest] += sum(
                    (adjoints[src] if src in used else seeds[src]) * c * m[other]
                    for src, other, c, _ in entries
                )
        for i in range(basic):
            plus, minus = x.copy(), x.copy()
            plus[i] += 1e-6
            minus[i] -= 1e-6
            derivative = (
                sum(values(plus)[s] for s in mapping) - sum(values(minus)[s] for s in mapping)
            ) / 2e-6
            self.assertAlmostEqual(adjoints[i], derivative, delta=abs(derivative) * 1e-8)

    def test_generic_level_validation_and_legacy_equivalence(self):
        old, _ = generate(*test_fixture(), "fixture", reverse_level2={"threads": 64})
        new, _ = generate(*test_fixture(), "fixture", reverse_levels={"2": {"threads": 64}})
        self.assertEqual(old, new)
        default = {"tile_terms": 256, "threads": 128, "accumulators": 1, "chunk": 0}
        for levels in (
            {"0": {}},
            {"-1": {}},
            {"01": {}},
            {"4": {}},
            {True: {}},
            {1.5: {}},
            {"2": None},
            {"2": {"typo": 1}},
            {2: {}, "2": {}},
            [],
        ):
            with self.subTest(levels=levels), self.assertRaises((TypeError, ValueError)):
                normalize_reverse_levels(levels, default, 3)
        with self.assertRaises(ValueError):
            generate(
                *test_fixture(),
                "fixture",
                reverse_levels={"2": {"threads": 64}},
                reverse_level2={"threads": 256},
            )
        analysis = analyze_graph(1, 1, [], [0])
        self.assertEqual(analysis["level_count"], 0)
        with self.assertRaises(ValueError):
            generate(1, 1, [], [0], "empty", reverse_levels={"1": {}})

    def test_compaction_and_derivatives(self):
        basic, count, rules, mapping = test_fixture()
        forward, reverse, used, active = schedule(basic, count, rules, mapping)
        self.assertEqual(active, 7)
        self.assertEqual(len(forward), 3)
        self.assertEqual(used, {0, 1, 3, 4, 5})
        entries = [entry for level in reverse for _, row in level for entry in row]
        self.assertEqual([entry[3] for entry in entries], list(range(2 * len(rules))))
        remap = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 7: 5, 9: 6}
        coefficients = [0.2, 0.3, -0.1, 0.0001, 1.0e-10, 0.17, -0.03]

        def energy(x):
            values = list(x) + [0.0] * (count - basic)
            for left, right, c, out in rules:
                values[out] += c * values[left] * values[right]
            return sum(c * values[m] for c, m in zip(coefficients, mapping))

        values = [0.2, -0.3, 0.1] + [0.0] * (active - basic)
        for level in forward:
            for destination, row in level:
                values[destination] += sum(
                    c * values[left] * values[right] for left, right, c in row
                )
        seeds = [0.0] * active
        for c, m in zip(coefficients, mapping):
            seeds[remap[m]] += c
        adjoints = seeds.copy()
        for level in reversed(reverse):
            for destination, row in level:
                adjoints[destination] += sum(
                    (adjoints[source] if source in used else seeds[source]) * c * values[other]
                    for source, other, c, _ in row
                )
        for index in range(basic):
            plus, minus = [0.2, -0.3, 0.1], [0.2, -0.3, 0.1]
            plus[index] += 1.0e-6
            minus[index] -= 1.0e-6
            finite_difference = (energy(plus) - energy(minus)) / 2.0e-6
            self.assertAlmostEqual(adjoints[index], finite_difference, places=7)

    def test_rejects_incompatible_level_dependencies(self):
        with self.assertRaises(ValueError):
            schedule(1, 3, [(0, 0, 1, 1), (1, 0, 1, 1)], [1])
        with self.assertRaises(ValueError):
            schedule(1, 3, [(2, 0, 1, 1)], [1])
        with self.assertRaises(ValueError):
            schedule(1, 3, [(0, 0, 1, 1)], [2])

    def test_tile_size_preserves_schedule(self):
        graph = test_fixture()
        small, a = generate(*graph, "fixture", 16)
        large, b = generate(*graph, "fixture", 2048)
        self.assertEqual(a["active_moments"], b["active_moments"])
        self.assertGreater(sum(a["tiles"]["forward"]), sum(b["tiles"]["forward"]))
        self.assertEqual(small.count("sum +="), large.count("sum +="))
        self.assertIn("view.alpha_index_times[i]", small)
        self.assertIn("view.alpha_moment_mapping[i]", small)
        with self.assertRaises(ValueError):
            generate(*graph, "fixture", 0)

    def test_reverse_accumulators_preserve_terms_and_storage(self):
        reference, original = generate(*test_fixture(), "fixture")
        for accumulators in (2, 4, 8):
            code, report = generate(*test_fixture(), "fixture", reverse_accumulators=accumulators)
            self.assertEqual(
                report["workspace_doubles_per_center"], original["workspace_doubles_per_center"]
            )
            self.assertEqual(report["tiles"], original["tiles"])
            self.assertEqual(code.count(".weight * m["), reference.count(".weight * m["))
            self.assertIn(f"sum{accumulators - 1} +=", code)
        with self.assertRaises(ValueError):
            generate(*test_fixture(), "fixture", reverse_accumulators=3)

    def test_basic_radial_reuse_and_register_bound(self):
        rows = [(0, 1, 1, 0), (1, 1, 1, 0), (0, 0, 0, 2)]
        code, report = generate(
            *test_fixture(), "fixture", angular_rows=rows, basic_radial="shared"
        )
        self.assertTrue(report["basic_register_supported"])
        self.assertIn("pot.rb_size == radial_size && pot.max_mu == radial_channels", code)
        self.assertIn("pot.direct_chebyshev = false", code)
        # A single oversized angular group must fall back, rather than silently
        # requesting hundreds of registers per thread and spilling to VRAM.
        rows = [(i, 0, 0, 0) for i in range(65)]
        code, report = generate(65, 65, [], [0], "fixture", angular_rows=rows)
        self.assertFalse(report["basic_register_supported"])
        self.assertIn("constexpr bool basic_supported = false", code)

    def test_reverse_chunks_keep_workspace_and_term_order(self):
        import re

        original, before = generate(*test_fixture(), "fixture")
        code, after = generate(*test_fixture(), "fixture", reverse_chunk=32)
        self.assertGreater(after["reverse_helpers"], 0)
        self.assertEqual(
            after["workspace_doubles_per_center"], before["workspace_doubles_per_center"]
        )
        self.assertEqual(after["tiles"], before["tiles"])
        # Carry the sum across calls, with every derivative term still present
        # exactly once and in its original row order.
        terms = r"sum0 \+= ([^;]+);"
        self.assertEqual(re.findall(terms, code), re.findall(terms, original))
        self.assertIn("double sum0 = initial;", code)
        with self.assertRaises(ValueError):
            generate(*test_fixture(), "fixture", reverse_chunk=16)

    def test_mixed_workspace_preserves_double_adjoints(self):
        code, report = generate(*test_fixture(), "fixture")
        self.assertEqual(report["mixed_moment_floats_per_center"], 7)
        self.assertEqual(report["mixed_adjoint_doubles_per_center"], 10)
        self.assertEqual(report["mixed_workspace_bytes_per_center"], 108)
        self.assertLessEqual(
            report["mixed_workspace_bytes_per_center"], 8 * report["workspace_doubles_per_center"]
        )
        self.assertIn("MomentReal *m, double *a", code)
        self.assertIn("else a = scratch + size_t(adjoint_workspace) * n;", code)

    def test_overlay_alignment_and_live_operand_bounds(self):
        for graph in (test_fixture(), (1, 2, [(0, 0, 1, 1)], [1])):
            _, before = generate(*graph, "fixture")
            code, after = generate(*graph, "fixture", mixed_overlay=True)
            retained = after["adjoint_moments"]
            offset = after["mixed_adjoint_offset_floats_per_center"]
            for centers in (1, 3, 127, 128):
                start = 4 * offset * centers
                self.assertEqual(start % 8, 0)
                self.assertGreaterEqual(start, 4 * retained * centers)
                self.assertLessEqual(
                    start + 8 * retained * centers,
                    4 * after["mixed_moment_floats_per_center"] * centers,
                )
            self.assertEqual(after["mixed_adjoint_doubles_per_center"], after["adjoint_workspace"])
            self.assertLessEqual(
                after["mixed_workspace_bytes_per_center"],
                before["mixed_workspace_bytes_per_center"],
            )
            self.assertIn("reinterpret_cast<double *>(m +", code)

    def test_transpose_and_reverse_level_overrides(self):
        import re

        rows = [(0, 1, 1, 0), (1, 1, 1, 0), (0, 0, 0, 2)]
        original, before = generate(*test_fixture(), "fixture", angular_rows=rows)
        code, after = generate(
            *test_fixture(),
            "fixture",
            angular_rows=rows,
            basic_transpose=True,
            reverse_level2={"tile_terms": 16, "threads": 64, "chunk": 32},
            reverse_level3={"threads": 256},
        )
        self.assertIn("moments[size_t(1) * n + center]", code)
        self.assertIn("if (!input_transposed) prepare", code)
        self.assertEqual(before["tiles"]["forward"], after["tiles"]["forward"])
        self.assertEqual(after["reverse_policies"][1]["threads"], 128)
        self.assertEqual(after["reverse_policies"][2]["threads"], 64)
        self.assertIn("reverse_level_3<<<dim3((n + 255) / 256", code)
        self.assertEqual(
            re.findall(r"sum0 \+= ([^;]+);", original), re.findall(r"sum0 \+= ([^;]+);", code)
        )
        for override in ({"threads": 32}, {"chunk": -1}, {"typo": 1}, {"threads": True}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                generate(*test_fixture(), "fixture", reverse_level2=override)


if __name__ == "__main__":
    unittest.main()
