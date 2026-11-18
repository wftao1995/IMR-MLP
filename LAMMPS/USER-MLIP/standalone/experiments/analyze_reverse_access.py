#!/usr/bin/env python3
"""Compare logical plan-1 references with FP64 kernel accesses for a single C8 batch."""

import argparse
import hashlib
import json
import subprocess
from collections import OrderedDict
from pathlib import Path

GAPS = (0, 1, 4, 8, 16, 64, 256)
BUDGETS = (1, 2, 4, 8, 16)


class Stream:
    def __init__(self, size):
        self.counts = [0] * size
        self.last = [-1] * size
        self.last_block = [-1] * size
        self.same_block = 0
        self.gaps = [0] * (len(GAPS) + 1)
        self.buffers = {k: OrderedDict() for k in BUDGETS}
        self.hits = dict.fromkeys(BUDGETS, 0)

    def access(self, moment, rule, block):
        self.counts[moment] += 1
        previous = self.last[moment]
        if previous >= 0:
            distance = rule - previous
            bucket = next((i for i, cutoff in enumerate(GAPS) if distance <= cutoff), len(GAPS))
            self.gaps[bucket] += 1
        self.same_block += self.last_block[moment] == block
        self.last_block[moment] = block
        self.last[moment] = rule
        for capacity, buf in self.buffers.items():
            if moment in buf:
                self.hits[capacity] += 1
                buf.move_to_end(moment)
            else:
                if len(buf) == capacity:
                    buf.popitem(last=False)
                buf[moment] = None

    def observe_seed(self, moment):
        # Conservative delayed-store model: expose the current adjoint to a
        # kernel seed load before an update to this row may be buffered again.
        for buf in self.buffers.values():
            buf.pop(moment, None)

    def summary(self):
        total = sum(self.counts)
        unique = sum(n > 0 for n in self.counts)
        assert sum(self.gaps) == total - unique
        return {
            "references": total,
            "distinct": unique,
            "repeat_references": total - unique,
            "repeat_in_same_plan_block": self.same_block,
            "gap_histogram": dict(
                zip(("0", "1", "2-4", "5-8", "9-16", "17-64", "65-256", "257+"), self.gaps)
            ),
            "lru_hits_by_row_budget": self.hits,
        }


def analyze(graph, watch=None):
    active = graph["active"]
    original = graph["original_ids"]
    rules = graph["rules"]
    if not 0 <= active <= len(original) or sorted(original) != list(range(len(original))):
        raise ValueError("invalid packed-to-original mapping")
    inputs, writes = Stream(active), Stream(active)
    tick = seed_reads = terminal_reads = 0
    end = len(rules)
    for lo, hi, shared, terminal in graph["blocks"]:
        if not 0 <= lo < hi == end or hi - lo > 16:
            raise ValueError("invalid reverse schedule")
        end = lo
        out = rules[hi - 1][2]
        if shared:
            if terminal:
                terminal_reads += 1
            else:
                writes.observe_seed(out)
                seed_reads += 1
        for left, right, output in reversed(rules[lo:hi]):
            if (
                not (0 <= left < active and 0 <= right < active and 0 <= output < len(original))
                or (shared and out != output)
                or bool(terminal) != (output >= active)
            ):
                raise ValueError("inconsistent full or compact block")
            # Both scalar seed reads matter if the output aliases the first update.
            if not shared and terminal:
                terminal_reads += 1
            for src, dest in ((left, right), (right, left)):
                if not shared and not terminal:
                    writes.observe_seed(output)
                    seed_reads += 1
                inputs.access(src, tick, lo)
                writes.access(dest, tick, lo)
            tick += 1
    if end or tick != len(rules):
        raise ValueError("incomplete reverse schedule")
    counts = {original[i]: n for i, n in enumerate(inputs.counts) if n}
    assert inputs.counts == writes.counts
    result = {
        "schema": 1,
        "logical_reverse_plan": 1,
        "executed_reverse_plan": graph.get("reverse_plan", 1),
        "model_sha256": graph["model_sha256"],
        "graph": graph["graph"],
        "width": graph["width"],
        "rules": tick,
        "blocks": len(graph["blocks"]),
        "active_rows": active,
        "input_reads": inputs.summary(),
        "adjoint_updates": writes.summary(),
        "logical_seed_row_reads": seed_reads,
        "logical_terminal_scalar_reads": terminal_reads,
        "hot_original_ids": sorted(counts, key=lambda k: (-counts[k], k))[:10],
        # Every rule reads its two input IDs and updates those same two adjoint IDs.
        "per_original_id_read_and_update_count": counts,
    }
    if watch is not None:
        if any(
            watch.get(k) != graph.get(k)
            for k in ("model_sha256", "graph", "active", "width", "reverse_plan")
        ):
            raise ValueError("watchpoint identity mismatch")
        observed = {row[0]: row[1:] for row in watch["rows"]}
        if observed.keys() != counts.keys() or len(observed) != len(watch["rows"]):
            raise ValueError("missing or duplicate watchpoint rows")
        for accesses in observed.values():
            if len(accesses) != 4 or any(type(n) is not int or n < 0 for n in accesses):
                raise ValueError("invalid watchpoint counts")
        result["hardware"] = {}
        for pos, label in enumerate(("lane0_input", "lane0_store", "lane4_input", "lane4_store")):
            measured = [row[pos] for row in observed.values()]
            result["hardware"][label] = {
                "touches": sum(measured),
                "distinct": sum(n > 0 for n in measured),
                "repeat_touches": sum(max(0, n - 1) for n in measured),
                "rows_different_from_logical": sum(
                    row[pos] != counts[i] for i, row in observed.items()
                ),
            }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument(
        "--probe", type=Path, required=True, help="native Release mtp_reverse_access_probe"
    )
    p.add_argument("--graph", choices=("full", "force"), required=True)
    p.add_argument(
        "--watchpoints",
        action="store_true",
        help="measure each input row using Linux debug registers",
    )
    p.add_argument(
        "--output", type=Path, required=True, help="new directory for raw probe output and analysis"
    )
    p.add_argument(
        "--raw-event",
        action="append",
        default=[],
        type=lambda text: int(text, 0),
        help="Linux PMU raw event and unit mask (16 bits, CPU specific); repeat for separate windows",
    )
    args = p.parse_args()
    if any(not 0 <= e <= 0xFFFF for e in args.raw_event) or len(set(args.raw_event)) != len(
        args.raw_event
    ):
        p.error("raw events must be distinct 16-bit encodings")
    probe, model = args.probe.resolve(strict=True), args.model.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False)

    def run(mode, *options):
        path = args.output / ("-".join((mode, *options)) + ".json")
        with path.open("w") as log:
            subprocess.run(
                [str(probe), str(model), args.graph, mode, *options], stdout=log, check=True
            )
        return json.loads(path.read_text())

    graph = run("graph")
    timing = run("time")
    if graph["model_sha256"] != hashlib.sha256(model.read_bytes()).hexdigest() or any(
        timing.get(k) != graph.get(k)
        for k in ("model_sha256", "graph", "active", "width", "reverse_plan")
    ):
        raise ValueError("model or kernel path changed during the measurement")
    result = analyze(graph, run("watch") if args.watchpoints else None)
    if args.raw_event:
        result["pmu"] = {}
        for event in args.raw_event:
            sample = run("event", hex(event))
            if sample["raw_event"] != event or any(
                sample.get(k) != graph.get(k)
                for k in ("model_sha256", "graph", "active", "width", "reverse_plan")
            ):
                raise ValueError("PMU evidence identity mismatch")
            result["pmu"][hex(event)] = sample
    result.update(probe_sha256=hashlib.sha256(probe.read_bytes()).hexdigest(), timing=timing)
    (args.output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
