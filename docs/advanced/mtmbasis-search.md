# MTP basis search controls

[中文](mtmbasis-search_zh.md)

**Before you start:** read the [prerequisite guide](basis-generation-selection.md). Use the [related example or input template](../../example-inputs/mtmbasis.ini) alongside this page; follow its input and environment requirements. Keep each run in a separate working directory.

`mtmbasis --settings settings.ini` accepts these optional search settings:

```
mode 2
seed 1234
elite_count 2
initial_population diverse
```

Defaults are `seed -1` (nondeterministic), `elite_count 0`, and
`initial_population legacy`. An explicit nonnegative seed defines a separate
repeatable stream for each MPI rank. Reproducibility requires the same inputs,
rank count, executable and standard library.

Elites use the existing weighted objective and its moment/rule count tie
breaks. Equal scores then use lexicographic genotype ordering. Genotypes are
compared after the existing repair operation, so equivalent repaired choices
do not occupy several elite slots. The archive retains up to `elite_count`
best distinct evaluated choices and copies them unchanged into each generation.

`diverse` starts with the existing anchor, tries several-gene perturbations and
independent random starts, then a bounded lexicographic fallback. Every new
proposal is evaluated through the existing repair and generation path. It
reports the actual number of distinct repaired candidates found; if the search
space is small or repair collapses proposals, remaining population slots reuse
those candidates. There is no promise to discover all feasible genotypes and
no unbounded retry loop. Elites and diverse initialization require a fresh run;
the existing restart file format has not changed.

Pool generation broadcasts the integer fields and canonical permutations
already computed on rank zero. Workers reconstruct that solved state without
running canonicalization again. Tensor IDs remain assigned by the subsequent
pool-building phase. The internal solve-call diagnostic is for tests only.

## Scheduling in mode 1

```ini
mode 1
mode1_schedule during
mode1_seconds 60
seed 17
w1 1
w2 4
```

`mode1_schedule` defaults to `off`. With `after`, the search chooses branches by weighted moment and rule counts and schedules the global winner once at the end. With `during`, each coordinate first screens all branches by the same counts. It schedules up to two alternatives within 2% of the lowest structural score at that coordinate. The incumbent competes with these alternatives, and the winner supplies the starting point for the next coordinate. Each restart maintains its own local best. All refined candidates compete for the global best.

Both policies compare the original rule order with three topological schedules. Targets at the same dependency depth form tiles of 4, 8 or 16. Rules from different targets in a tile interleave, preserving each target’s original accumulation order. The refined score starts at `w1 × moments + w2 × rules`. Within each window of eight rules, add 1 for each repeated target, 0.5 for each distinct cache line touched by the inputs and targets, and another 0.25 for each distinct line touched by inputs. A line holds eight consecutive doubles. The search uses only these static estimates.

`mode1_seconds` sets a soft wall-clock limit starting at entry to the branch search. Zero uses only the iteration limit. Building the search space, finishing an evaluation already in progress and writing the final file add to the command’s elapsed time. With `restart true`, both scheduling policies first optimize the supplied `initial_guess`, then use random restarts. The final scheduled model is `<potfile>_best`. The log’s `branch_disagreements` counts completed coordinates for which scheduling changed the branch preferred by the structural score.
