# A Rust goo: what the design phase starts from

A brief, not the design. Written 2026-11-16 after Vera's call to stop tuning the Python kernel and put what has been
learned, plus one more phase of design, into a Rust replacement. §3 records what Vera has decided since. It collects the measurements that constrain that
design and the decisions that are open. Every number is **measured** (on what) or **estimated** (from what).
The Mac is an Intel i9-9880H: 8 cores, 16 threads, 32 GB, AVX2 and no AVX-512. The reference machine is the one in
`docs/PERFORMANCE.md`. The full evaluation with the paintings is the artifact "goo next on the Mac"; its scripts and
logs are in `out/mac-eval/`.

## 1. Why Rust now

- **The gains that remain are restructurings, not tunings.** `docs/PERFORMANCE.md` names them: per-cell work fused
  into compiled kernels, matrix-free multigrid for flow, activity per substep, palettes instead of dense substance
  planes, looks from cached strata. Each one moves work out of numpy idiom. Done in Python they become numba kernels
  under Python orchestration: two languages, two sets of bits, and the debt Vera named.
- **numpy is not a fast path on this Mac.** `np.log` and `np.exp` on doubles run at 5.5 to 6.8 ns per element
  (**measured**): scalar speed, since this CPU has no AVX-512. A megapixel quiet step is 8.5 to 9.3 s here against 5.5
  to 6.3 s on the reference machine (**measured**).
- **The Python step is memory traffic.** 11 us per cell at every size and 5.1 GB at peak for 786,432 cells
  (**measured**). One thread already takes 60% of this Mac's memory bandwidth (17.9 of about 29 GB/s, **measured**),
  so threads and processes give little at a megapixel: 4% on a step with the mixing kernel threaded, 2.1 times the
  throughput with four panels at once.
- **Arithmetic does scale.** A compiled loop of four transcendentals per cell runs at 21 ns per cell on one thread
  and 6.6 times faster on 8 (**measured**). The cost model of PERFORMANCE.md §1.1 puts a quiet step at 1,000 to
  1,500 flops and 2 KB of traffic per cell. On this Mac that is 0.3 to 0.5 s on one core and about 0.1 to 0.2 s on
  eight (**estimated** from those two measurements): 40 times the present step or more.
- **Moving paint cannot wait for cores.** A step with paint flowing is one core in SuperLU (**measured** by sampling
  the running painting). 12 s of a tilted wash on 160 x 120 took 13 minutes. The multigrid prototype is 0.18 s
  against 2.3 s at 25,000 cells on this Mac too (**measured**).
- **We have done this once.** Classic's kernel (`kernel/` on main) was a straight port held bit for bit to numpy: 2.5
  times on one thread, 6 to 8 on eight, and memory-bound. Its larger factors, 10 to 35 times, came from working on
  active cells only. The lesson for this one: port the algorithm the plan wants, not the numpy one, and do not carry
  numpy's bits.

## 2. What the measurements ask of the design

1. **Bits belong to the Rust world, and owe the Python nothing.** Decided (§3): Rust is not bound to Python's bits
   and may leave its results behind where it knows better. Values are measured against Python while Python exists.
   What Rust owes itself is determinism: the same bits across thread counts, windows, forks and replays, by
   construction (per-cell kernels with no reduction across cells inside a thread, every reduction in a stated order
   over the compacted active set or exactly rounded, iteration counts fixed or decided on the active set). No BLAS
   anywhere: Accelerate's dot product gives different bits at different alignments (**measured**), and the four
   `test_O8_…[iterative-…]` tests fail on this Mac.
2. **Budget memory traffic, not flops.** No whole-panel temporary. Tiles sized to stay in cache, with the rest
   check, diffusion, local exchange and the maps fused per tile. A cell's palette of the 4 to 6 substances present,
   not 11 dense planes. A stated number of bytes read and written per cell per step, tested.
3. **Flow is multigrid, and its open physics is settled before code.** The outflow constraint (a Courant bound with
   mobility limiting, or a semismooth Newton), several densities, and the yield stress are choices of model
   (PERFORMANCE.md §2.3, §7). They are the larger part of "one more phase of design". The Python's exact active-set
   solver is something to measure against while it exists, not a result to reproduce.
4. **Activity per substep, and rest remembered.** A drop beside a wet painting costs the drop (46 ms against 2.0 s
   today on the reference machine).
5. **Looks have no fixed cost per look.** A look at 16 x 16 cells of the megapixel Nocturne costs 1.5 s today, from
   hashing the whole panel (**measured**). Maps per distinct composition, a stratum's operator composed once when it
   retires, tiles streamed. Whether the layer algebra may be f32 is a contract question (§3).
6. **Many worlds in one process.** A film is one background and a fork per drawing. Today each painter is a process
   holding its own copy: 3 to 5 GB at a megapixel, and forked workers deadlock on macOS (**measured**). Forks should
   share immutable strata, and drawings should be tasks on one thread pool.
7. **The grid shows.** Drops spread as diamonds, because a front enters bare cells one face at a time. This is the
   discretisation, not the language, and the design phase is the time to fix it.

## 3. Decided, and still open

**Decided by Vera, 2026-11-16.**

- **Rust replaces goo entirely.** No Python stays: not as bindings, not as an oracle, not as the painters' surface.
  This codebase is ours alone, so nothing outside depends on the Python.
- **No bit-identity with Python.** It would slow the work too much. Values are measured against Python while both
  exist. Rust then moves past it: where the Rust is better (the multigrid's convex problem against the frozen faces
  of PERFORMANCE.md §2.2, the diamonds of §2 item 7), the Python's answer is simply the old answer.
- **The Python ends in history.** The work finishes by committing the Python to git prominently and thoughtfully,
  then deleting it from the codebase (§5).

**What follows from that.**

- Everything the Python does has to be rebuilt or dropped on purpose: substances with their provenance and five
  laws, the Mie and optical data, the world, light, ports, journal and replay, observers, the lab. Outside
  `goo/classic` that is about 13,000 lines under `goo/`, and 552 tests that state the obligations.
- The painters' surface becomes the journal: JSON acts in, receipts and pictures out, through a Rust command line
  and the app. Agents paint that way today through `python -m goo.journal`, so the vocabulary carries over.
- O1 to O8 and G1 to G7 become Rust tests against analytic laws, as they are now. Comparison with Python is a
  separate, temporary harness: the same journal run through both, differences reported per quantity against a
  stated tolerance, and each difference above it explained (a defect in one, or a deliberate change).

**Still open.**

| | Question | Recommendation |
|---|---|---|
| A | Must Rust give the same bits on every machine, or only on one? | Same machine: required (replay, forks, windows, any thread count). Across machines: decide at the spike, when its cost is measured. It needs a vendored math library and no fused multiply-add, and that may cost speed. |
| B | f32 in light? | Allow it for the layer algebra with a stated per-cell closure tolerance; matter and every ledger stay f64. Leave the seam for a GPU look, build none now. |
| C | Which Python is the measuring stick, and which is only history? | `next` is the stick: it has the ledgers and the obligations. Classic, its kernel, the bench and the live window on main keep making films until the Rust can paint a shot, and are measured against only for what a painter sees. |
| D | Order of work | A spike first: one fused quiet tile and one V-cycle in Rust on this Mac, to check the 40 times before the design is committed. Then the world, then light, then ports and journal. |

## 4. What the design phase should produce

- The contract rewritten for one implementation: determinism, precision in light, what a journal promises.
- The flow model settled, with the numpy prototypes in `bench/` as measurements of it.
- The data layout (tiles, palettes, active sets, shared strata) with a traffic and time budget per workload.
- Crates, the command line, and the obligations as Rust tests.
- The comparison harness against Python, and the list of quantities it compares.
- The spike's numbers.

## 5. Ending the Python

Not yet: it is the measuring stick until the Rust paints. When the time comes, it should go in three moves.

1. **Everything is committed first.** Much of the Python exists only in a working tree today: on `main`, the
   studio bench, the live window, classic's Rust kernel, the app and the paintings and films made with them are uncommitted
   (2026-11-16). They cannot go into history prominently until they are in history at all, and until then one disk
   holds the only copy.
2. **A last commit that says what it was**: what each engine could do, the pictures it made, what was measured, and
   what the Rust kept, changed and dropped. Tagged, so it can be found and checked out whole.
3. **Then the deletion**, as its own commit, with the tag named in its message.

## 6. How we build

Decided by Vera, 2026-11-16: a little build service, a really minimal core, and quick steps taken thoughtfully.

**The build service** is `xtask/`, a Rust program with no dependencies. `cargo xtask ci` formats, lints, tests, then
runs the benchmarks against their budgets (`crates/goo-core/budgets.tsv`); `cargo xtask serve` does that whenever the
tree changes; `cargo xtask status` shows the last run. It exists because several painters and agents share one
machine, and a timing taken while something else builds is not a measurement:

- one run at a time on the machine, by a lock held for the whole run;
- the machine's load recorded beside every timing, and a missed budget on a busy machine reported as noise, not
  failure;
- the same work on 1, 8 and 16 threads must give the same bits at full size, or the run fails;
- every run kept in `out/build/` (`runs/<stamp>-<commit>/`, `latest.json`, `latest.txt`, and `bench.tsv`, the history
  of every benchmark), so a step that makes goo slower shows in the next run.

A whole run takes 3 to 7 s today. It should stay short enough to run after every change.

**The core** is `crates/goo-core/`, also with no dependencies, and today holds only what everything else stands on:
cells worked in fixed chunks by any number of threads with the same bits, sums in chunk order, and a digest of
state. Its first benchmark is the arithmetic loop measured in numba in §1, not paint: 15.3 ns per cell on one thread
against numba's 21, and 2.4 against 2.8 on all sixteen (**measured**, load 1.9).

**A step** is one thing added to the core, with its test, its benchmark and its budget, small enough that the build
service's verdict on it is easy to read. Where the Python computes the same quantity, the step also says how far
the two are apart. Proposed first steps, each to be agreed before it is taken:

1. The mixing free energy of one cell: the first real physics, the hottest kernel, and the first comparison of
   values with Python (the harness that comparison needs is part of the step). To beat: 180 ns per cell in numba.
2. What a cell is in memory: the palette record, tried on the mixing kernel with 11 substances of which 4 are present.
3. The local exchange fused with the mixing in one pass over a chunk: the first number that tests the 40 times.
4. One multigrid V-cycle on a film of water.

One thing step 0 already taught: a sum in strict left-to-right order costs 0.87 ns per cell, 2.5 times numpy's
pairwise sum, because the compiler may not reorder it. The order of a sum is a design choice with a price.
