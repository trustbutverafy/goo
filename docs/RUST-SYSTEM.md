# goo as a Rust system

A position, for Vera to argue with. It is the step that was skipped on 2026-11-16: before any kernel is ported, one
opinion about what kind of system goo is in Rust, into which the physics (`SPEC.md`, `docs/DYNAMICS.md`), the
measurements (`docs/RUST-BRIEF.md`) and every later design fit. It decides nothing about paint. Every claim is marked
**measured** (on the Intel i9-9880H Mac unless said), **checked** (a fact looked up or compiled today), or
**opinion**. §9 says where it is most likely wrong, and §10 what it does to the code written before it.

> **Superseded as a position (2026-11-16, evening).** The second draft, written after the prior-art research and
> after Vera said that the impossible metamaterial and the computing library are one thing, is the artifact "The
> goo position" (https://claude.ai/artifact/J4HxtdwFJaimqNUCvFCoCQ; its source is kept at
> `out/research/goo-position.html`). It puts substance and law first, impossibility second, and the tile and the
> arithmetic below in their service; it replaces "write for the vectoriser" with explicit lanes and withdraws the
> library-below, physics-above split. This file stays as the record of the measurements and of the first draft
> until Vera has reviewed the second and it is written back here.
>
> **Read this first (added 2026-11-16, after Vera restated the first commitment).** goo exists for the
> impossible metamaterial: a strange but lawful material, at the bottom a physical simulation, and nothing expressed
> except through that simulation (`docs/VISION.md` §1, §5, §8). This document was written about the machine and says
> so: "it decides nothing about paint". That is its gap. It does not yet say how a substance and a law are
> *expressed* in Rust, what the engine owes a substance that breaks a law, or how "no way to change the world except
> a law or a booked act" is made a property of the types. Those come first, and the tile, the numbers and the
> threads below are in their service. To be revised once that is thought through; nothing below is withdrawn.

## 0. The position in one paragraph

goo is a deterministic simulation whose state is large, mostly unchanged from one moment to the next, and shared
between many versions of itself: forks, strata, the drawings of a shot, the journal's checkpoints. Rust is the
language for it for three reasons, in this order. **We own every bit**: no fast-math, no silent fused multiply-add,
and elementary functions that are ours, so a result is the same on any machine and any number of threads. **We own
every byte**: layout and sharing are ours to decide, with no collector and no hidden temporaries. **The compiler
holds threads to both**: a data race is a compile error, so parallelism cannot quietly break the first two. SIMD is
a consequence of the first two, worth about 2 times on this Mac, and not the reason. One structure carries all
three through the whole system: **the tile**.

## 1. Why Rust, restated

`docs/PERFORMANCE.md` §8 chose Rust over Go for explicit SIMD, and called that "an opinion from recalled language
properties, not a measurement". Measured now, the order of the gains is different:

| what | gain here | source |
|---|---|---|
| less memory traffic (fused work, no whole-panel temporaries) | the largest: the Python step is 11 us a cell against 0.4 to 0.6 us estimated | RUST-BRIEF §1 |
| cores, once the work is arithmetic | 6.4 times on 16 threads | **measured**, `goo-bench` probe |
| SIMD on a logarithm we own | 2.2 times with AVX2 | **measured**, §3 |
| the same loop, Rust against numba | 1.4 times | **measured** |

So the case for Rust over Go is control of memory and of numerics, with threads the compiler checks; SIMD comes with
that control. The case over C++ is the third reason and the app: the studio is already Rust (GPUI), and one
language from kernel to window means the app links the core instead of reading its files.

## 2. The tile

**A panel is a grid of fixed tiles in absolute coordinates. A tile is immutable once published and shared by
reference count. A world, a stratum, a fork, a snapshot are each a table of tile pointers.** (**opinion**)

What that one decision gives, each of which is separate machinery in the Python:

- **Cache.** A plane of a 64 x 64 tile is 32 KB. A step fuses its per-cell work over one tile while it is in cache,
  so traffic is a few passes over the tile, not seventeen passes over the panel for the mixing alone.
- **Parallel work with the same bits.** Threads take tiles. A tile's result depends on its inputs alone and goes to
  its own memory, so scheduling cannot change it.
- **Activity and rest.** A tile nothing can change is not visited, and is *the same tile* afterwards. Rest is
  pointer equality, not a memo keyed on a version counter.
- **A step is all or nothing.** A step writes new tiles and publishes the table at the end, or drops them. Nothing
  is saved and restored.
- **Forks, strata, films.** A fork copies a table. The drawings of a shot share their background's tiles. Today
  each painter is a process holding 3 to 5 GB (**measured**).
- **Looking while painting.** A look holds a snapshot table; the world goes on stepping. The look's cache is keyed
  on tile identity, so there is no hashing of the panel (1.5 s a look today, **measured**).
- **Ledgers that cost what changed.** A tile's mass and energy sums are computed once, when it is made, and kept
  with it. A total is the sum of tile sums in a fixed tree over tile index: deterministic, and incremental.
- **Windows.** A window is a set of tiles. O5 (a window gives the panel's bits) holds because the unit of work is
  the same either way.
- **Persistence.** A checkpoint stores tiles by content. Main's shared checkpoint blobs are this idea, added later.

**Sparsity lives at the tile, not the cell.** A tile stores dense planes for the substances present anywhere in it,
and a bit mask of which. PERFORMANCE.md §3.2 proposed a palette per cell; that makes records with indices, which the
compiler cannot vectorise. **Measured** on the full-size Nocturne (11 substances, 9 films): a cell holds 3.98
substances where a film is present; a 64 x 64 tile holds 4.0, at most 7; 54% of film-tiles are empty; tile planes
take 98 MB against 594 MB dense. The tile gets all of the cell's sparsity and keeps dense planes. 47% of the
non-empty film-tiles are uniform (a flood): a tile kind worth having.

Working memory is not tiles. Stencils and the multigrid run on scratch arrays owned by a thread, gathered from
tiles with a one-cell halo and published as new tiles. Tile buffers come from a pool, and a step allocates nothing
once warm: on this Mac a fresh megapixel temporary costs 1.3 to 1.9 times a reused one (**measured**).

## 3. Numbers

- **f64 for matter and every ledger.** f32 only in light, behind a stated closure tolerance.
- **The compiler does not change our arithmetic.** Rust has no fast-math and never contracts `a * b + c` into a
  fused multiply-add on its own. **Checked**: the same source built for SSE2, for AVX2 and for AVX2 with FMA gave one
  digest over 786,432 logarithms.
- **The elementary functions are ours.** `ln`, `exp`, `ln_1p`, `exp_m1` and what is built on them, written without
  branches or calls from + - x / and sqrt, which IEEE 754 fixes on every machine. **Measured** for `ln` (the classical
  reduction, public-domain constants): 1.89 ns a cell against the system's 4.12 with AVX2, because the compiler
  vectorises a loop it can see into; within 1 unit in the last place of the system's, the same bits in 97.5% of cells.
  This answers the open question of the brief: **the same bits on every machine cost nothing; they come with the
  speed.** A journal replays anywhere.
- **No fused multiply-add at first.** Every target has it, so it could be used everywhere explicitly; it is a later
  choice with a measured gain, made once, for all targets.
- **A sum has a stated shape.** Within a tile, lanes accumulated and combined in a fixed order; across tiles, a
  fixed tree. A strict left-to-right sum costs 0.87 ns a cell, 2.5 times a pairwise one (**measured**), and is less
  accurate. No BLAS anywhere (Accelerate's dot product changes bits with alignment, **measured**).
- **Iteration counts are fixed, or decided on a tile from its own cells.** A per-cell Newton with a data-dependent
  count neither vectorises nor needs to: the local step took 3 iterations everywhere it was measured.

## 4. SIMD

- **Write for the vectoriser, not in intrinsics.** A kernel is a straight loop over the planes of a tile, without
  branches (a choice is a select), calling only our own inlined functions. (**opinion**, supported by §3's `ln`.)
- **One source, several builds.** Each kernel is compiled for AVX2, for AVX-512 and for the baseline, and picked at
  start-up by what the machine has; on Apple Silicon, NEON is the baseline. Lane width does not change bits, because
  every operation is per element.
- **Intrinsics only where measured to be needed** (compacting active cells, gathers), in one module, the only place
  besides tile storage where `unsafe` is allowed.
- **No nightly.** `std::simd` is unstable on every toolchain installed here, up to 1.99.1 (**checked**). Revisit
  when it is stable.
- **The build service is the guard.** A kernel that stops vectorising gets slower, and its budget catches it.

## 5. Threads

- **One pool for the process, two levels of work**: worlds (the drawings of a shot, a rehearsal fork) and tiles
  within a world's step. Results never depend on scheduling, by §2.
- **rayon, probably.** It is the standard, it nests the two levels, and classic's kernel already uses it. The pool
  I wrote today starts threads on every call, which a 160 x 120 sheet (six tiles) would feel. To be decided by
  measuring small sheets.
- **No async in the core.** The app's window thread never steps a world: it holds snapshots.
- **Processes are not the unit of parallelism.** Forking after threads deadlocks on macOS (**measured**), and four
  megapixel painters as processes gave 2.1 times.

## 6. Targets

- **This Mac**: x86-64 with AVX2. **The server**: x86-64 with AVX-512. **Apple Silicon**: aarch64, since the
  product is a painting app on Apple hardware. Stable Rust cross-compiles to it from here (**checked**).
- **Nothing older than AVX2** on x86 gets a tuned build; the baseline build still runs, with the same bits.
- **The GPU is not in the core.** Light is written generic over f32 and f64 so that a GPU look can come later
  without a second physics.

## 7. Crates

The layering of `SPEC.md` §1, enforced by Cargo instead of by a test. An arrow means "may depend on".

```text
goo-num        our functions, sums, digests                     no dependencies
goo-tile       tiles, tables, the pool, scratch          ->  goo-num
goo-ledger     units, evidence, ledgers, receipts        ->  goo-num
goo-substance  descriptions, laws, maps, the library     ->  goo-ledger, goo-tile
goo-world      the step, advance, settle                 ->  goo-substance
goo-light      operators, looks                          ->  goo-substance
goo-ports      vessels, sources, tape, clocks            ->  goo-world
goo-journal    acts, replay, the store                   ->  goo-ports, goo-light
goo (binary), goo-studio (app)                           ->  goo-journal
xtask          the build service                             no dependencies
```

- **Dependencies:** none in the kernel crates beyond rayon. serde and an image codec at the edge (journal, app).
- **`unsafe`** is forbidden by attribute in every crate but `goo-num` (intrinsics) and `goo-tile` (storage).
- **Units** are types at the boundary, where a painter writes "0.25 mm". Inside, planes are f64 in SI.
- **A step returns a receipt or a refusal.** Kernels do not panic; what the Python raises becomes a value.
- **Toolchain** pinned in the repository. "stable" on this Mac is 1.95.0 while 1.99.1 is installed (**checked**).

## 8. How it is kept true

- O1 to O8 and G1 to G7 as tests against analytic laws, as now.
- The same bits on 1, 8 and 16 threads, and under a test pool that hands out tiles in a shuffled order.
- The same digest for the same journal on x86-64 and aarch64. This needs a second machine: a hosted runner, or
  Vera's other hardware. It is the one check this Mac cannot make alone.
- A step that allocates after warming up fails a test (a counting allocator).
- Budgets in nanoseconds per cell and in bytes of traffic per cell, per kernel, in the build service.
- Miri on the two crates that may use `unsafe`.
- While Python exists: the same journal through both, differences reported per quantity.

## 9. Where this is most likely wrong

1. **Tiles against stencils.** Flow is not per cell. Gathering halos and publishing new tiles around a multigrid
   may cost more traffic than it saves. If so, flow works on its own compacted arrays and only publishes into tiles.
   This needs a spike before anything is built on it.
2. **Tile size.** 64 is a guess from cache sizes. 32 and 128 take 87 and 118 MB on the Nocturne against 98 (**measured**)
   and by an unknown amount in time.
3. **Every tile changing every step.** A drying full panel rewrites the whole panel each step. With pooled buffers
   that is double buffering, which is fine, but it is the case the pool must be measured on.
4. **Relying on the vectoriser.** It is fragile: a small edit can cost 2 times silently. Budgets catch it; they do
   not prevent it. If it bites often, the answer is explicit lanes in `goo-num`, not intrinsics everywhere.
5. **Our functions' edges.** Zero, subnormals, infinities and NaN need defined answers without branches, and
   `exp` and `ln_1p` are not written yet. 1 ulp from the system's is measured for `ln` only.
6. **Division.** AVX2 gives `ln` 2.2 times, not 4, largely because of one division. A table-based form may do
   better. Unmeasured.
7. **Uniform tiles as a kind.** Tempting (47% of the Nocturne), and a second code path through every kernel.

## 10. What this does to what exists

- **Kept:** the build service (`xtask/`), unchanged in purpose; it gains traffic budgets and a cross-compile check.
- **Superseded:** `crates/goo-core/`. Its flat chunks become tiles, its left-to-right sum a stated tree, its
  digest per tile, its thread-per-call pool probably rayon. It was written before this and should be treated as a
  sketch.
- **Withdrawn:** the step ladder of RUST-BRIEF §6. Porting the mixing kernel first would have fixed a cell layout
  by accident.
- **Next, if this position stands:** not kernels, but four spikes that test it, each a number: the tile against a
  flat panel on a fused per-cell pass; the tile against a V-cycle (§9 item 1); `exp` and `ln_1p` with their edges,
  and their digest on aarch64; rayon against a held pool on a six-tile sheet.
