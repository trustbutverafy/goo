# The craft of high-performance, expressive systems Rust (state as of 16 November 2026)

Reader's note on evidence quality. Pages were read through a fetch tool that summarises; text in quotation marks is as that tool extracted it and should be re-checked against the page before being published as a verbatim quote. Items marked "(secondary)" come from aggregators or search summaries rather than the primary page. Items marked "(title only)" were seen in an index but the body was not read. Latest stable Rust at the time of writing is 1.100.0 (12 November 2026).

## 1. Performance idioms and their evidence (bounds checks, aliasing, inlining, monomorphisation, panic strategy, allocation, alignment, PGO/BOLT, target features)

### Takeaway
The documented core is small and unglamorous: let the compiler see slice lengths (iterate, re-slice before the loop, assert once), keep generic code thin, inline reactively, avoid allocation in hot paths, and set the release profile deliberately (`codegen-units = 1`, LTO, optionally `panic = "abort"`, PGO). Every source insists the effects are workload-dependent and must be measured one change at a time; for a deterministic f64 engine, explicit SIMD plus a fixed operation order is safer than relying on autovectorisation or `target-cpu=native`.

### Cited Findings

Bounds checks
- The Rust Performance Book (Nicholas Nethercote) says bounds checks can matter in hot loops "though less often than you might expect", and lists three safe techniques: use iteration instead of indexing; slice the `Vec` before the loop and index the slice; add assertions on the index ranges. It warns "Getting these to work can be tricky" and treats `get_unchecked`/`get_unchecked_mut` as a last resort. — [perf-book: Bounds Checks](https://nnethercote.github.io/perf-book/bounds-checks.html)
- The perf-book points to worked examples of assertion hoisting (rand PR #960, jpeg-decoder PR #167) and to Sergey "Shnatsel" Davidoff's Bounds Check Cookbook. — [perf-book: Bounds Checks](https://nnethercote.github.io/perf-book/bounds-checks.html)
- The Bounds Check Cookbook is a set of recipes for avoiding bounds checks "without `unsafe` code"; each snippet ships a command to view its assembly with `cargo-show-asm`, and uses `hyperfine` to benchmark. — [Shnatsel/bounds-check-cookbook](https://github.com/Shnatsel/bounds-check-cookbook)
- `chunks_exact` yields non-overlapping chunks of exactly `chunk_size` elements; the leftover (at most `chunk_size-1` elements) is retrieved with `remainder()`. — [std: ChunksExact](https://doc.rust-lang.org/std/slice/struct.ChunksExact.html)
- Recently stabilised slice helpers that give the compiler fixed-size views: `<[T]>::as_chunks` and relatives (1.88.0, 2025-06-26), `array_windows` (1.94.0, 2026-03-05), `as_array` for slices (1.93.0, 2026-01-22), `get_disjoint_mut` (1.86.0, 2025-04-03). — [rust-lang/rust RELEASES.md](https://github.com/rust-lang/rust/blob/master/RELEASES.md)
- A rust-lang/rust issue and forum threads show bounds-check and slice-versus-array patterns blocking LLVM's vectoriser; "Rust itself does zero auto-vectorization", all of it is LLVM. — [users.rust-lang.org: Are vectorization failures due to Rust or LLVM?](https://users.rust-lang.org/t/are-vectorization-failures-due-to-rust-or-llvm/136390)

Aliasing (`&mut` noalias)
- rustc emits LLVM `noalias` for `&mut` again since PR #82834 (enabled for LLVM 12 and later, on the grounds that "previously known miscompiles have been resolved"); the attribute was switched off and on several times over Rust's history because of LLVM miscompilations (issues #45029, #84958). Sources disagree on exact version boundaries. — [rust-lang/rust PR #82834](https://github.com/rust-lang/rust/pull/82834); [issue #84958](https://github.com/rust-lang/rust/issues/84958); [issue #45029](https://github.com/rust-lang/rust/issues/45029)
- Opinion, attributed: Noratrieb's "Box is a unique type" post says noalias "can bring clear performance wins (for noalias on &mut T, those were measureable)". — [noratrieb.dev](https://noratrieb.dev/blog/posts/box-is-a-unique-type/)
- Measured, indirect: in a C++-to-Rust rewrite of a ray-based laser-plasma simulator, `-march=native` improved the C++ build by up to 26% but "did not significantly help Rust"; the authors explicitly do not attribute the Rust advantage to aliasing or bounds checks. — [Veytsman et al., arXiv:2410.19146](https://arxiv.org/html/2410.19146v1)

Inlining
- Perf-book: `#[inline]` suggests, `#[inline(always)]` strongly suggests, `#[inline(never)]` strongly discourages; none is a guarantee, and inlining is non-transitive (if `f` calls `g`, both need the attribute). Best candidates are very small functions and functions with one call site. Results "can be unpredictable": a change may do nothing or slow the code down, so measure. — [perf-book: Inlining](https://nnethercote.github.io/perf-book/inlining.html)
- Perf-book trick for a large function with one hot call site: an `#[inline(always)]` variant for the hot site and an `#[inline(never)]` wrapper for the cold sites; mark rarely executed outlined code `#[cold]`. Cachegrind shows a function was inlined if and only if its first and last lines are not marked with event counts. — [perf-book: Inlining](https://nnethercote.github.io/perf-book/inlining.html)
- matklad (Alex Kladov), "Inline in Rust" (2021): the crate is the unit of separate compilation; `#[inline]` is what makes a non-generic function body available to downstream crates, at the cost of compiling a copy in every using crate (per codegen unit, so worse than per crate). Generic functions are implicitly inlinable. Rules of thumb: do not apply `#[inline]` indiscriminately; private functions rarely need it; for applications add it reactively after profiling and consider LTO; for libraries proactively mark small non-generic public functions; make public generic functions thin wrappers over a non-generic private function. — [matklad: Inline In Rust](https://matklad.github.io/2021/07/09/inline-in-rust.html)
- `core::hint::cold_path` is stable since 1.95.0 (2026-04-16); `hint::select_unpredictable` since 1.88.0. — [RELEASES.md](https://github.com/rust-lang/rust/blob/master/RELEASES.md)

Release profile
- Perf-book: `codegen-units = 1` can improve speed and size at the cost of compile time. LTO "can improve runtime speed by 10-20% or more"; thin-local LTO is the default for optimised builds, `lto = "thin"` is more aggressive, `lto = "fat"` may help further "(but not always)". `panic = "abort"` "might reduce binary size and increase runtime speed slightly". Summary recipe for maximum speed: `codegen-units = 1`, `lto = "fat"`, an alternative allocator, `panic = "abort"`, and "Benchmark each change individually". — [perf-book: Build Configuration](https://nnethercote.github.io/perf-book/build-configuration.html)
- Since 1.92.0 (2025-12-11) Linux `panic=abort` builds generate unwind tables by default, so backtraces still work. — [RELEASES.md](https://github.com/rust-lang/rust/blob/master/RELEASES.md)
- Perf-book on allocators: jemalloc (`tikv-jemallocator`) or mimalloc can bring "large improvements in runtime speed and large reductions in memory usage", varying by program and platform. — [perf-book: Build Configuration](https://nnethercote.github.io/perf-book/build-configuration.html)

PGO and BOLT
- Perf-book: PGO "can improve runtime speed by 10% or more"; `cargo-pgo` (Jakub Beránek, "Kobzol") simplifies PGO and BOLT; PGO is not available for binaries distributed via `cargo install`. — [perf-book: Build Configuration](https://nnethercote.github.io/perf-book/build-configuration.html)
- cargo-pgo workflow: `cargo pgo instrument` / `cargo pgo build`, run representative workloads, `cargo pgo optimize`; BOLT via `cargo pgo bolt build` and `cargo pgo bolt optimize` (`--with-pgo` to combine). BOLT support is "experimental"; needs `llvm-profdata` (rustup `llvm-tools-preview`) and `llvm-bolt`/`merge-fdata`; "Do not strip symbols from your release binary when using BOLT!"; custom RUSTFLAGS must go in the `[target.<...>]` config section, not `[build]`, or they override the PGO flags. Profiles must come from representative workloads; a different workload can make the binary slower. The README gives no measured percentages. — [Kobzol/cargo-pgo](https://github.com/Kobzol/cargo-pgo)
- Rust 1.100.0 stabilised `-Cprofile-sample-use` (sample-based PGO). — [RELEASES.md](https://github.com/rust-lang/rust/blob/master/RELEASES.md)
- (secondary) Coverage of Nethercote's September 2026 compiler-speed post credits "PGO for Clippy" and LLVM 23 among the contributors to a 4.57% mean wall-time reduction of rustc between July and September 2026 (555 of 629 benchmarks improved). — [zeli.app summary](https://zeli.app/story/49920896)

Target features, `target-cpu=native`, runtime dispatch
- Perf-book: `-C target-cpu=native` can help "especially if the compiler finds vectorization opportunities", but only if compatibility with other processors is not needed; compare `rustc --print cfg` with and without it to see what is enabled. — [perf-book: Build Configuration](https://nnethercote.github.io/perf-book/build-configuration.html)
- `#[target_feature]` on safe functions is stable since 1.86.0; most `std::arch` intrinsics without pointer arguments are callable from safe code in a feature-enabled context since 1.87.0; AVX-512 target features and intrinsics since 1.89.0; AVX-512 FP16 and NEON FP16 intrinsics since 1.94.0; NEON dot-product intrinsics since 1.98.0. — [RELEASES.md](https://github.com/rust-lang/rust/blob/master/RELEASES.md)
- Pitfalls documented by Predrag Gruevski (5 July 2025): a safe `#[target_feature]` function can only be called without `unsafe` from a caller enabling the same features; adding a target feature to a safe public function is a major breaking change; a trait impl can add `#[target_feature(enable = "avx")]` to an `unsafe fn` whose trait declared no such requirement, producing undefined behaviour through generic code (rust-lang/rust #139368); breakage can be target-triple specific, so run `cargo-semver-checks` (v0.42.0 added 12 target-feature lints) per supported triple. — [predr.ag](https://predr.ag/blog/unsoundness-and-accidental-features-in-target-feature.md)
- memchr's dispatch model: with `std` enabled on x86_64, AVX2 is used when the CPU supports it at run time, otherwise SSE2; aarch64 and wasm32 SIMD paths need no `std`; SWAR fallback otherwise. — [BurntSushi/memchr](https://github.com/BurntSushi/memchr)
- rav1e detects x86 levels from the highest downwards (AVX-512 ICL, AVX-512, AVX2, SSE4.1, SSSE3, SSE2, then plain Rust); `RAV1E_CPU_TARGET` can select a level but is capped at what was detected. — [rav1e 0.8.1 cpu_features/x86.rs](https://docs.rs/crate/rav1e/latest/source/src/cpu_features/x86.rs)
- fearless_simd 0.7 (12 August 2026) notes SSE2 is baseline on x86_64 so it "can be assumed without runtime dispatch", and added an explicit `Sse2` level because the previous autovectorised fallback was slower when runtime dispatch is opted out. — [Linebender: fearless_simd v0.7](https://linebender.org/blog/fearless-simd-0-7/)

Floating point, determinism and "fast math"
- RFC 3514 specifies Rust's float semantics for `+ - * / %`, `abs`, `copysign`, `mul_add`, `sqrt`, casts and comparisons; NaN bit patterns may vary across targets, versions and compiler flags. — [RFC 3514](https://rust-lang.github.io/rfcs/3514-float-semantics.html)
- `mul_add` is a fused multiply-add with a single rounding (so it differs from `a * b + c`, which rounds twice); const `mul_add` for f32/f64 is stable since 1.94.0. — [std f64 source](https://git.dreamy.place/mirrors/rust/plain/library/std/src/f64.rs?h=1.87.0); [RELEASES.md](https://github.com/rust-lang/rust/blob/master/RELEASES.md)
- Float `algebraic_*` methods (add, sub, mul, div, rem), the opt-in per-operation relaxation, are stable since 1.98.0 (2026-08-20). — [RELEASES.md](https://github.com/rust-lang/rust/blob/master/RELEASES.md)
- Rapier's determinism contract is the clearest published model: by default it is "locally deterministic" (same machine, same version, same compiler); cross-platform determinism needs the `enhanced-determinism` feature, strict IEEE 754-2008 targets, and math functions such as sin/cos taken from a controlled implementation rather than the platform's. The feature cannot be combined with `simd8`, which changes lane width and "forms its own determinism domain"; the `parallel` feature can be combined because parallel results match sequential ones regardless of thread count. — [Rapier: Determinism](https://rapier.rs/docs/user_guides/rust/determinism/)
- Miri deliberately makes floating-point precision non-deterministic for some operations to expose code that depends on exact results. — [Ralf Jung, "What's new in Miri", 22 Dec 2025](https://ralfj.de/blog/2025/12/22/miri.html)

Allocation
- Perf-book: DHAT "precisely identifies hot allocation sites and their allocation rates"; rule of thumb, cutting 10 allocations per million instructions can yield roughly 1%. `Vec` grows 0, 4, 8, 16…; use `with_capacity`/`reserve`. `SmallVec<[T; N]>` is a drop-in that is "slightly slower for normal operations", so benchmark; `ArrayVec` when the maximum is known. Keep a "workhorse" collection outside the loop and `clear()` it; prefer `clone_from`; `Cow` to avoid allocating for the common borrowed case; reuse one `String` with `read_line` instead of `BufRead::lines`. — [perf-book: Heap Allocations](https://nnethercote.github.io/perf-book/heap-allocations.html)
- The `Allocator` trait, `Global`, `System`, and `Box::new_in` / `Vec::new_in` / `Vec::with_capacity_in` and related constructors were stabilised in Rust 1.100.0 (2026-11-12). — [Announcing Rust 1.100.0](https://blog.rust-lang.org/2026/11/12/Rust-1.100.0/)
- TigerStyle (as a style reference): "All memory must be statically allocated at startup. No memory may be dynamically allocated (or freed and reallocated) after initialization." — [TIGER_STYLE.md](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md)

Structure of hot code
- matklad, "Push Ifs Up And Fors Down" (2023): "If there's an `if` condition inside a function, consider if it could be moved to the caller instead"; "make operations on batches the base case, with a scalar version being a special case of a batched ones". Hoisting the `if` out of the `for` "removes a branch from the hot loop" and can unlock vectorisation and struct-of-arrays processing. — [matklad](https://matklad.github.io/2023/11/15/push-ifs-up-and-fors-down.html)
- Zed's rope optimisation (18 Nov 2024): replacing a per-character loop over a 128-byte chunk with `u128` bitmask indexes and `count_ones()`/`leading_zeros()` made `offset_to_point` "up to 70% faster"; the micro-benchmark went from about 57.0 ns to about 1.05 ns, and the authors note production gains are smaller than the micro-benchmark gap. — [Zed Decoded: Rope Optimizations, Part 1](https://zed.dev/blog/zed-decoded-rope-optimizations-part-1)

### Inferences
- For a bit-deterministic f64 grid engine, the Rapier contract maps directly: fix the SIMD lane width as part of the determinism domain (or prove lane-independence per kernel), make parallel results independent of thread count by construction, and keep `algebraic_*` and platform libm out of law kernels. Use `mul_add` either everywhere a given expression occurs or nowhere, in both the reference and the engine.
- Because adding a target feature is contagious (callers must enable it or go through `unsafe`), runtime dispatch belongs at one coarse boundary (per tile or per pass), with kernels written generically underneath; this is also what "push fors down" recommends.
- `target-cpu=native` is a per-machine build knob, not a house default: it helps only where the vectoriser finds work, and one measured case showed no significant gain for Rust.
- The 1.100 stabilisation of `Allocator` makes arena-backed `Vec`/`Box` usable on stable for scratch buffers, which narrows the gap to TigerStyle's "allocate at start-up" rule without custom containers.

### Gaps
- The full text of Shnatsel's "How to avoid bounds checks in Rust (without unsafe!)" (Jan 2023) and "The state of SIMD in Rust in 2025" could not be fetched (HTTP 403); measured bounds-check costs and the claim that float reductions do not autovectorise without reassociation are therefore not sourced here.
- Unverified recollection, no source captured: the std method docs for `chunks_exact` say the compiler "can often optimize the resulting code better" than with `chunks`; and Rust does not contract `a * b + c` to FMA by default. Both should be checked against doc.rust-lang.org before being stated as fact.
- No primary measurement was found isolating the effect of `&mut` noalias on vectorisation.
- No sourced guidance was collected on `#[repr(C, align(N))]`/cache-line alignment, on arena crates (e.g. bump allocators), or on measured BOLT gains for Rust binaries.
- `-C target-feature` ABI pitfalls (vector-passing ABI mismatches) were not covered by the sources read.

## 2. Zero-cost expressiveness (const generics, generic kernels, units, iteration styles, edition 2024) and warnings about over-abstraction

### Takeaway
Stable const generics remain "min": integer, `char` and `bool` parameters with no arithmetic on them; `generic_const_exprs` is described as dead and its replacement is still a prototype. The abstraction that carries real weight in exemplary numerical code is a trait over the scalar or SIMD level with a thin generic shell over non-generic or monomorphised kernels; experienced authors warn mainly about compile-time cost at crate boundaries and from proc macros.

### Cited Findings

Stable versus nightly snapshot (November 2026)
- Latest stable is Rust 1.100.0 (12 Nov 2026); 2026 releases ran 1.93.0 (22 Jan) through 1.100.0. — [Rust Blog index](https://blog.rust-lang.org/)
- Stable const generics: parameter types limited to integers, `char`, `bool`; arguments limited to `_`, a bare generic parameter, or an immediately evaluable expression; `Foo<T::ASSOC>` is not supported. Inferred const arguments (`_`) are stable since 1.89.0. — [Rust project goals 2026: Const Generics](https://goals.rust-lang.org/2026/const-generics.html); [RELEASES.md](https://github.com/rust-lang/rust/blob/master/RELEASES.md)
- Nightly only: `adt_const_params` (struct/enum const parameters) is "largely complete" and the 2026 goal is RFC then stabilisation, possibly via a `min_adt_const_params` subset; `min_generic_const_args` is a "working prototype"; "full" generic const args are not yet prototyped. The goal is accepted but unfunded and gives no dates. — [Rust project goals 2026: Const Generics](https://goals.rust-lang.org/2026/const-generics.html)
- `generic_const_exprs` had "broken or no stabilization path" and `min_generic_const_args` is its intended replacement; the rustc dev guide calls it "the now dead" feature (secondary summary of the dev guide). — [2024H2 goal: min_generic_const_arguments](https://rust-lang.github.io/rust-project-goals/2024h2/min_generic_const_arguments.html)
- `std::simd` (portable SIMD) is still nightly-only in 2026 (secondary). — [sesamedisk.com, Sept 2026](https://sesamedisk.com/rust-simd-support-2026/)
- Nightly-only compiler work announced in 2026 (title only): next-generation trait solver (21 Aug), next iteration of the borrow checker (4 Aug), parallel front end (16 Nov). — [Rust Blog index](https://blog.rust-lang.org/)
- Stabilised in 1.100.0: the never type `!`, the `Allocator` API, `Vec::from_fn`, `Box::map`. In 1.96.0: `assert_matches!`/`debug_assert_matches!`, new `core::range` types. In 1.95.0: `if let` guards. In 1.88.0: let chains (2024 edition), naked functions. In 1.86.0: trait upcasting. In 1.85.0: the 2024 edition and async closures. — [Announcing Rust 1.100.0](https://blog.rust-lang.org/2026/11/12/Rust-1.100.0/); [RELEASES.md](https://github.com/rust-lang/rust/blob/master/RELEASES.md)

Edition 2024 (stable since 1.85.0, 20 Feb 2025)
- The edition guide's landing page confirms RFC 3501 and release in 1.85.0. — [Edition Guide: Rust 2024](https://doc.rust-lang.org/edition-guide/rust-2024/index.html)

Generic kernels over scalar type and SIMD level
- faer (Sarah Quiñones El Kazdadi; JOSS paper) is generic over the scalar type, with native f32, f64, c32, c64 and pluggable user types; "For native types, `faer` uses explicit SIMD depending on the detected CPU features" (x86-64 and AArch64 NEON); parallelism uses Rayon; a lower-level API "gives the user more control over the memory allocation and multithreading settings". — [faer paper.md](https://github.com/sarah-ek/faer-rs/blob/main/paper.md)
- fearless_simd 1.0 (Linebender, by Shnatsel, 22 Sept 2026) targets three uses: autovectorisation with multiversioning, portable SIMD, and safe access to raw intrinsics. Algorithms can be written at the hardware's native width or a fixed width; a `kernel!` macro uses target-feature 1.1 to call most intrinsics without `unsafe`; a `#[simd]` macro handles multiversioning so users need not write `#[inline(always)]` by hand; swizzles and float `max` come in a "precise" variant identical on all platforms and a "fast" platform-dependent one. It includes a `std::simd` equivalent on stable and promises three years of security updates. No benchmark numbers are given. — [Linebender: Fearless SIMD v1.0](https://linebender.org/blog/fearless-simd-1-0/)
- fearless_simd 0.7: zero dependencies; a from-scratch release build of an empty dependent crate took 2 s on x86 (Zen 4) and 1 s on AArch64, because "most of the API is generic and emits no machine code until instantiated"; nightly `-Zthreads=8` roughly halves that. — [Linebender: fearless_simd v0.7](https://linebender.org/blog/fearless-simd-0-7/)
- (secondary) Shnatsel's 2026 SIMD survey compares `std::simd`, `fearless_simd`, `wide`, `pulp` and `macerator`, concluding that autovectorisation remains unreliable, `std::simd` is nightly-only and incomplete, and fearless_simd is the most complete all-in-one option; note the survey author maintains fearless_simd. — [zeli.app summary](https://zeli.app/story/49844629)
- Divan can benchmark one generic function across `types = [...]` and `consts = [...]`, which suits kernels written once over f32/f64 or over a const lane count. — [Nikolai Vazquez: Divan](https://nikolaivazquez.com/blog/divan/)

Units of measure
- `uom` 0.38.0 (rustc 1.68+) provides "type-safe zero-cost dimensional analysis": quantities are normalised to base units (1 cm is stored as 0.01 m), storage types include f32/f64, integers and rationals, and adding a length to a time is a compile-time E0308. Documented limits: normalisation can make values unrepresentable or imprecise, and `autoconvert` exists because zero-cost code is not generated for non-float storage types. — [uom docs](https://docs.rs/uom/latest/uom/)
- TigerStyle's lighter convention: "Add units or qualifiers to variable names" and "put the units or qualifiers last, sorted by descending significance". — [TIGER_STYLE.md](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md)

Internal versus external iteration, lending iterators
- std docs on `Iterator::for_each`: "In some cases `for_each` may also be faster than a loop, because it will use internal iteration on adapters like `Chain`", though a `for` loop is generally more idiomatic. — [std: Iterator](https://doc.rust-lang.org/std/iter/trait.Iterator.html)
- Bevy 0.5 measured `for_each` query iteration at roughly 1.5–3x faster for fragmented iteration and roughly 1.2x for unfragmented, compared with external iteration. — [Bevy 0.5](https://bevy.org/news/bevy-0-5/)
- GATs are stable since 1.65 and make lending iterators expressible, but std has no `LendingIterator`; internals discussion expects any std move to be "add LendingIterator" rather than change `Iterator`, and a lending iterator cannot in general be `.collect()`ed. Unblocking lending iteration was a 2025H2 project goal targeting stabilisation-readiness in 2026; outcome not confirmed. — [internals.rust-lang.org](https://internals.rust-lang.org/t/do-we-prepare-to-change-type-output-in-the-standard-library-to-gat/19259); [users.rust-lang.org](https://users.rust-lang.org/t/why-not-make-iterator-lending-in-2024-edition/108855); [Rust project goals](https://rust-lang.github.io/rust-project-goals/print.html)
- In the laser-plasma rewrite, "iterators and closures were found to have low overhead", and parallelising with Rayon changed or added 67 source lines. — [arXiv:2410.19146](https://arxiv.org/html/2410.19146v1)

Warnings about over-abstraction and compile times
- matklad, "Fast Rust Builds": do not put generic code at crate boundaries; make generic interfaces thin wrappers that delegate to a non-generic inner function; "Prefer `&dyn Fn()` over `impl Fn()` by default"; use "generic, inline hotpath; concrete, outline coldpath"; inspect instantiations with `cargo llvm-lines`; use proc macros "only where they pull their weight" because `syn` is slow and blocks dependants; keep serialisation "at the boundary of the system, in the leaf crates". — [matklad: Fast Rust Builds](https://matklad.github.io/2021/09/04/fast-rust-builds.html)
- Nethercote (Dec 2025): macro expansion nearly quadrupled `bevy_ui`'s code size, mostly from `#[derive(Reflect)]`; trimming the generated code shrank `bevy_window`'s by 39%, cut `cargo check` wall-time 16% and peak memory 5%. Lesson: generating less code at the source beats relying on later passes to remove it. The nightly `-Zmacro-stats` flag measures this. — [Nethercote, Dec 2025](https://nnethercote.github.io/2025/12/05/how-to-speed-up-the-rust-compiler-in-december-2025.html)
- DataFusion's SIGMOD 2024 paper argues that a modular, extensible engine need not sacrifice performance ("it is possible to create a modular and extensive query engine without sacrificing performance"). — [DataFusion 34.0.0 post](https://datafusion.apache.org/blog/2024/01/19/datafusion-34.0.0/)

### Inferences
- With stable const generics unable to do arithmetic on parameters, lane counts and tile sizes should be plain `const N: usize` parameters or associated types on a "level" trait, not computed from other constants; designs needing `[T; N * M]` should use slices plus `as_chunks`.
- A house `Real`/`Lanes` trait in the style of faer or fearless_simd gives one kernel source for several widths; the cost is monomorphised copies, so keep those kernels inside one crate and expose a non-generic façade, as matklad recommends.
- For this project the "precise versus fast" split in fearless_simd is the relevant design signal: portable-SIMD operations are not automatically bit-identical across platforms unless the precise variants are chosen.
- Internal iteration ("for each tile, call this closure") has documented speed advantages for composite traversals and is the natural shape for tile scheduling; external iterators remain fine for simple slices.

### Gaps
- The individual pages of the 2024 edition guide were not read; the list of edition changes (RPIT capture rules, `unsafe extern`, `unsafe_op_in_unsafe_fn` warn-by-default, `static mut` reference denial, resolver v3, tail-expression temporary scope) is not sourced here beyond the landing page and should be taken from the guide directly.
- No sourced material was found on compile-time or error-message costs of `uom` versus `dimensioned` versus plain newtypes, on `num-traits`, or on typestate/builder patterns.
- `pulp`'s current design and version were not verified from a primary source; the 2026 SIMD survey was only seen through secondary summaries.

## 3. `unsafe` discipline: guidelines, tools and confinement

### Takeaway
The convention is settled (a `SAFETY:` comment on every block, a `# Safety` section on every unsafe function, one unsafe operation per block) and the tooling is layered by cost: `cargo careful` and sanitizers on everything, Miri on the pure-Rust core (now including SSE2–AVX2 intrinsics), loom or Shuttle for concurrency, and Kani for bounded proofs. Exemplary crates confine `unsafe` to a few audited building blocks and wrap them in safe APIs.

### Cited Findings

Conventions
- The std developer guide requires that "each `unsafe` block should have a `SAFETY:` comment explaining why the block is safe", naming the invariants relied upon; unsafe functions carry a `# Safety` doc section; in a safe function the comment may rely only on "properly constructed types and values"; the `unsafe_op_in_unsafe_fn` lint is active in std so each unsafe operation in an `unsafe fn` gets its own block. — [std-dev-guide: Safety comments](https://std-dev-guide.rust-lang.org/policy/safety-comments.html)
- Rust 1.89 documentation notes that an `unsafe fn` in a trait impl must use the trait's safety contract or a weaker one (prompted by the target-feature unsoundness report). — [predr.ag](https://predr.ag/blog/unsoundness-and-accidental-features-in-target-feature.md)
- Recent stable APIs that reduce raw-pointer boilerplate: `UnsafeCell::as_ref_unchecked`/`as_mut_unchecked` (1.100.0), raw pointer `as_ref_unchecked`/`as_mut_unchecked` (1.95.0), `MaybeUninit` slice helpers (1.93.0), `&raw` borrows of union fields in safe code (1.92.0). — [RELEASES.md](https://github.com/rust-lang/rust/blob/master/RELEASES.md)

Miri
- Detects out-of-bounds and use-after-free, uninitialised data, misaligned accesses, invalid values, data races and some weak-memory effects, leaks, and (experimentally) Stacked Borrows or Tree Borrows violations. It cannot prove soundness; it reports UB only for the executions it runs. — [Miri README](https://github.com/rust-lang/miri/blob/master/README.md)
- Flags: `-Zmiri-many-seeds` (default range 0..64, "can be quite slow"), `-Zmiri-tree-borrows`, `-Zmiri-strict-provenance`, `-Zmiri-deterministic-concurrency`, `-Zmiri-disable-isolation`, `-Zmiri-native-lib` (experimental FFI, Unix only). Cross-interpretation works from any host, e.g. `cargo miri test --target s390x-unknown-linux-gnu` for big-endian. All Tier 1 targets are supported. — [Miri README](https://github.com/rust-lang/miri/blob/master/README.md)
- As of December 2025 Miri supports Intel vendor intrinsics "from SSE2 through AVX2, plus some AVX-512"; AVX-512 coverage is partial because there are too many instructions. The README says to enable features with `RUSTFLAGS="-Ctarget-feature=+avx512f"`, which also tells Miri the virtual CPU has them. — [Ralf Jung, 22 Dec 2025](https://ralfj.de/blog/2025/12/22/miri.html); [Trifecta Tech: Emulating avx-512 intrinsics in Miri](https://trifectatech.org/blog/emulating-avx-512-intrinsics-in-miri/); [Miri README](https://github.com/rust-lang/miri/blob/master/README.md)
- Concurrency in Miri: weak-memory and data-race checking moved to C++20 semantics; the scheduler is now fully non-deterministic rather than round-robin; GenMC integration (exhaustive enumeration for bounded concurrent programs) is experimental, slow, and needs a custom build. The README still recommends loom for complex atomic code. — [Ralf Jung, 22 Dec 2025](https://ralfj.de/blog/2025/12/22/miri.html); [Miri GenMC doc](https://rust.googlesource.com/rust/+/1f2d7db11215fcbf34f82a2a5f910e09edf1176f/src/tools/miri/doc/genmc.md)
- "Miri: Practical Undefined Behavior Detection for Rust" was accepted to POPL 2026; the stated aim is to find "all de-facto Undefined Behavior in deterministic Rust programs". — [Ralf Jung, 22 Dec 2025](https://ralfj.de/blog/2025/12/22/miri.html)
- Operational note: nextest runs each test in its own process, which can parallelise Miri runs, but Miri recompiles the test crate per test. A Rust Blog post of 21 Sept 2026 is titled "GitHub Actions leaking secrets when Miri output is cached" (title only). — [Miri README](https://github.com/rust-lang/miri/blob/master/README.md); [Rust Blog index](https://blog.rust-lang.org/)

Cheaper dynamic checks
- `cargo careful` (Ralf Jung) builds std with debug assertions: alignment and non-null checks in `ptr.read()`/`ptr.write()`, extra collection consistency checks, stricter `mem::zeroed` checks, extra const-eval UB checks. Miri "catches far more" UB, but cargo-careful works on all code including C FFI and runs much faster. Sanitizers are experimental via `-Zcareful-sanitizer=<name>` (AddressSanitizer by default). Requires nightly. — [RalfJung/cargo-careful](https://github.com/RalfJung/cargo-careful)

Concurrency testing
- Shuttle (AWS Labs) does randomised schedule testing with deterministic replay; it "is not sound (a passing Shuttle test does not prove the code is correct)" but scales to much larger tests than Loom, which aims for exhaustive exploration. Its README example reports catching a race with "over 99.9999%" probability in 100 iterations and cites the PCT scheduler paper. — [awslabs/shuttle](https://github.com/awslabs/shuttle)

Model checking and fuzzing
- Kani (AWS) compiles proof harnesses from MIR to CBMC; it supports contracts, loop contracts and stubbing; in the Rust standard library verification campaign over 16,000 harnesses are verified per code change (arXiv 1 July 2026; ASE 2026 industry track). — [arXiv:2607.01504](https://arxiv.org/abs/2607.01504); [model-checking/verify-rust-std](https://github.com/model-checking/verify-rust-std)
- memchr justifies its test strategy by "the pervasive use of `unsafe`": hand-written tests, exhaustive-style tests over branches and offsets, property tests with quickcheck, fuzzing with cargo fuzz, and benchmarks that also run as tests. — [BurntSushi/memchr](https://github.com/BurntSushi/memchr)
- matklad, "How to Test": property-based ("Generate the input at random and verify that the output makes sense"), exhaustive for small domains, coverage-guided fuzzing, and structured fuzzing with `arbitrary`. — [matklad: How to Test](https://matklad.github.io/2021/05/31/how-to-test.html)

Confinement
- fearless_simd 1.0 rests its safety on two small building blocks (the `kernel!` macro and a safe-transmute module inspired by bytemuck and zerocopy): "If both are memory-safe, the rest of the codebase is memory-safe"; the author says other SIMD crates contain several thousand `unsafe` blocks. — [Linebender: Fearless SIMD v1.0](https://linebender.org/blog/fearless-simd-1-0/)
- zerocopy (maintained by Google engineers) handles the unsafe casting so callers need not, and tests soundness with Miri and Kani; bytemuck's README says it is "full of unsafe code" and plans to move to the language's Safe Transmute mechanism once stabilised. Project Safe Transmute is an official Rust initiative but ecosystem crates remain necessary "for the foreseeable future". — [google/zerocopy](https://github.com/google/zerocopy); [bytemuck README](https://docs.rs/crate/bytemuck/1.25.0/source/README.md)
- uv uses zero-copy deserialisation (data on disk in in-memory layout, read by pointer cast); Charlie Marsh notes it is unsafe, so validation checks are applied. — [Jane Street tech talk: uv](https://www.janestreet.com/tech-talks/uv-an-extremely-fast-python-package-manager/)
- TigerStyle on assertions as the complementary safety net: "The assertion density of the code must average a minimum of two assertions per function"; "Assertions detect programmer errors". — [TIGER_STYLE.md](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md)

### Inferences
- A workable ladder for a small team: `#![forbid(unsafe_code)]` in every crate except one or two "kernel" crates; in those, `SAFETY:` comments enforced by lint, `cargo careful` on the full test suite, Miri on the scalar and SSE2–AVX2 paths (AVX-512 and NEON kernels fall partly outside Miri and need differential tests against the scalar path), and Shuttle or loom only if hand-written synchronisation appears.
- Since Miri perturbs float precision for some operations, bit-exact comparison tests should be excluded from or tolerant under Miri, with Miri used for memory and aliasing errors only.
- Differential testing of every SIMD level against the scalar reference is the practical substitute for tool coverage where intrinsics are not emulated.

### Gaps
- The Rustonomicon and the unsafe-code-guidelines repository were not read in this session; nothing here quotes them.
- No sourced detail on the exact Clippy lint names for safety comments, on TSan/ASan usage with Rust beyond cargo-careful's flag, on `loom` internals, on `bolero`, or on `proptest` (only quickcheck was cited).
- No slowdown figures for Miri were found in the sources read.
- Whether Miri emulates NEON intrinsics was not established.
- No source was found describing per-crate `#![forbid(unsafe_code)]` policies in the named exemplar projects.

## 4. Benchmarking, profiling and regression control

### Takeaway
Wall time is what matters but is too noisy for gating; the established answer is to gate on instruction counts (Callgrind-based Gungraun, formerly iai-callgrind, or CodSpeed's simulation mode) or on paired A/B comparison (Tango), and to keep wall-time benches (Criterion, Divan) for understanding. Allocation counts can be asserted in tests with dhat-rs or Divan's `AllocProfiler`; codegen is checked by reading assembly with `cargo-show-asm` and LLVM's vectoriser remarks.

### Cited Findings

Principles
- Perf-book: "Wall-time is an obvious choice in many cases because it corresponds to what users perceive" but "it can suffer from high variance"; "tiny changes in memory layout can cause significant but ephemeral performance fluctuations"; cycles or instruction counts "may be a reasonable alternative". Use realistic workloads; "Mediocre benchmarking is far better than no benchmarking." — [perf-book: Benchmarking](https://nnethercote.github.io/perf-book/benchmarking.html)
- Nethercote (Dec 2025) on rustc-perf practice: metrics are icount, cycles and wall-time; icounts and cycles usually track wall-time, but the LLVM 21 upgrade was an exception (mean icount -1.70%, cycles -0.90%, wall-time +0.26%). A change of benchmarking hardware in July 2025 alone cut wall-times about 20%, so results are reported per machine period. Many wins were small targeted fast paths (e.g. more than 4% icount in the best cases from one `VecCache` fast path; 30–38% on a stress test from a `format_args!` redesign). — [Nethercote, Dec 2025](https://nnethercote.github.io/2025/12/05/how-to-speed-up-the-rust-compiler-in-december-2025.html)
- BurntSushi's ripgrep methodology: each command run three times as warm-up, then ten timed runs, reported as mean ± standard deviation, with hardware stated; he concedes ten samples may be insufficient, that the benchmarks are "curated" and "therefore also biased", and lists cases where other tools win. — [burntsushi.net/ripgrep](https://burntsushi.net/ripgrep/)
- matklad: track CI time itself as a metric; each merged PR doubles as a standardised build benchmark. — [matklad: Fast Rust Builds](https://matklad.github.io/2021/09/04/fast-rust-builds.html)

Harnesses
- Perf-book's current list: built-in `#[bench]` (nightly only), Criterion and Divan ("more sophisticated alternatives"), Hyperfine (general purpose), Bencher (continuous benchmarking on CI), Gungraun ("`cargo bench` integration with high-precision measurements"), and rustc-perf as a custom harness. — [perf-book: Benchmarking](https://nnethercote.github.io/perf-book/benchmarking.html)
- Gungraun is the renamed successor of iai-callgrind (crate 0.19.4; runner binary `gungraun-runner`); it uses Callgrind and other Valgrind tools for consistent measurements suited to CI; rust-lang/compiler-builtins migrated to it; a `setup-gungraun` GitHub Action installs runner and Valgrind on Linux. Its docs say it cannot help much if wall-clock times are needed. — [gungraun on docs.rs](https://docs.rs/crate/gungraun/); [Gungraun guide](https://gungraun.github.io/gungraun/latest/html/print.html); [compiler-builtins PR #1033](https://github.com/rust-lang/compiler-builtins/pull/1033/files)
- Divan (Nikolai Vazquez, announced 4 Oct 2023): `#[divan::bench]` registered like `#[test]`; generic benches over `types` and `consts`; `AllocProfiler` as global allocator reports allocation counts and bytes (since 0.1.6); `threads` option for contention; optional TSC timer. Sample size is chosen by doubling iterations until a sample lasts at least 100x timer precision (about 41 ns on an M1 Mac), following Chen and Revels, "Robust Benchmarking in Noisy Environments". — [Divan announcement](https://nikolaivazquez.com/blog/divan/)
- Tango (Denis Bazhenov) does paired benchmarking: baseline and candidate run interleaved in one process; designed "to detect a 1% change in performance within just 1 second" in at least 9 of 10 runs; default noise threshold 0.5%; `--fail-fast` stops on the first significant regression; comparing against a previous build needs `cargo-export`. README examples use `tango-bench = "0.9.0"`; the project describes itself as early-stage. — [bazhenov/tango](https://github.com/bazhenov/tango)
- CodSpeed's Rust integration provides compat layers for criterion, divan and bencher (codspeed-rust 4.7.0); "walltime" mode measures real time including I/O and threads and is meant for CodSpeed's dedicated runners; simulation mode runs under Valgrind. A "<1% variance" claim for simulation mode was seen only in an unofficial summary. astral-sh/uv has a CodSpeed dashboard. — [codspeed crate source](https://docs.rs/crate/codspeed/4.5.0/source/src/walltime_results.rs); [CodSpeed: codspeed-rust](https://app.codspeed.io/CodSpeedHQ/codspeed-rust); [CodSpeed: astral-sh/uv](https://codspeed.io/astral-sh/uv/branches/konsti%2Fcargo-fast-build)
- memchr benchmarks with `rebar` and publishes geometric-mean speed ratios (memchr 1.03 vs std 6.50 for prebuilt searchers on 53 benchmarks, 2023-08-26 data); its benchmarks also run as tests. — [BurntSushi/memchr](https://github.com/BurntSushi/memchr)

Allocations
- Perf-book: use dhat-rs's heap usage testing "to write tests that confirm code snippets allocate the expected amount of memory"; DHAT also locates hot `memcpy` calls. — [perf-book: Heap Allocations](https://nnethercote.github.io/perf-book/heap-allocations.html); [perf-book: Profiling](https://nnethercote.github.io/perf-book/profiling.html)

Profilers
- Perf-book list: perf (hardware counters; view in Hotspot or Firefox Profiler), Instruments (macOS), VTune, AMD µProf, samply (Mac, Linux, Windows; Firefox Profiler UI), flamegraph (perf or DTrace), Cachegrind/Callgrind (instruction counts plus simulated cache and branch data), DHAT, dhat-rs, heaptrack and bytehound, `counts` (ad hoc `eprintln!` profiling), Coz (causal profiling). — [perf-book: Profiling](https://nnethercote.github.io/perf-book/profiling.html)
- Settings for profiling: `[profile.release] debug = "line-tables-only"`; `-C force-frame-pointers=yes`; `-C symbol-mangling-version=v0` if demangling fails. — [perf-book: Profiling](https://nnethercote.github.io/perf-book/profiling.html)
- Example of hardware-counter evidence: the laser-plasma comparison used perf to show the C++ build used about 1.79x the cycles, 2.69x the L1d loads and 4.23x the branches of the Rust build. — [arXiv:2410.19146](https://arxiv.org/html/2410.19146v1)

Inspecting codegen and vectorisation
- `cargo-show-asm` is the tool the Bounds Check Cookbook uses to confirm a check is gone. — [Shnatsel/bounds-check-cookbook](https://github.com/Shnatsel/bounds-check-cookbook)
- LLVM remarks can be passed through rustc with `-Cllvm-args=-pass-remarks-missed='.*'` (with `-C opt-level=3`); LLVM documents the equivalent `-Rpass=loop-vectorize` / `-Rpass-missed=loop-vectorize` for clang (secondary for the rustc spelling). — [LLVM: Auto-Vectorization](https://www.llvm.org/docs/Vectorizers.html); [blog example](https://rss.boorghani.com/?p=311649)
- Advice from a Rust forum regular: read the LLVM IR rather than assembly, because vectorised loops appear as a `vector.body` block. — [users.rust-lang.org](https://users.rust-lang.org/t/rust-auto-vectorisation-difference/77518/2)

### Inferences
- A two-tier scheme fits a small team with automated checks: (1) deterministic gates in CI on instruction counts (Gungraun) and allocation counts (dhat-rs assertions: "this step allocates zero bytes"), which are stable on shared runners; (2) wall-time and cache behaviour measured on a named local machine with Divan or Tango, recorded per machine as rustc-perf does.
- Instruction counts miss memory-bandwidth and cache effects, which dominate large-grid stencils; Callgrind's simulated cache data and `perf stat` counters on real hardware are the complementary evidence, and the LLVM 21 icount/wall-time divergence shows why icount alone cannot be the acceptance criterion.
- A vectorisation regression test can be mechanical: build a kernel with remarks enabled and fail if a named loop reports "not vectorized", or assert on `cargo-show-asm` output for packed instructions.

### Gaps
- No sourced material was collected on `tracy`, `puffin`, `stats_alloc`, counting allocators beyond Divan's, Bencher's current feature set, or Compiler Explorer workflow.
- CodSpeed's variance figures and pricing were not verified from official documentation.
- Current versions of Criterion and Divan were not verified (Divan's post covers 0.1.x).
- No source read gives a recipe specifically for measuring memory bandwidth in Rust programs.

## 5. Build and test infrastructure for a small team

### Takeaway
matklad's recipe remains the reference: a flat `crates/` workspace under a virtual manifest, automation in Rust via `cargo xtask`, one integration-test binary per crate, a wide rather than deep crate graph, and CI that caches dependencies only. Around it, 2025–2026 brought lld as the default Linux linker (1.90), a relocatable `build-dir` (1.91, new layout in 1.100), arm64 hosted runners, and nextest as the usual test runner; Cranelift and the parallel front end are still nightly-only.

### Cited Findings

Workspace layout and layering (matklad)
- "for projects in between ten thousand and one million lines of code, the flat layout makes the most sense": every crate one level under `crates/`; "Make the root of the workspace a virtual manifest"; folder name equals crate name; `version = "0.0.0"` for unpublished internal crates; published crates in a separate `libs/` so it is easy to check that `libs/` does not depend on `crates/`; write automation in Rust in a dedicated crate. — [matklad: Large Rust Workspaces](https://matklad.github.io/2021/08/22/large-rust-workspaces.html)
- Crate graph shape: prefer wide over chained; "a common vocabulary crate, a number of independent features, and a leaf crate to tie everything together"; focus on which crates a crate does not transitively depend on. — [matklad: Fast Rust Builds](https://matklad.github.io/2021/09/04/fast-rust-builds.html)
- ARCHITECTURE.md: keep it short, "only specify things that are unlikely to frequently change", "Explicitly call-out architectural invariants", point out layer boundaries, revisit a couple of times a year instead of synchronising with code. — [matklad: ARCHITECTURE.md](https://matklad.github.io/2021/02/06/ARCHITECTURE.md.html)

xtask
- `cargo xtask` is "a way to add free-form automation to a Rust project, a-la `make`, `npm run` or bespoke bash scripts", enabled by `[alias] xtask = "run --package xtask --"` in `.cargo/config.toml`. Benefits: needs only cargo and rustc, cross-platform. Limits: no hook into stock `cargo build`; project-local. Users include rust-analyzer, helix, bootc and cargo itself. — [matklad/cargo-xtask](https://github.com/matklad/cargo-xtask)
- TigerBeetle states the same idea for Zig: "instead of `scripts/*.sh`, write `scripts/*.zig`". — [TIGER_STYLE.md](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md)

Test organisation
- "large projects should have only one integration test crate with several modules" (`tests/it/main.rs`), because each file in `tests/` is a separately linked binary run sequentially. Measured: consolidating Cargo's own integration tests cut test-suite compile time 3x and disk artefacts 5x; another project went from 20 s to 13 s. For internal libraries prefer unit tests in `src/tests.rs`; set `doctest = false` for large internal crates; use `#[cfg(test)] mod tests;` in a separate file so editing tests does not recompile the library. — [matklad: Delete Cargo Integration Tests](https://matklad.github.io/2021/02/27/delete-cargo-integration-tests.html)
- "How to Test": "test features not code"; route tests through one `check` helper so API changes touch one place; data-driven and expect/snapshot tests (insta, expect-test); sans-IO ("Let the caller do input and output, and let the callee do compute"); gate slow tests behind an environment variable, not conditional compilation; print each test's time; litmus test "Can you re-use the test suite if your entire software is replaced with an opaque neural network?"; cross-check against a simple reference implementation. — [matklad: How to Test](https://matklad.github.io/2021/05/31/how-to-test.html)
- cargo-nextest: "up to 3x faster than `cargo test`", process-per-test, retries, partitioning across CI workers, build archiving and reuse, JUnit output, test groups, slow-test timeouts, leak detection, profiles; doctests unsupported (run `cargo test --doc`). Versions 0.9.125–0.9.149 are affected by advisory GHSA-vc25-qg58-w57c; use 0.9.150 or later. — [nexte.st](https://nexte.st/)

CI and caching
- matklad: a reasonably optimised 200k-line project should take "about 10 minutes of CI on GitHub actions"; cache third-party dependencies but not the project's own crates (e.g. Swatinem/rust-cache); disable incremental compilation and debuginfo in CI; put `-D warnings` in `RUSTFLAGS` rather than `#![deny(warnings)]`; split `cargo test --no-run` from `cargo test`; use a merge queue so main always passes. — [matklad: Fast Rust Builds](https://matklad.github.io/2021/09/04/fast-rust-builds.html)
- sccache stores artefacts in content-addressed storage and suits ephemeral runners, but "incrementally compiled crates cannot be cached", so projects set `CARGO_INCREMENTAL=0` with it; network overhead is a cost. — [depot.dev: sccache in GitHub Actions](https://depot.dev/blog/sccache-in-github-actions); [Earthly: Incremental Rust builds in CI](https://earthly.dev/blog/incremental-rust-builds/)
- cargo-hakari's workspace-hack crate prevents feature-set differences from forcing rebuilds; its own benchmark on one moderately large workspace shows about a 20% total reduction; costs are a slower first build and more complex publishing. — [cargo-hakari: about](https://docs.rs/cargo-hakari/latest/cargo_hakari/about/index.html)
- GitHub-hosted arm64 runners: generally available and free for public repositories since 7 Aug 2025 (labels such as `ubuntu-24.04-arm`, four vCPUs); standard arm64 Linux and Windows runners available in private repositories since 29 Jan 2026 (two vCPUs, counted against plan minutes). — [GitHub changelog 2025-08-07](https://github.blog/changelog/2025-08-07-arm64-hosted-runners-for-public-repositories-are-now-generally-available/); [GitHub changelog 2026-01-29](https://github.blog/changelog/2026-01-29-arm64-standard-runners-are-now-available-in-private-repositories)

Linkers, back ends, build directories
- lld is the default linker on `x86_64-unknown-linux-gnu` since Rust 1.90.0 (2025-09-18); not yet default on Windows; mold "is often faster than lld" (Linux only); wild "may be even faster than mold, but it is less mature" (Linux only); macOS's system linker is already fast. — [RELEASES.md](https://github.com/rust-lang/rust/blob/master/RELEASES.md); [perf-book: Build Configuration](https://nnethercote.github.io/perf-book/build-configuration.html)
- Dev-profile debuginfo: `debug = false` can speed dev builds "by as much as 20-40%"; `debug = "line-tables-only"` keeps most of the benefit. — [perf-book: Build Configuration](https://nnethercote.github.io/perf-book/build-configuration.html)
- Nightly only: the parallel front end (`-Zthreads=8`; best cases "up to 50%" faster) and the Cranelift back end (`-Zcodegen-backend=cranelift`, component `rustc-codegen-cranelift-preview`; lower-quality code, for dev builds). — [perf-book: Build Configuration](https://nnethercote.github.io/perf-book/build-configuration.html)
- Cranelift status: the 2025H2 goal said most large projects hit one or two missing features; the 2026 goal targets a 2x speed-up inside the back end; one February 2026 local benchmark had an incremental build of Zed about 5% faster than LLVM with debuginfo off. — [2025H2 goal: production-ready Cranelift](https://goals.rust-lang.org/2025h2/production-ready-cranelift.html); [2026 goal: improve cg_clif performance](https://rust-lang.github.io/rust-project-goals/2026/improve-cg_clif-performance.html)
- Cargo: `build.build-dir` stable since 1.91.0 (2025-10-30); automatic cache garbage collection since 1.88.0; 1.100.0 adds the new build-dir layout, unused-dependency reporting under `[lints.cargo]`, and `global-min-publish-age` dependency cool-downs. — [RELEASES.md](https://github.com/rust-lang/rust/blob/master/RELEASES.md); [Announcing Rust 1.100.0](https://blog.rust-lang.org/2026/11/12/Rust-1.100.0/)
- Compile-time diagnosis: `cargo build --timings` for per-crate times and `cargo llvm-lines` for generic bloat. — [matklad: Fast Rust Builds](https://matklad.github.io/2021/09/04/fast-rust-builds.html)

Supply chain
- matklad: read `Cargo.lock`, not `Cargo.toml`, and ask what each dependency solves. — [matklad: Fast Rust Builds](https://matklad.github.io/2021/09/04/fast-rust-builds.html)
- cargo-deny enforces machine-readable policy (advisories, licences, bans, sources); cargo-vet records human audits and is "a significant organizational commitment"; guides describe them as complementary (secondary). — [codercops guide, 2026](https://blog.codercops.com/blog/cargo-dependency-audit-supply-chain-guide-2026)
- 2026 context (title only): "Supply chain attack on arrayref" (20 Aug 2026) and "Be alert: targeted attacks on prominent Rustaceans" (17 Sept 2026). — [Rust Blog index](https://blog.rust-lang.org/)
- TigerBeetle's extreme: "a 'zero dependencies' policy, apart from the Zig toolchain". — [TIGER_STYLE.md](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md)

### Inferences
- On macOS (this team's development platform) the linker advice is moot; the levers are crate-graph width, one test binary per crate, `debug = "line-tables-only"`, and keeping proc macros and generics off crate boundaries.
- An `xtask` crate is the natural home for the automated checks this team relies on: running both backends, the differential tests, instruction-count gates, the vectorisation check, and `cargo deny`.
- With arm64 runners now standard, an x86_64 plus aarch64 CI matrix is cheap, and it is the direct test of cross-architecture bit-identity.
- The 1.100 `global-min-publish-age` setting is a low-effort supply-chain control for a small team that cannot afford cargo-vet audits.

### Gaps
- Shared target directories across git worktrees, `rust-toolchain.toml` pinning practice, and cross-compilation tooling were not covered by any source read; `build.build-dir` is cited but no guidance on sharing it between worktrees was found.
- The index post of matklad's "One Hundred Thousand Lines of Rust" series was not fetched; the series' individual posts cited above were.
- wild's 2026 status (including macOS support) was not searched; cargo-vet's current version was not verified.
- The body of the 16 Nov 2026 "Enabling parallel frontend on nightly" post was not read.

## 6. Exemplars and the practices they credit

### Takeaway
The recurring pattern is data laid out for batch processing (columns, tables, chunks with summaries), explicit SIMD with runtime level selection behind a small safe surface, parallelism whose results do not depend on scheduling, and benchmarks that the authors publish with their caveats. TigerStyle adds the discipline layer: limits on everything, assertions as executable documentation, static allocation and deterministic simulation.

### Cited Findings

Polars, Arrow and DataFusion
- Polars' new streaming engine was "built on research like Morsel-Driven Parallelism"; on the PDS-H benchmark it is shown 3x–7x faster than the in-memory engine, with the advantage growing with data size; unsupported query parts silently fall back to the in-memory engine. In the year to 3 Dec 2025 Polars shipped 37 releases and merged 2,323 PRs. — [Polars in Aggregate, Dec 2025](https://pola.rs/posts/polars-in-aggregate-dec25)
- (secondary, 2024 forum comment by Polars developers) the design combines morsel-driven parallelism with Rust async, "where we let rustc deal with the complexity of compiling the state machines". — [r/rust thread mirror](https://redlib.hackliberty.org/r/rust/comments/1dsqb90/python_polars_10_is_released/lb4zvp0/?context=3)
- DataFusion (SIGMOD 2024, "Apache Arrow DataFusion: A Fast, Embeddable, Modular Analytic Query Engine") argues modularity and performance are compatible; Andrew Lamb's lessons include that the compiler's memory-safety enforcement reduces reliance on code review, and that reviewer bandwidth is the scarcest resource. — [DataFusion 34.0.0 post](https://datafusion.apache.org/blog/2024/01/19/datafusion-34.0.0/); [Lamb, BU seminar slides, Oct 2024](https://midas.bu.edu/assets/slides/andrew_lamb_slides.pdf)

ripgrep, memchr, regex
- ripgrep's speed is credited to algorithmic choices around SIMD: it will "guess the 'rarest' byte in a literal, and use `memchr` on that"; extracts prefix, suffix and inner literals; uses the Teddy multi-pattern SIMD algorithm; builds UTF-8 decoding into the DFA; chooses between memory maps and buffers by workload (mmap about 25% faster on one large file, slower on many small files: 0.397 vs 0.156). — [burntsushi.net/ripgrep](https://burntsushi.net/ripgrep/)
- memchr argues for itself against std on API design (reusable searchers), SIMD (std's `core` implementation is limited to SSE2), and input types (`&[u8]`); it uses Rabin-Karp for tiny haystacks, generic SIMD with frequency-based byte selection for small needles, and Two-Way with a self-disabling prefilter otherwise. MSRV 1.61. — [BurntSushi/memchr](https://github.com/BurntSushi/memchr)

rav1e
- rav1e models CPU capability as an ordered `CpuFeatureLevel` enum (x86: SSE2 up to AVX-512 ICL; aarch64: RUST and NEON) with an environment override capped at the detected level. — [rav1e cpu_features/x86.rs](https://docs.rs/crate/rav1e/latest/source/src/cpu_features/x86.rs); [rav1e cpu_features/aarch64.rs](https://docs.rs/crate/rav1e/latest/source/src/cpu_features/aarch64.rs)

faer
- Generic over scalar type with explicit SIMD per detected CPU features, Rayon for parallelism, and a low-level API exposing allocation and threading control; published benchmark tables (author's own machine, i5-11400, f64 column-major) compare against Eigen and ndarray with OpenBLAS, with results varying by matrix size. — [faer paper.md](https://github.com/sarah-ek/faer-rs/blob/main/paper.md); [faer 0.6.0 README mirror](https://crates-io.ganymede-static.progval.net/crates/faer/0.6.0)

Bevy ECS
- Archetype tables give "fast and cache-friendly" iteration but costly add/remove; sparse sets give constant-time add/remove but slower, indirect iteration. Bevy uses tables by default with opt-in sparse sets per component, an archetype graph to cheapen archetype moves, and stateful queries that cache archetype matches so query cost no longer grows with archetype count. — [Bevy 0.5](https://bevy.org/news/bevy-0-5/)
- Systems run in parallel by default; conflicts are derived from the data each system declares; unspecified order between systems touching the same data makes results order-dependent, so ambiguity detection reports such pairs. Change detection uses a world tick rather than a per-frame flag so it does not depend on system order. — [Bevy 0.5](https://bevy.org/news/bevy-0-5/)

Rapier
- Publishes an explicit determinism contract (see section 1), including that parallel results equal sequential results regardless of thread count and that changing SIMD width changes the determinism domain. — [Rapier: Determinism](https://rapier.rs/docs/user_guides/rust/determinism/)

Zed (GPUI, SumTree)
- GPUI targets 120 FPS, i.e. 8.33 ms per frame for state update, layout and paint. It draws five primitives (rectangles, shadows, text, icons, images), each with its own shader rather than a general vector renderer; rectangles use signed distance functions and instanced drawing; glyphs are rasterised by the OS, stored alpha-only in an atlas (packed with `etagere`), with up to 16 sub-pixel variants; layout follows Flutter (constraints down, sizes up); painting pushes primitives into a platform-neutral `Scene`. — [Zed: Leveraging Rust and the GPU to render user interfaces at 120 FPS, 7 Mar 2023](https://zed.dev/blog/videogame)
- SumTree is a thread-safe copy-on-write B+ tree whose internal nodes carry summaries of their subtrees, enabling O(log n) conversions such as offset to row/column, cheap snapshots and concurrent access; Zed uses it in over 20 places (secondary mirror of the Zed post). — [Rope & SumTree (mirror)](https://www.plushcap.com/content/zed/blog/rope-sumtree)
- A profile-led optimisation of the rope (bitmask indexes per 128-byte chunk) is described in section 1. — [Zed Decoded: Rope Optimizations, Part 1](https://zed.dev/blog/zed-decoded-rope-optimizations-part-1)

tantivy, redb, sled
- tantivy stores posting lists in blocks of 128 documents decoded with SIMD bit-packing; the `bitpacking` crate is a port of Lemire's simdcomp with block sizes tied to the instruction set (32 scalar, 128 SSE3, 256 AVX) and a scalar fallback. — [Quickwit: A cool Rust optimization story](https://quickwit.io/blog/search-a-sorted-block); [bitpacking README](https://docs.rs/crate/bitpacking/0.9.3/source/README.md)
- redb is a pure-Rust ACID store with copy-on-write B-trees, "loosely inspired by LMDB"; a September 2026 third-party post reports sled's upstream activity has slowed (secondary, opinion). — [redb on docs.rs](https://docs.rs/crate/redb/1.0.0); [pistack.xyz, Sept 2026](https://www.pistack.xyz/posts/2026-09-18-rust-embedded-key-value-engines-sled-redb-fjall/)

Astral (uv)
- Charlie Marsh's case studies: over 90% of versions packed into a single `u64` so comparison is one integer compare (devised by BurntSushi; "sped things up three or four times" in a cached, version-heavy resolution); zero-copy deserialisation so that "the deserialization does not scale with your data"; HTTP range requests to read wheel metadata; a global cache of unpacked archives installed by reflink or hard link, which he calls "probably the biggest contributor"; algebraic decision diagrams to normalise markers. He says Rust gives "a really fast baseline" and control over allocation, but that uv "has gotten faster and faster over time" while staying in Rust. — [Jane Street tech talk: uv](https://www.janestreet.com/tech-talks/uv-an-extremely-fast-python-package-manager/)
- (secondary) Andrew Nesbitt's analysis: "uv's speed comes less from Rust and more from eliminating work entirely". — [pydevtools summary](https://pydevtools.com/blog/how-uv-achieved-its-performance.md)

rustc
- Nethercote's ongoing series documents performance as continuous small wins measured on rustc-perf: Dec 2025 mean wall-time changes of -3.19% and -2.65% over two machine periods; his stated lesson is that compilers slow down without active performance work, so small improvements are worthwhile. — [Nethercote, Dec 2025](https://nnethercote.github.io/2025/12/05/how-to-speed-up-the-rust-compiler-in-december-2025.html)

TigerBeetle (TigerStyle, as a style reference)
- Safety: "Put a limit on everything"; "all loops and all queues must have a fixed upper bound"; assertion density of at least two per function on average; "we enforce a hard limit of 70 lines per function"; "Use explicitly-sized types like `u32` for everything, avoid architecture-specific `usize`"; no recursion; strictest compiler warnings from day one; rules derive from NASA's Power of Ten. — [TIGER_STYLE.md](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md)
- Performance: "Think about performance from the outset"; "Perform back-of-the-envelope sketches with respect to the four resources"; optimise "network, disk, memory, CPU" in that order; "Amortize network, disk, memory and CPU costs by batching accesses." — [TIGER_STYLE.md](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md)
- Developer experience: "Get the nouns and verbs just right"; do not abbreviate; "Always motivate, always say why"; "We do it right the first time" (zero technical debt). — [TIGER_STYLE.md](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md)
- Deterministic simulation: the VOPR is "a simulated environment where an entire cluster, running real code, is subjected to all kinds of network, storage and process faults, at 1000x speed", "running 24/7 on 1024 cores"; runs are reproducible from a seed and a git commit; static allocation "designs away memory fragmentation, out-of-memory errors and use-after-frees". An earlier post gives 3.3 s of simulation for 39 minutes of real-world time. — [TigerBeetle docs: Safety](https://docs.tigerbeetle.com/concepts/safety/); [TigerBeetle blog, 2023-07-11](https://tigerbeetle.com/blog/2023-07-11-we-put-a-distributed-database-in-the-browser)

Linebender
- Linebender describes itself as "a friendly group of people who share an interest in 2D graphics and user interface design"; projects include Vello (GPU compute-centric 2D renderer on wgpu), Kurbo, Parley, Masonry, Xilem, Peniko, Color and fearless_simd. No formal principles page was found on the site's front page. — [linebender.org](https://linebender.org/)
- Values visible in its fearless_simd posts: very little `unsafe`, zero dependencies, measured build times, stability promises, and contributing fixes upstream to Rust and LLVM. — [Fearless SIMD v1.0](https://linebender.org/blog/fearless-simd-1-0/); [fearless_simd v0.7](https://linebender.org/blog/fearless-simd-0-7/)

### Inferences
- The exemplars agree on "batch as the base case": Polars' morsels, tantivy's 128-document blocks, Zed's 128-byte chunks with summaries, Bevy's tables. For a 2-D grid this argues for tiles as the unit of work, SoA fields per tile, and per-tile summaries where queries need them.
- Bevy's lesson about unspecified system order and Rapier's about thread-count independence point the same way for determinism: every parallel reduction needs a defined order, and conflicts should be declared so that a scheduler can refuse ambiguous pairs.
- uv and ripgrep both credit design (avoiding work, choosing representations) over language for their largest wins; Rust's contribution is layout control and a fast baseline.
- TigerStyle's bounds, assertions and static allocation translate into Rust as `debug_assert!`/`assert!` on entry to kernels (which also serve as bounds-check hoists), fixed-capacity buffers allocated once, and seed-reproducible tests.

### Gaps
- No primary sources were read for wgpu, Parry, Ruff, sled, arrow-rs kernels, or the regex crate's internals; Bevy's ECS description is from the 2021 0.5 post and may not reflect 0.18; Polars' SIMD kernels were not covered by the post read.
- Polars' streaming-engine internals (morsel size, scheduler) have no primary source here.
- Linebender's stated design principles, if published on its wiki, were not located.
- Zed's 2025–2026 performance posts were not found; the GPUI post is from 2023.
- faer's current version and current benchmarks against OpenBLAS or MKL were not verified; no comparison with MKL was found.
- TigerBeetle conference talks and matklad's posts on TigerBeetle practice were not read.

## 7. Retrospectives on rewriting Python/NumPy or C++ scientific code in Rust

### Takeaway
The few measured accounts agree that a line-for-line port gives a modest constant factor and that the larger gains come from redesign: removing allocations and boundary crossings, batching, and changing data layout. Strong published evidence on what went wrong (over-abstraction, borrow-checker-driven designs) in numerical ports is thin; most accounts are individual blog posts.

### Cited Findings
- "Rewrite it in Rust: A Computational Physics Case Study" (Veytsman, Zhai, Ding, Sefkow; University of Rochester; arXiv 24 Oct 2024): a ray-based laser-plasma (CBET) simulator originally in MATLAB, then C++, then Rust. Sequential Rust was at least 1.6x faster than C++ on small cases and up to 5.6x on a 2500×2500 mesh; C++ was about 4.8x faster than MATLAB; Clang up to 8.75% faster than GCC. The authors do not establish a single cause: data layout differed (parallel arrays in C++ versus a vector of structs per ray in Rust) and "this alone does not fully explain" the gap; Rust had a worse cache-miss ratio but far fewer branches and loads. Parallelising with Rayon touched 67 lines. Difficulty: shared mutable state across threads required `Mutex`. Validation: all three implementations were run on 2-beam and 3-beam test cases and reported to produce the same results. — [arXiv:2410.19146](https://arxiv.org/html/2410.19146v1)
- Ohad Ravid, "Making Python 100x faster with less than 100 lines of Rust" (March 2023), NumPy-based geometry code moved to Rust via PyO3 with py-spy profiling: baseline Python 293.41 ms; naive line-to-line Rust translation 23.44 ms (12.5x); `Polygon` type moved into Rust 6.29 ms (46.5x); allocation removal 2.90 ms (101x). A debug build was slower than Python (609.46 ms). Lessons: measure first, rewrite the hot spot, boundary crossings and object creation are significant costs. — [ohadravid.github.io](https://ohadravid.github.io/posts/2023-03-rusty-python/)
- GitGuardian's engine migration reports a 3x global speed-up over the legacy Python engine; warns that long-running Rust calls must release the GIL or the rewrite can be slower than the original; recommends migrating public data types first so compatibility problems surface early. — [GitGuardian blog](https://blog.gitguardian.com/how-we-migrated-the-heart-of-our-platform-to-rust/)
- A 2026 post on data-oriented PyO3 reports a 4x improvement over naive per-call wrapping after switching to batched operations (opinion piece with one benchmark). — [wrenlearnsrust.com, 18 Mar 2026](https://wrenlearnsrust.com/posts/2026-03-18-make-python-fast-rust-data-oriented.html)
- Netherlands eScience Center (2021), opinion without measurements: strengths are compile-time memory safety, refactoring concurrency without new bugs, built-in test and doc tooling, Rayon and ndarray's NumPy-style API; costs are the learning curve ("you do not learn Rust during a Saturday afternoon") and ecosystem gaps. — [eScience Center blog](https://blog.esciencecenter.nl/posts/2021-04-14---using-rust-for-scientific-numerical-applications-learning-fr/)
- A LOESS port from NumPy to nalgebra found the Rust crate did not mimic NumPy indexing, so the author had to implement it; conclusion: more ceremony, much better performance "when properly used" (secondary summary). — [Medium / Data Science: LOESS in Rust](https://medium.com/data-science/loess-in-rust-2e22f58c81d4)
- On testing strategy during a port, matklad recommends tests that depend only on behaviour (reusable if the implementation were replaced wholesale) and cross-checking against a simple reference implementation over exhaustively or randomly generated inputs. — [matklad: How to Test](https://matklad.github.io/2021/05/31/how-to-test.html)
- uv's author separates language from design: Rust gives the baseline and layout control; caching, avoiding work and representation choices account for most of the speed. — [Jane Street tech talk: uv](https://www.janestreet.com/tech-talks/uv-an-extremely-fast-python-package-manager/)

### Inferences
- The measured sequence in Ravid's post (12x from translation, a further 8x from owning the data structures and removing allocations) is the best available evidence for planning: budget for a redesign pass after the first faithful port, and profile between each step.
- Keeping the existing implementation as an executable reference, and comparing outputs on fixed cases, is what the physics case study did informally; a bit-exact differential test is a stricter version of the same practice and also constrains the port to the same operation order.
- An incremental, vertical-slice strategy is supported indirectly (GitGuardian's "public types first", Ravid's hot-spot-first approach), but no source read here uses the "tracer bullet" or "walking skeleton" vocabulary for a numerical engine.

### Gaps
- No published retrospective was found that documents over-abstraction or borrow-checker-driven design failures specifically in a NumPy-to-Rust or C++-to-Rust numerical port; this absence is itself a finding, and most available accounts are success stories.
- No source was found that quantifies compile-time pain in a scientific Rust port.
- Talks from RustConf, EuroRust, RustNation (2023–2026) and the Scientific Computing in Rust workshop were not searched or read in this session.
- No source was found describing bit-for-bit differential testing of a Rust port against a NumPy reference.
