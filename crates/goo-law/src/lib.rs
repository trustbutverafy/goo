//! A law is written once.
//!
//! `mixing::stored` (liquids) and `paste::stored` (liquids and the particles in them: goo's whole mixing energy) are
//! ordinary functions, generic over the kind of number it computes with (`real::Real`).
//! What it is depends on the number it is given:
//!
//! | given | it is | used for |
//! |---|---|---|
//! | `f64` | the stored energy of one cell | reference |
//! | `real::Lanes`, `real::avx2::F4` | the same for several cells at once, with the same bits | speed |
//! | `dual::DN`, `dual::D1` | its own exact derivatives | the truth every kernel is tested against |
//! | `sym::Sym` | the record of its own arithmetic | writing the kernels |
//!
//! `write` runs the law on symbols, differentiates the record (backwards once for all the potentials, forwards
//! once for the curvature along a direction) and sets down `kernels`: straight-line Rust, generic over `Real`
//! again. So nobody derives a potential or a Hessian by hand, no derivative can drift from its law, and the fast
//! path is tested against the exact one.
//!
//! What is promised, each by a test in `tests`:
//! - `kernels.rs` is exactly what the law now writes;
//! - written energy, potentials and curvature equal the exact ones to rounding, for 1 to 8 substances present;
//! - one cell at a time, arrays of 4 and 16, and AVX2 registers give the same bits;
//! - for four real liquids the potentials are the Python engine's to 1.6e-15;
//! - the whole mixing energy of a real paste (`paste`: water, gum arabic and rutile; and with hematite), on both
//!   sides of the point where voids open, is the Python engine's to 2e-15, energy and potentials;
//! - the logarithm of a share keeps every digit where a substance is nearly alone (the Python loses up to four
//!   of sixteen at a trace of 1e-12).
//!
//! What it costs (Intel i9-9880H, one thread, a block of 1,024 cells in cache, built for that CPU, ns per cell;
//! 2026-11-16, before `ln_share`, on a quiet machine):
//!
//! | substances present | by hand | exact (dual numbers) | written | written curvature |
//! |---|---|---|---|---|
//! | 3 | 9.7 | 23.7 | 9.7 | 5.3 |
//! | 8 | 44.6 | 244 | 42.5 | 34.5 |
//!
//! With `ln_share` the written kernel measured between 0.9 and 1.3 times the hand-written one in three runs, all
//! on a machine busy with other work, so what the better logarithm costs is not yet known. A quiet measurement is
//! owed. Budgets are in `budgets.tsv`, held by `cargo xtask ci`.
//!
//! What is not done, and should not be mistaken for done:
//! - **An absent substance.** The kernels are for positive amounts. Proposed, and tried in `spikes/entry.rs`: an
//!   absent substance is a share of zero, never a potential of minus infinity; the kernel gives the share and the
//!   finite rest of the potential, and diffusion and exchange are written in shares and activities. On a step
//!   front that was finite, lawful and closer to the exact solution than the Python world. It is shown for two
//!   ideal substances only, and it is not built here.
//! - **Choosing lanes when the program starts.** `avx2::F4` exists only in a build for AVX2. There is no AVX-512
//!   or NEON type, and no dispatch. The array lanes run everywhere at 1.2 to 2 times the cost.
//! - **Five and seven substances**, threads, and how a tile's list of present substances picks its kernel.

pub mod crowding;
pub mod dual;
pub mod kernels;
pub mod mixing;
pub mod paste;
pub mod real;
pub mod sym;
pub mod write;

#[cfg(test)]
mod tests;
