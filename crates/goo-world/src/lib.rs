//! The world's steps. So far two: cells exchanging a volatile substance with the air (`exchange`), and substances
//! diffusing between neighbouring cells (`diffuse`): liquids among themselves, particles against the solution they
//! are in. Each has a form for one cell or one row, which the comparisons with the Python engine are made on, and a
//! form for a panel of tiles (`panel`) on any number of threads.
//!
//! Not here yet: flow; light.
//!
//! Speed that is owed (noted 2026-11-17, when the work turned to light; measured on the i9-9880H, a megapixel,
//! ns for a cell and a step on one thread). The faces are worked four cells at a time and are no longer the main
//! cost. What is left is work asked of the paste one cell at a time through `diffuse::Paste`:
//! - each cell's rests and mobilities (about 40 for the test liquids, more for the library's real maps, which
//!   have branches for a glass and for packing): wants a form of the trait that takes many cells, the kernels in
//!   lanes (they are written for any kind of number already), and the maps written with `if_positive`;
//! - the new cells' energy (about 35): the same;
//! - the exchange with the air (270 to 285 for the bench paste): its solver takes a number of iterations that
//!   depends on the cell, so it wants a solver with a fixed number first, then lanes;
//! - a tile's step allocates its rows afresh each time and reads 13 % more cells than it writes (the halo); the
//!   stored energy is worked once more per step by whoever alternates exchange and diffusion.
//!
//! The bench paste's quiet step stands at about 0.5 s a megapixel on one thread and 65 to 70 ms on sixteen.

pub mod diffuse;
pub mod exchange;
pub mod panel;

#[cfg(test)]
mod tests;
