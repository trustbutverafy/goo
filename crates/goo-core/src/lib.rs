//! goo's core, at its smallest: cells in fixed chunks, worked on by any number of threads with the same bits.
//!
//! Two rules make the bits independent of the thread count (docs/RUST-BRIEF.md §2 item 1):
//! - a chunk's output depends on that chunk's cells alone and is written to its own slice, so it does not matter
//!   which thread takes it or when;
//! - a sum over cells is each chunk's own sum, then the chunks' sums added in chunk order on one thread.
//!
//! The chunk size is a constant of the code, never derived from the number of threads or the machine.

pub mod digest;
pub mod pool;

pub use digest::digest;
pub use pool::{Pool, CHUNK};
