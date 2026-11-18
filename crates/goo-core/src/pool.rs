//! Work over cells in fixed chunks.

use std::ops::Range;
use std::sync::Mutex;

/// Cells per chunk. 4,096 doubles are 32 KB: a few planes of one chunk stay in the second-level cache.
pub const CHUNK: usize = 4096;

/// How many threads work. It changes how long the work takes and nothing else.
#[derive(Clone, Copy, Debug)]
pub struct Pool {
    threads: usize,
}

impl Pool {
    pub fn new(threads: usize) -> Self {
        Pool {
            threads: threads.max(1),
        }
    }

    /// `GOO_THREADS` if it is set to a positive number, else every thread the machine reports.
    pub fn from_env() -> Self {
        let n = std::env::var("GOO_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
            .unwrap_or(1);
        Pool::new(n)
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Calls `f(cells, out)` once for every chunk: `cells` is the chunk's range of cell indices and `out` the
    /// same range of `out`. `f` may read anything shared and writes only its own `out`.
    pub fn fill<T, F>(&self, out: &mut [T], f: F)
    where
        T: Send,
        F: Fn(Range<usize>, &mut [T]) + Sync,
    {
        self.each(out, CHUNK, |k, part| {
            let start = k * CHUNK;
            f(start..start + part.len(), part)
        });
    }

    /// The sum over `n` cells of what `f` returns for each chunk's range, added in chunk order.
    pub fn sum<F>(&self, n: usize, f: F) -> f64
    where
        F: Fn(Range<usize>) -> f64 + Sync,
    {
        let mut parts = vec![0.0f64; n.div_ceil(CHUNK)];
        self.each(&mut parts, 1, |k, part| {
            let start = k * CHUNK;
            part[0] = f(start..(start + CHUNK).min(n));
        });
        let mut total = 0.0;
        for p in parts {
            total += p;
        }
        total
    }

    /// `f(k)` for each k below `n`, on the threads, the results in order. `f` may read anything shared.
    pub fn map<T, F>(&self, n: usize, f: F) -> Vec<T>
    where
        T: Send,
        F: Fn(usize) -> T + Sync,
    {
        let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
        self.each(&mut out, 1, |k, slot| slot[0] = Some(f(k)));
        out.into_iter().map(|v| v.expect("every piece was worked")).collect()
    }

    /// Hands the pieces of `data`, `size` items each, to the threads; `f` gets the piece's index and the piece.
    fn each<T, F>(&self, data: &mut [T], size: usize, f: F)
    where
        T: Send,
        F: Fn(usize, &mut [T]) + Sync,
    {
        let pieces = data.len().div_ceil(size);
        if self.threads == 1 || pieces <= 1 {
            for (k, part) in data.chunks_mut(size).enumerate() {
                f(k, part);
            }
            return;
        }
        let queue = Mutex::new(data.chunks_mut(size).enumerate());
        std::thread::scope(|s| {
            for _ in 0..self.threads.min(pieces) {
                s.spawn(|| loop {
                    // the guard is dropped at the end of this statement: the work below runs unlocked
                    let next = queue.lock().unwrap().next();
                    match next {
                        Some((k, part)) => f(k, part),
                        None => break,
                    }
                });
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::digest;

    fn cells(n: usize) -> Vec<f64> {
        // a fixed, irregular sequence: no generator to depend on
        (0..n)
            .map(|i| 0.5 + ((i as f64) * 0.618_033_988_749_895).fract())
            .collect()
    }

    fn work(a: &[f64], pool: Pool) -> (u64, u64) {
        let mut out = vec![0.0; a.len()];
        pool.fill(&mut out, |r, o| {
            for (o, &x) in o.iter_mut().zip(&a[r]) {
                *o = x.ln() + x.ln_1p() * (-x).exp() + x.sqrt();
            }
        });
        let total = pool.sum(a.len(), |r| out[r].iter().sum::<f64>());
        (digest(&out), total.to_bits())
    }

    #[test]
    fn the_bits_do_not_depend_on_the_number_of_threads() {
        // sizes around the chunk boundaries, and one that is many chunks with a ragged end
        for n in [0, 1, CHUNK - 1, CHUNK, CHUNK + 1, 37 * CHUNK + 123] {
            let a = cells(n);
            let one = work(&a, Pool::new(1));
            for threads in [2, 3, 8, 16, 61] {
                assert_eq!(work(&a, Pool::new(threads)), one, "{n} cells on {threads} threads");
            }
        }
    }

    #[test]
    fn every_cell_is_visited_once_with_its_own_index() {
        let n = 5 * CHUNK + 7;
        let mut out = vec![usize::MAX; n];
        Pool::new(4).fill(&mut out, |r, o| {
            for (o, i) in o.iter_mut().zip(r) {
                *o = i;
            }
        });
        assert!(out.iter().enumerate().all(|(i, &v)| i == v));
    }

    #[test]
    fn a_sum_is_the_chunks_sums_in_order() {
        let n = 3 * CHUNK + 5;
        let a = cells(n);
        let by_hand: f64 = a.chunks(CHUNK).map(|c| c.iter().sum::<f64>()).fold(0.0, |t, p| t + p);
        let got = Pool::new(8).sum(n, |r| a[r].iter().sum::<f64>());
        assert_eq!(got.to_bits(), by_hand.to_bits());
        assert_eq!(Pool::new(8).sum(0, |_| 1.0), 0.0);
    }
}
