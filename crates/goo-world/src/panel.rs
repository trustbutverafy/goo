//! A panel of cells, kept as tiles.
//!
//! A tile is 64 x 64 cells of `P` substances, one plane of amounts for each, and is never changed once made: a
//! step makes new tiles and the panel takes them. So a fork of a panel is its list of tiles, shared; a tile that
//! a step leaves as it was (bare ground, so far) is the same tile afterwards; and any number of threads may read
//! a panel while its next tiles are being made.
//!
//! The panel may be any size: the cells of its last tiles that lie beyond its edge are bare and stay bare.
//! A step that needs a cell's neighbours asks for a tile with a border (`gather`), found once for the tile and
//! not once for each cell (which costs 15 to 20 times as much: spikes/tiles.rs).

use std::sync::Arc;

/// Cells along a tile's side.
pub const TILE: usize = 64;
const CELLS: usize = TILE * TILE;

/// 64 x 64 cells: `P` planes of amounts (m), each in rows.
pub struct Tile<const P: usize> {
    q: Box<[f64]>,
    wet: bool,
}

impl<const P: usize> Tile<P> {
    /// From `P` planes one after another. `wet`: whether any cell holds anything.
    pub fn new(q: Vec<f64>, wet: bool) -> Self {
        assert_eq!(q.len(), P * CELLS);
        Tile {
            q: q.into_boxed_slice(),
            wet,
        }
    }
    /// The amounts of substance `i`, in rows.
    pub fn plane(&self, i: usize) -> &[f64] {
        &self.q[i * CELLS..(i + 1) * CELLS]
    }
    /// Whether any cell holds anything.
    pub fn wet(&self) -> bool {
        self.wet
    }
}

/// A panel `width` x `height` cells of side `dx` (m).
#[derive(Clone)]
pub struct Panel<const P: usize> {
    width: usize,
    height: usize,
    across: usize,
    dx: f64,
    tiles: Vec<Arc<Tile<P>>>,
}

impl<const P: usize> Panel<P> {
    /// The amounts `f(x, y)` gives each cell.
    pub fn from_fn(width: usize, height: usize, dx: f64, f: impl Fn(usize, usize) -> [f64; P]) -> Self {
        let (across, down) = (width.div_ceil(TILE), height.div_ceil(TILE));
        let bare = Arc::new(Tile::new(vec![0.0; P * CELLS], false));
        let tiles = (0..across * down)
            .map(|k| {
                let (x0, y0) = (k % across * TILE, k / across * TILE);
                let mut q = vec![0.0; P * CELLS];
                let mut wet = false;
                for y in y0..(y0 + TILE).min(height) {
                    for x in x0..(x0 + TILE).min(width) {
                        let c = f(x, y);
                        for (i, amount) in c.iter().enumerate() {
                            assert!(*amount >= 0.0, "a negative amount at {x}, {y}");
                            q[i * CELLS + (y - y0) * TILE + x - x0] = *amount;
                            wet |= *amount > 0.0;
                        }
                    }
                }
                if wet {
                    Arc::new(Tile::new(q, true))
                } else {
                    bare.clone()
                }
            })
            .collect();
        Panel {
            width,
            height,
            across,
            dx,
            tiles,
        }
    }
    pub fn width(&self) -> usize {
        self.width
    }
    pub fn height(&self) -> usize {
        self.height
    }
    pub fn dx(&self) -> f64 {
        self.dx
    }
    /// The tiles, in rows.
    pub fn tiles(&self) -> &[Arc<Tile<P>>] {
        &self.tiles
    }
    /// Takes a step's new tiles, one for each it had.
    pub fn replace(&mut self, tiles: Vec<Arc<Tile<P>>>) {
        assert_eq!(tiles.len(), self.tiles.len());
        self.tiles = tiles;
    }
    /// How many of this panel's tiles are the very tiles of `other` (not equal ones: the same).
    pub fn shared_with(&self, other: &Panel<P>) -> usize {
        self.tiles
            .iter()
            .zip(&other.tiles)
            .filter(|(a, b)| Arc::ptr_eq(a, b))
            .count()
    }
    /// Substance `i` over the whole panel, in rows.
    pub fn plane(&self, i: usize) -> Vec<f64> {
        let mut out = vec![0.0; self.width * self.height];
        for (k, tile) in self.tiles.iter().enumerate() {
            let (x0, y0) = (k % self.across * TILE, k / self.across * TILE);
            let wide = TILE.min(self.width - x0);
            for y in y0..(y0 + TILE).min(self.height) {
                let from = (y - y0) * TILE;
                out[y * self.width + x0..y * self.width + x0 + wide].copy_from_slice(&tile.plane(i)[from..from + wide]);
            }
        }
        out
    }
    /// The amount of substance `i` on the panel, per cell area: each tile's cells added in order, then the tiles.
    pub fn total(&self, i: usize) -> f64 {
        self.tiles
            .iter()
            .map(|t| if t.wet() { t.plane(i).iter().sum::<f64>() } else { 0.0 })
            .fold(0.0, |a, b| a + b)
    }
    /// A digest of every amount's bits, for telling whether two panels are the same to the bit.
    pub fn digest(&self) -> u64 {
        (0..P).fold(0, |d, i| d ^ goo_core::digest(&self.plane(i)).rotate_left(i as u32))
    }
    /// Plane `i` of tile `k` with `border` cells of its neighbours all round, in rows of `TILE + 2 border`.
    /// Beyond the panel's tiles the border is bare.
    pub fn gather(&self, k: usize, i: usize, border: usize) -> Vec<f64> {
        assert!(border <= TILE);
        let side = TILE + 2 * border;
        let down = self.tiles.len() / self.across;
        let (tx, ty) = (k % self.across, k / self.across);
        let mut out = vec![0.0; side * side];
        // the three tiles across (west, this, east) give each row its three pieces
        for (row, line) in out.chunks_mut(side).enumerate() {
            let gy = (ty * TILE + row) as isize - border as isize;
            if gy < 0 || gy >= (down * TILE) as isize {
                continue;
            }
            let (ny, ry) = (gy as usize / TILE, gy as usize % TILE);
            let from = |nx: usize| &self.tiles[ny * self.across + nx].plane(i)[ry * TILE..(ry + 1) * TILE];
            line[border..border + TILE].copy_from_slice(from(tx));
            if tx > 0 {
                line[..border].copy_from_slice(&from(tx - 1)[TILE - border..]);
            }
            if tx + 1 < self.across {
                line[border + TILE..].copy_from_slice(&from(tx + 1)[..border]);
            }
        }
        out
    }
}
