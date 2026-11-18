//! Spike: TILES AGAINST A STENCIL. Throwaway; it answers a question with numbers and decides nothing else.
//!
//! Question: the position makes a 64 x 64 tile the unit of state. Flow is not per cell: its operator reads
//! neighbours, and its smoother writes half the cells while reading the other half. What does keeping the panel as
//! tiles cost such work, against one flat array, and which way of reaching a neighbour is the right one?
//!
//! The work is a stand-in with flow's shape, not flow: a flux-form operator with a coefficient on each face,
//! out = sum over faces of (k_c + k_nb)/2 (u_nb - u_c), and a red-black Gauss-Seidel half-sweep of the same
//! operator. No flux crosses the panel's edge. Every layout calls the same row kernels, so each cell's arithmetic
//! is the same and the outputs must agree bit for bit; that is checked.
//!
//! Layouts for the operator:
//!   flat        one array of 1024 x 768
//!   tiles/once  192 tiles; a tile's four neighbours are found once, then rows are read straight from them
//!   tiles/pad   192 tiles; each is copied with a one-cell border into a 66 x 66 scratch, then one plain loop
//!   tiles/cell  192 tiles; every neighbour of every cell is looked up through the tile table (the wrong way)
//! For the half-sweep: flat in place (what a C code does); flat and tiles out of place (read the old, write the new:
//! what immutable tiles require, and what threads require in safe Rust).
//!
//! RESULT (2026-11-16, Intel i9-9880H, several runs, another project loading the machine to about 2.5; ns per cell):
//!   the operator            1 thread       8 threads
//!     flat                  1.1 to 1.8     0.44 to 0.84
//!     tiles/once            1.6 to 2.6     0.57 to 0.86     1.25 to 1.6 times flat on one thread, about level on eight
//!     tiles/pad             2.3 to 3.6     0.7 to 1.1       about twice flat: the copy costs more than it saves
//!     tiles/cell            20 to 26       3.2 to 4.3       15 to 20 times flat: never
//!   one half-sweep (baseline build)
//!     flat, in place        2.2
//!     flat, out of place    2.7            0.8 to 1.2
//!     tiles, out of place   3.5            1.0 to 1.2       1.6 times in-place flat on one thread, level on eight
//!   copying a plane between tiles and a flat array: 0.5
//!   Every layout gave the same bits, and four half-sweeps gave the same field in place, out of place, and on tiles
//!   on 8 threads.
//! READING:
//!   - Find a tile's neighbours once. Padding costs twice; looking up per cell is ruinous, as SPGrid reported.
//!   - On one thread, tiles cost stencil work 1.25 to 1.6 times. On eight the work is bound by memory and the layout
//!     hardly shows.
//!   - For the fine level of a V(2,2) cycle on one thread (8 half-sweeps and a residual): flat in place 19 ns a cell,
//!     tiles 30, and gathering into a flat scratch, cycling there and publishing back about 21. So on one thread
//!     flow should run on its own arrays and publish into tiles; with all cores, sweeping tiles directly costs the same.
//!   - The build for this CPU made the stride-2 sweep about twice SLOWER in two of three forms (4.2 against 2.2 in
//!     place). The cause is not verified. A smoother must not be left to the vectoriser: explicit lanes, or the two
//!     colours stored as separate half-planes so that the loop has unit stride.
//! NOT SHOWN: flow's real smoother (two unknowns a cell, solved together), coarse levels, other tile sizes, a quiet
//!   machine.
use std::hint::black_box;
use std::sync::Mutex;
use std::time::Instant;

const TS: usize = 64;
const TX: usize = 16;
const TY: usize = 12;
const W: usize = TS * TX;
const H: usize = TS * TY;
const N: usize = W * H;
type Tile = Box<[f64]>;

// ------------------------------------------------------------------ the row kernels, shared by every layout
/// One row of the operator. `un`, `us` are the rows above and below; `kn`, `ks` their coefficients (a row of -k
/// where there is no neighbour, so that the face's coefficient is exactly 0); `w`, `e` are (u, k) beyond the ends.
#[inline(always)]
fn apply_row(out: &mut [f64], u: &[f64], un: &[f64], us: &[f64], k: &[f64], kn: &[f64], ks: &[f64], w: (f64, f64), e: (f64, f64)) {
    let n = out.len();
    let (u, un, us, k, kn, ks) = (&u[..n], &un[..n], &us[..n], &k[..n], &kn[..n], &ks[..n]);
    let cell = |x: usize, w: (f64, f64), e: (f64, f64)| {
        let (uc, kc) = (u[x], k[x]);
        0.5 * ((kc + kn[x]) * (un[x] - uc) + (kc + ks[x]) * (us[x] - uc) + (kc + w.1) * (w.0 - uc) + (kc + e.1) * (e.0 - uc))
    };
    out[0] = cell(0, w, (u[1], k[1]));
    for x in 1..n - 1 {
        out[x] = cell(x, (u[x - 1], k[x - 1]), (u[x + 1], k[x + 1]));
    }
    out[n - 1] = cell(n - 1, (u[n - 2], k[n - 2]), e);
}

/// One row of a half-sweep: `row` holds the old values and gets the new ones at x = first, first + 2, ...
#[inline(always)]
fn sweep_row(row: &mut [f64], first: usize, un: &[f64], us: &[f64], k: &[f64], kn: &[f64], ks: &[f64], f: &[f64], w: (f64, f64), e: (f64, f64)) {
    let n = row.len();
    let (un, us, k, kn, ks, f) = (&un[..n], &us[..n], &k[..n], &kn[..n], &ks[..n], &f[..n]);
    let mut x = first;
    while x < n {
        let kc = k[x];
        let (uw, kw) = if x == 0 { w } else { (row[x - 1], k[x - 1]) };
        let (ue, ke) = if x == n - 1 { e } else { (row[x + 1], k[x + 1]) };
        let (mn, ms, mw, me) = (0.5 * (kc + kn[x]), 0.5 * (kc + ks[x]), 0.5 * (kc + kw), 0.5 * (kc + ke));
        row[x] = (f[x] + mn * un[x] + ms * us[x] + mw * uw + me * ue) / (mn + ms + mw + me);
        x += 2;
    }
}

// ------------------------------------------------------------------ flat
fn frow(p: &[f64], y: usize) -> &[f64] {
    &p[y * W..(y + 1) * W]
}

fn prow(p: &[f64], y: usize) -> &[f64] {
    &p[y * PS + 1..y * PS + 1 + TS]
}

fn neg(k: &[f64]) -> Vec<f64> {
    k.iter().map(|x| -x).collect()
}

/// The rows around row y of a flat plane: (above, below, k above, k below), with the mirror where there is none.
macro_rules! flat_rows {
    ($u:expr, $k:expr, $y:expr, $negk:expr) => {{
        let (y, r) = ($y, frow);
        let (un, kn) = if y > 0 { (r($u, y - 1), r($k, y - 1)) } else { (r($u, y), &$negk[..]) };
        let (us, ks) = if y + 1 < H { (r($u, y + 1), r($k, y + 1)) } else { (r($u, y), &$negk[..]) };
        (un, us, kn, ks)
    }};
}

fn apply_flat_band(out: &mut [f64], y0: usize, u: &[f64], k: &[f64]) {
    for (i, o) in out.chunks_mut(W).enumerate() {
        let y = y0 + i;
        let (uc, kc) = (&u[y * W..(y + 1) * W], &k[y * W..(y + 1) * W]);
        let nk = if y == 0 || y + 1 == H { neg(kc) } else { Vec::new() };
        let (un, us, kn, ks) = flat_rows!(u, k, y, nk);
        apply_row(o, uc, un, us, kc, kn, ks, (0.0, -kc[0]), (0.0, -kc[W - 1]));
    }
}

fn sweep_flat_in_place(u: &mut [f64], k: &[f64], f: &[f64], color: usize) {
    for y in 0..H {
        let (above, rest) = u.split_at_mut(y * W);
        let (row, below) = rest.split_at_mut(W);
        let kc = &k[y * W..(y + 1) * W];
        let nk = if y == 0 || y + 1 == H { neg(kc) } else { Vec::new() };
        // only read where there is no neighbour row, where its coefficient is 0
        let old = if y == 0 || y + 1 == H { row.to_vec() } else { Vec::new() };
        let (un, kn) = if y > 0 { (&above[(y - 1) * W..], &k[(y - 1) * W..y * W]) } else { (&old[..], &nk[..]) };
        let (us, ks) = if y + 1 < H { (&below[..W], &k[(y + 1) * W..(y + 2) * W]) } else { (&old[..], &nk[..]) };
        sweep_row(row, (y + color) % 2, un, us, kc, kn, ks, &f[y * W..(y + 1) * W], (0.0, -kc[0]), (0.0, -kc[W - 1]));
    }
}

fn sweep_flat_band(out: &mut [f64], y0: usize, u: &[f64], k: &[f64], f: &[f64], color: usize) {
    for (i, o) in out.chunks_mut(W).enumerate() {
        let y = y0 + i;
        let (uc, kc) = (&u[y * W..(y + 1) * W], &k[y * W..(y + 1) * W]);
        let nk = if y == 0 || y + 1 == H { neg(kc) } else { Vec::new() };
        let (un, us, kn, ks) = flat_rows!(u, k, y, nk);
        o.copy_from_slice(uc);
        sweep_row(o, (y + color) % 2, un, us, kc, kn, ks, &f[y * W..(y + 1) * W], (0.0, -kc[0]), (0.0, -kc[W - 1]));
    }
}

// ------------------------------------------------------------------ tiles
fn to_tiles(p: &[f64]) -> Vec<Tile> {
    (0..TX * TY)
        .map(|t| {
            let (ty, tx) = (t / TX, t % TX);
            (0..TS * TS).map(|i| p[(ty * TS + i / TS) * W + tx * TS + i % TS]).collect()
        })
        .collect()
}

fn to_flat(tiles: &[Tile], p: &mut [f64]) {
    for (t, tile) in tiles.iter().enumerate() {
        let (ty, tx) = (t / TX, t % TX);
        for y in 0..TS {
            p[(ty * TS + y) * W + tx * TS..][..TS].copy_from_slice(&tile[y * TS..(y + 1) * TS]);
        }
    }
}

/// A tile's four neighbours in one plane, found once.
struct Around<'a> {
    c: &'a [f64],
    n: Option<&'a [f64]>,
    s: Option<&'a [f64]>,
    w: Option<&'a [f64]>,
    e: Option<&'a [f64]>,
}

fn around(p: &[Tile], t: usize) -> Around<'_> {
    let (ty, tx) = (t / TX, t % TX);
    Around {
        c: &p[t],
        n: (ty > 0).then(|| &p[t - TX][..]),
        s: (ty + 1 < TY).then(|| &p[t + TX][..]),
        w: (tx > 0).then(|| &p[t - 1][..]),
        e: (tx + 1 < TX).then(|| &p[t + 1][..]),
    }
}

fn row(p: &[f64], y: usize) -> &[f64] {
    &p[y * TS..(y + 1) * TS]
}

/// What row y of a tile sees: the rows above and below and the values beyond its two ends, for u and for k.
macro_rules! tile_rows {
    ($u:expr, $k:expr, $y:expr, $negk:expr) => {{
        let (u, k, y): (&Around, &Around, usize) = ($u, $k, $y);
        let kc = row(k.c, y);
        let (un, kn) = match (y > 0, u.n, k.n) {
            (true, _, _) => (row(u.c, y - 1), row(k.c, y - 1)),
            (false, Some(un), Some(kn)) => (row(un, TS - 1), row(kn, TS - 1)),
            _ => (row(u.c, y), &$negk[..]),
        };
        let (us, ks) = match (y + 1 < TS, u.s, k.s) {
            (true, _, _) => (row(u.c, y + 1), row(k.c, y + 1)),
            (false, Some(us), Some(ks)) => (row(us, 0), row(ks, 0)),
            _ => (row(u.c, y), &$negk[..]),
        };
        let w = match (u.w, k.w) {
            (Some(uw), Some(kw)) => (uw[y * TS + TS - 1], kw[y * TS + TS - 1]),
            _ => (0.0, -kc[0]),
        };
        let e = match (u.e, k.e) {
            (Some(ue), Some(ke)) => (ue[y * TS], ke[y * TS]),
            _ => (0.0, -kc[TS - 1]),
        };
        (un, us, kn, ks, w, e)
    }};
}

/// -k of row y, where that row has no neighbour above or below it on the panel; empty otherwise (it is not read).
fn mirror(k: &Around, y: usize) -> Vec<f64> {
    if (y == 0 && k.n.is_none()) || (y + 1 == TS && k.s.is_none()) {
        row(k.c, y).iter().map(|x| -x).collect()
    } else {
        Vec::new()
    }
}

fn apply_tile_once(out: &mut [f64], t: usize, u: &[Tile], k: &[Tile]) {
    let (ua, ka) = (around(u, t), around(k, t));
    for y in 0..TS {
        let nk = mirror(&ka, y);
        let (un, us, kn, ks, w, e) = tile_rows!(&ua, &ka, y, nk);
        apply_row(&mut out[y * TS..(y + 1) * TS], row(ua.c, y), un, us, row(ka.c, y), kn, ks, w, e);
    }
}

fn sweep_tile(out: &mut [f64], t: usize, u: &[Tile], k: &[Tile], f: &[Tile], color: usize) {
    let (ua, ka) = (around(u, t), around(k, t));
    let (ty, tx) = (t / TX, t % TX);
    for y in 0..TS {
        let nk = mirror(&ka, y);
        let (un, us, kn, ks, w, e) = tile_rows!(&ua, &ka, y, nk);
        let first = (ty * TS + y + tx * TS + color) % 2; // colour by the cell's place on the panel, not in the tile
        let o = &mut out[y * TS..(y + 1) * TS];
        o.copy_from_slice(row(ua.c, y));
        sweep_row(o, first, un, us, row(ka.c, y), kn, ks, row(&f[t], y), w, e);
    }
}

const PS: usize = TS + 2;
/// The tile with a one-cell border, in a scratch of 66 x 66: neighbours' edges where there are any, and for k the
/// mirror (-k) where there are none.
fn pad(scratch: &mut [f64], a: &Around, mirror: bool) {
    for y in 0..TS {
        scratch[(y + 1) * PS + 1..][..TS].copy_from_slice(row(a.c, y));
        let m = |v: f64| if mirror { -v } else { 0.0 };
        scratch[(y + 1) * PS] = a.w.map_or(m(a.c[y * TS]), |w| w[y * TS + TS - 1]);
        scratch[(y + 1) * PS + PS - 1] = a.e.map_or(m(a.c[y * TS + TS - 1]), |e| e[y * TS]);
    }
    for x in 0..TS {
        let m = |v: f64| if mirror { -v } else { 0.0 };
        scratch[1 + x] = a.n.map_or(m(a.c[x]), |n| n[(TS - 1) * TS + x]);
        scratch[(PS - 1) * PS + 1 + x] = a.s.map_or(m(a.c[(TS - 1) * TS + x]), |s| s[x]);
    }
}

fn apply_tile_padded(out: &mut [f64], t: usize, u: &[Tile], k: &[Tile], su: &mut [f64], sk: &mut [f64]) {
    pad(su, &around(u, t), false);
    pad(sk, &around(k, t), true);
    for y in 0..TS {
        let r = prow;
        let (su, sk) = (&su[..], &sk[..]);
        let (w, e) = ((su[(y + 1) * PS], sk[(y + 1) * PS]), (su[(y + 1) * PS + PS - 1], sk[(y + 1) * PS + PS - 1]));
        apply_row(&mut out[y * TS..(y + 1) * TS], r(su, y + 1), r(su, y), r(su, y + 2), r(sk, y + 1), r(sk, y), r(sk, y + 2), w, e);
    }
}

/// The wrong way: every neighbour of every cell found through the table.
fn apply_tile_per_cell(out: &mut [f64], t: usize, u: &[Tile], k: &[Tile]) {
    let (ty, tx) = (t / TX, t % TX);
    let at = |p: &[Tile], y: isize, x: isize| -> Option<f64> {
        if y < 0 || x < 0 || y >= H as isize || x >= W as isize {
            return None;
        }
        let (y, x) = (y as usize, x as usize);
        Some(p[(y / TS) * TX + x / TS][(y % TS) * TS + x % TS])
    };
    for i in 0..TS * TS {
        let (y, x) = ((ty * TS + i / TS) as isize, (tx * TS + i % TS) as isize);
        let (uc, kc) = (at(u, y, x).unwrap(), at(k, y, x).unwrap());
        let face = |dy: isize, dx: isize| match (at(u, y + dy, x + dx), at(k, y + dy, x + dx)) {
            (Some(un), Some(kn)) => (kc + kn) * (un - uc),
            _ => (kc + -kc) * (0.0 - uc),
        };
        out[i] = 0.5 * (face(-1, 0) + face(1, 0) + face(0, -1) + face(0, 1));
    }
}

// ------------------------------------------------------------------ measuring
fn par<T: Send>(threads: usize, items: Vec<T>, f: impl Fn(T) + Sync) {
    if threads == 1 {
        return items.into_iter().for_each(f);
    }
    let queue = Mutex::new(items.into_iter());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let next = queue.lock().unwrap().next();
                match next {
                    Some(x) => f(x),
                    None => break,
                }
            });
        }
    });
}

fn best(mut f: impl FnMut()) -> f64 {
    let mut b = f64::INFINITY;
    for _ in 0..60 {
        let t = Instant::now();
        f();
        b = b.min(t.elapsed().as_secs_f64());
    }
    b / N as f64 * 1e9
}

fn digest(p: &[f64]) -> u64 {
    p.iter().fold(0xcbf2_9ce4_8422_2325, |h, x| x.to_bits().to_le_bytes().iter().fold(h, |h, &b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3)))
}

fn main() {
    let u01 = |i: usize, s: f64| ((i as f64) * s).fract();
    let u: Vec<f64> = (0..N).map(|i| 1e-5 * (1.0 + 0.3 * u01(i, 0.618_033_988_749_895))).collect();
    let k: Vec<f64> = (0..N).map(|i| 1e-12 * (0.5 + u01(i, 0.414_213_562_373_095))).collect();
    let f: Vec<f64> = (0..N).map(|i| 1e-18 * (u01(i, 0.732_050_807_568_877) - 0.5)).collect();
    let (ut, kt, ft) = (to_tiles(&u), to_tiles(&k), to_tiles(&f));
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get() / 2).max(1);
    let fresh = || -> Vec<Tile> { (0..TX * TY).map(|_| vec![0.0; TS * TS].into_boxed_slice()).collect() };
    let mut flat = vec![0.0; N];

    println!("the operator, {W} x {H}, ns per cell (1 thread | {threads} threads), and whether the bits are flat's");
    let mut out = vec![0.0; N];
    let line = |name: &str, t1: f64, tn: f64, same: bool| println!("  {name:11} {t1:6.2} | {tn:6.2}   {}", if same { "same bits" } else { "DIFFERENT BITS" });
    let mut t = |th| best(|| par(th, out.chunks_mut(W * TS).enumerate().collect(), |(b, o)| apply_flat_band(o, b * TS, black_box(&u), &k)));
    let (a1, an) = (t(1), t(threads));
    let want = digest(&out);
    line("flat", a1, an, true);
    let mut ot = fresh();
    let mut t = |th| best(|| par(th, ot.iter_mut().enumerate().collect(), |(t, o)| apply_tile_once(o, t, black_box(&ut), &kt)));
    let (a1, an) = (t(1), t(threads));
    to_flat(&ot, &mut flat);
    line("tiles/once", a1, an, digest(&flat) == want);
    let mut t = |th| {
        best(|| {
            par(th, ot.iter_mut().enumerate().collect(), |(t, o)| {
                let (mut su, mut sk) = ([0.0; PS * PS], [0.0; PS * PS]);
                apply_tile_padded(o, t, black_box(&ut), &kt, &mut su, &mut sk)
            })
        })
    };
    let (a1, an) = (t(1), t(threads));
    to_flat(&ot, &mut flat);
    line("tiles/pad", a1, an, digest(&flat) == want);
    let mut t = |th| best(|| par(th, ot.iter_mut().enumerate().collect(), |(t, o)| apply_tile_per_cell(o, t, black_box(&ut), &kt)));
    let (a1, an) = (t(1), t(threads));
    to_flat(&ot, &mut flat);
    line("tiles/cell", a1, an, digest(&flat) == want);

    println!("one half-sweep of the smoother, ns per cell (1 thread | {threads} threads)");
    let mut work = u.clone();
    let mut color = 0;
    let in_place = best(|| {
        sweep_flat_in_place(black_box(&mut work), &k, &f, color);
        color ^= 1;
    });
    println!("  flat, in place        {in_place:6.2} |      -");
    let (mut a, mut b) = (u.clone(), vec![0.0; N]);
    let mut t = |th| {
        best(|| {
            par(th, b.chunks_mut(W * TS).enumerate().collect(), |(i, o)| sweep_flat_band(o, i * TS, black_box(&a), &k, &f, 0));
            std::mem::swap(&mut a, &mut b);
        })
    };
    let (s1, sn) = (t(1), t(threads));
    println!("  flat, out of place    {s1:6.2} | {sn:6.2}");
    let (mut a, mut b) = (ut.clone(), fresh());
    let mut t = |th| {
        best(|| {
            par(th, b.iter_mut().enumerate().collect(), |(t, o)| sweep_tile(o, t, black_box(&a), &kt, &ft, 0));
            std::mem::swap(&mut a, &mut b);
        })
    };
    let (s1, sn) = (t(1), t(threads));
    println!("  tiles, out of place   {s1:6.2} | {sn:6.2}");

    // the same four half-sweeps three ways must give the same field
    let mut p = u.clone();
    let (mut fa, mut fb) = (u.clone(), vec![0.0; N]);
    let (mut ta, mut tb) = (ut.clone(), fresh());
    for sweep in 0..4 {
        let c = sweep % 2;
        sweep_flat_in_place(&mut p, &k, &f, c);
        par(threads, fb.chunks_mut(W * TS).enumerate().collect(), |(i, o)| sweep_flat_band(o, i * TS, &fa, &k, &f, c));
        std::mem::swap(&mut fa, &mut fb);
        par(threads, tb.iter_mut().enumerate().collect(), |(t, o)| sweep_tile(o, t, &ta, &kt, &ft, c));
        std::mem::swap(&mut ta, &mut tb);
    }
    to_flat(&ta, &mut flat);
    println!("  after four half-sweeps: flat in place == flat out of place: {}; == tiles on {threads} threads: {}", digest(&p) == digest(&fa), digest(&p) == digest(&flat));

    let gather = best(|| to_flat(black_box(&ut), &mut flat));
    let spawn = best(|| par(threads, (0..threads).collect(), |_| ()));
    println!("copying one plane between tiles and a flat array: {gather:.2} ns per cell; starting {threads} threads once: {spawn:.2} ns per cell of a megapixel");
}
