//! A layer, and the product of two.

// small dense linear algebra: indices are its notation
#![allow(clippy::needless_range_loop)]

use crate::{one, zero, Mat};
use goo_law::real::Real;

/// What a layer does to light: `r` and `t` send back up and on down the light arriving from above, `rp` and `tp`
/// send back down and on up the light arriving from below. Entry [i][j] is the share of the flux arriving in
/// channel j that leaves in channel i: so a column's sum is a share of power, and at most 1 for a layer that
/// only loses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer<R, const C: usize> {
    pub r: Mat<R, C>,
    pub t: Mat<R, C>,
    pub rp: Mat<R, C>,
    pub tp: Mat<R, C>,
}

#[inline(always)]
fn unit<R: Real, const C: usize>() -> Mat<R, C> {
    std::array::from_fn(|i| std::array::from_fn(|j| if i == j { one() } else { zero() }))
}
#[inline(always)]
fn mul<R: Real, const C: usize>(a: &Mat<R, C>, b: &Mat<R, C>) -> Mat<R, C> {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..C).fold(zero::<R>(), |s, k| s + a[i][k] * b[k][j])))
}
#[inline(always)]
fn add<R: Real, const C: usize>(a: &Mat<R, C>, b: &Mat<R, C>) -> Mat<R, C> {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + b[i][j]))
}
/// (1 - a)^-1 by elimination without exchanges: for layers that lose power, 1 - R'R is dominated by its diagonal.
#[inline(always)]
fn one_less_inverse<R: Real, const C: usize>(a: &Mat<R, C>) -> Mat<R, C> {
    let mut m: Mat<R, C> = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            if i == j {
                one::<R>() - a[i][j]
            } else {
                zero::<R>() - a[i][j]
            }
        })
    });
    let mut inv: Mat<R, C> = unit();
    for c in 0..C {
        let p = one::<R>() / m[c][c];
        for j in 0..C {
            m[c][j] = m[c][j] * p;
            inv[c][j] = inv[c][j] * p;
        }
        for r in 0..C {
            if r != c {
                let f = m[r][c];
                for j in 0..C {
                    m[r][j] = m[r][j] - f * m[c][j];
                    inv[r][j] = inv[r][j] - f * inv[c][j];
                }
            }
        }
    }
    inv
}

impl<R: Real, const C: usize> Layer<R, C> {
    /// The layer that is not there: everything passes.
    pub fn nothing() -> Self {
        Layer {
            r: [[zero(); C]; C],
            t: unit(),
            rp: [[zero(); C]; C],
            tp: unit(),
        }
    }
    /// A layer that is the same from both faces.
    pub fn alike(r: Mat<R, C>, t: Mat<R, C>) -> Self {
        Layer { r, t, rp: r, tp: t }
    }
}

/// `top` over `below` (Redheffer's star product): the light bouncing between the two is summed exactly.
#[inline(always)]
pub fn star<R: Real, const C: usize>(top: &Layer<R, C>, below: &Layer<R, C>) -> Layer<R, C> {
    let down = one_less_inverse(&mul(&top.rp, &below.r));
    let up = one_less_inverse(&mul(&below.r, &top.rp));
    Layer {
        r: add(&top.r, &mul(&mul(&mul(&top.tp, &below.r), &down), &top.t)),
        t: mul(&mul(&below.t, &down), &top.t),
        rp: add(&below.rp, &mul(&mul(&mul(&below.t, &top.rp), &up), &below.tp)),
        tp: mul(&mul(&top.tp, &up), &below.tp),
    }
}

/// The most power a layer gives back over what arrives, less one, over every channel and both faces: nothing
/// above rounding for a layer that only loses.
pub fn gained<const C: usize>(l: &Layer<f64, C>) -> f64 {
    let column = |a: &Mat<f64, C>, b: &Mat<f64, C>, j: usize| (0..C).map(|i| a[i][j] + b[i][j]).sum::<f64>() - 1.0;
    (0..C)
        .map(|j| column(&l.r, &l.t, j).max(column(&l.rp, &l.tp, j)))
        .fold(f64::NEG_INFINITY, f64::max)
}

/// Where the power of light arriving on a stack from above goes.
#[derive(Clone, Debug)]
pub struct Ledger {
    /// The power sent back up, in each channel.
    pub reflected: Vec<f64>,
    /// The power absorbed in each layer, top first.
    pub absorbed: Vec<f64>,
    /// The power leaving below the last layer.
    pub through: f64,
}

/// The ledger of a stack (top first) under `light`, the flux arriving in each channel: from the light crossing
/// each interface, down and up, which the product of what is above and the product of what is below give. A
/// layer has absorbed what entered it less what left.
pub fn ledger<const C: usize>(layers: &[Layer<f64, C>], light: &[f64; C]) -> Ledger {
    let apply =
        |m: &Mat<f64, C>, v: &[f64; C]| -> [f64; C] { std::array::from_fn(|i| (0..C).map(|j| m[i][j] * v[j]).sum()) };
    let mut above = vec![Layer::<f64, C>::nothing()];
    for l in layers {
        above.push(star(above.last().unwrap(), l));
    }
    let mut below = vec![Layer::<f64, C>::nothing(); layers.len() + 1];
    for j in (0..layers.len()).rev() {
        below[j] = star(&layers[j], &below[j + 1]);
    }
    let crossing: Vec<([f64; C], [f64; C])> = (0..=layers.len())
        .map(|j| {
            let down = apply(
                &one_less_inverse(&mul(&above[j].rp, &below[j].r)),
                &apply(&above[j].t, light),
            );
            (down, apply(&below[j].r, &down))
        })
        .collect();
    let power = |v: &[f64; C]| v.iter().sum::<f64>();
    Ledger {
        reflected: crossing[0].1.to_vec(),
        absorbed: (0..layers.len())
            .map(|j| {
                power(&crossing[j].0) + power(&crossing[j + 1].1) - power(&crossing[j].1) - power(&crossing[j + 1].0)
            })
            .collect(),
        through: power(&crossing[layers.len()].0),
    }
}
