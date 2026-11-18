//! Light in a painting.
//!
//! Light crossing a horizontal plane of the film is a list of fluxes (power per area), one for each of N diffuse
//! directions (`Streams`) and one for a beam, a single exact direction. Every layer a painting has, a slab of
//! paint, a surface, the ground, is one kind of object, a `Layer`: what it sends back and what it sends on, for
//! light from above and for light from below. Layers compose by one product (`layer::star`), which is
//! associative, so a stack is a product and a part of a stack that does not change is worked once.
//!
//! The number of directions is a size, `C` (the N diffuse ones and the beam). With one diffuse direction a slab is
//! Kubelka and Munk's, to rounding, which is a test here and not a formula in the code; with four, what a camera
//! reads is within about a hundredth of what sixteen give, where two fluxes are out by several hundredths for a
//! glaze, a thin wash or a coloured body (spikes/light.rs).
//!
//! A slab comes from its modes (`slab`, after spikes/modes.rs): what depends on the paint's scattering alone is
//! worked once (`Modes`), and a thickness and a beam's direction then cost two small symmetric solves. Paint that
//! absorbs nothing needs no special case, nor does a slab of no thickness.
//!
//! Everything a cell would need many times is written once over `Root` (goo-law's kinds of number, with a square
//! root), with every choice by `if_positive` and no branch, so that one cell at a time and several at a time give
//! the same bits.
//!
//! Cost, for one cell and one band, four cells at a time (2026-11-17, a busy i9-9880H; `bin/bench.rs`): with four
//! diffuse directions a paint's modes take 465 ns, a slab from them 189 and a product 125; with one, 7, 21 and
//! 6.5; with eight, 2,441, 954 and 981. One cell at a time is about three times slower for the modes and the slab
//! and little slower for the product, which the compiler already works several numbers at a time within one
//! cell's matrices. A product is about 1,750 multiplications and additions with four directions, and that is what
//! it costs. So a look of a megapixel in 18 bands from nothing, at four directions, is about 16 s on one thread:
//! the modes are worth working once for each composition and not once for each cell, a stack that has not
//! changed is worth keeping, and one direction is there as a size for a quick look.
//!
//! What a layer is made of (pigments' scattering by Mie, the liquids' index) is goo-substance's. A rough or a
//! tilted surface, and a layer that emits or amplifies: not here yet. `camera` turns a reading in bands into a colour; its observer and
//! its daylight are stand-ins, marked there.

pub mod boundary;
pub mod camera;
pub mod layer;
pub mod slab;
pub mod streams;

pub use layer::{star, Layer};
pub use slab::{slab, Modes, Paint};
pub use streams::Streams;

use goo_law::real::{Lanes, Real};

/// A kind of number that also has a square root. IEEE 754 fixes the square root's every bit, so it is the same
/// in every kind.
pub trait Root: Real {
    fn sqrt(self) -> Self;
}
impl Root for f64 {
    #[inline(always)]
    fn sqrt(self) -> f64 {
        f64::sqrt(self)
    }
}
impl<const N: usize> Root for Lanes<N> {
    #[inline(always)]
    fn sqrt(self) -> Self {
        Lanes(self.0.map(f64::sqrt))
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
impl Root for goo_law::real::avx2::F4 {
    #[inline(always)]
    fn sqrt(self) -> Self {
        // SAFETY: this impl is compiled only with AVX2 enabled for the whole crate.
        goo_law::real::avx2::F4(unsafe { std::arch::x86_64::_mm256_sqrt_pd(self.0) })
    }
}

/// The kind of number the light is worked in where there are many cells: four at once where the build has AVX2,
/// else one.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub type Best = goo_law::real::avx2::F4;
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
pub type Best = f64;

/// C x C numbers, in rows.
pub type Mat<R, const C: usize> = [[R; C]; C];

#[inline(always)]
pub(crate) fn zero<R: Real>() -> R {
    R::c(0.0)
}
#[inline(always)]
pub(crate) fn one<R: Real>() -> R {
    R::c(1.0)
}
#[inline(always)]
pub(crate) fn abs<R: Real>(x: R) -> R {
    x.if_positive(x, zero::<R>() - x)
}
#[inline(always)]
pub(crate) fn least<R: Real>(a: R, b: R) -> R {
    (a - b).if_positive(b, a)
}
#[inline(always)]
pub(crate) fn most<R: Real>(a: R, b: R) -> R {
    (a - b).if_positive(a, b)
}

#[cfg(test)]
mod tests;
