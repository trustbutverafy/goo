//! The numbers a law can be compiled for.
//!
//! A law is an ordinary function generic over `Real`. What it means depends on the number it is given: a plain
//! `f64` gives its value in one cell, `Lanes` its value in several cells at once, a dual number (`crate::dual`)
//! its exact derivatives, and a symbol (`crate::sym`) the expression itself, from which a kernel is written.

use std::ops::{Add, Div, Mul, Sub};

pub trait Real: Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> {
    /// A constant.
    fn c(x: f64) -> Self;
    /// The natural logarithm, by `ln` below wherever it is evaluated.
    fn ln(self) -> Self;
    /// The exponential, by `exp` below wherever it is evaluated.
    fn exp(self) -> Self;
    /// ln(self / total), the logarithm of a share, where `rest` is the sum of everything else and `inv_total` is
    /// 1 / (self + rest). Mathematically ln(self * inv_total). It exists because that product is near 1 where a
    /// substance is nearly alone, and a logarithm near 1 keeps only as many digits as its argument has of
    /// distance from 1. There, the distance is computed directly: ln(1 - rest * inv_total), corrected for the
    /// rounding of the subtraction. For positive `self`.
    fn ln_share(self, rest: Self, inv_total: Self) -> Self;
    /// ln(1 - self) for self in [0, 1), keeping its digits where self is small: the subtraction's rounding is
    /// recovered exactly and taken off. Made of the other operations, so every kind of number has it, with its
    /// derivative, and a kernel written from it carries the correction.
    #[inline(always)]
    fn ln_1m(self) -> Self {
        let u = Self::c(1.0) - self;
        u.ln() - ((u - Self::c(1.0)) + self)
    }
    /// `then` where self is greater than zero, `otherwise` elsewhere: how a law changes form. Both sides are
    /// always computed (in lanes each cell takes its own), so a law must keep the side it does not take finite:
    /// give the unused formula an argument it is defined at, chosen by the same test. Its derivative is the
    /// derivative of the side taken; the test itself is not differentiated.
    fn if_positive(self, then: Self, otherwise: Self) -> Self;
}

/// `Real::ln_share` on plain numbers; every other kind of number does this per element.
#[inline(always)]
pub fn ln_share(part: f64, rest: f64, inv_total: f64) -> f64 {
    let away = rest * inv_total; // the others' share: how far this share is from 1
    let near = 1.0 - away;
    // the larger share: ln(1 - away), plus what the subtraction rounded off (exact by Sterbenz, since near >= 1/2)
    // the smaller share: the plain product, which has all its digits
    let (u, lost) = if part > rest {
        (near, (near - 1.0) + away)
    } else {
        (part * inv_total, 0.0)
    };
    ln(u) - lost
}

/// goo's logarithm: the classical reduction x = 2^k (1 + f) and a polynomial in s = f / (2 + f) (constants from
/// fdlibm, public domain), written with + - * / and bit moves only. IEEE 754 fixes each of those, so the result
/// has the same bits on every machine and in every lane. For positive, finite, normal x.
#[inline(always)]
#[allow(clippy::excessive_precision)] // the published constants, digit for digit
pub fn ln(x: f64) -> f64 {
    const LG: [f64; 7] = [
        6.666666666666735130e-01,
        3.999999999940941908e-01,
        2.857142874366239149e-01,
        2.222219843214978396e-01,
        1.818357216161805012e-01,
        1.531383769920937332e-01,
        1.479819860511658591e-01,
    ];
    let bits = x.to_bits();
    let mut hx = (bits >> 32) as u32;
    hx = hx.wrapping_add(0x3ff0_0000 - 0x3fe6_a09e);
    let k = ((hx >> 20) as i32 - 0x3ff) as f64;
    hx = (hx & 0x000f_ffff) + 0x3fe6_a09e;
    let f = f64::from_bits(((hx as u64) << 32) | (bits & 0xffff_ffff)) - 1.0;
    let (hfsq, s) = (0.5 * f * f, f / (2.0 + f));
    let z = s * s;
    let w = z * z;
    let r = z * (LG[0] + w * (LG[2] + w * (LG[4] + w * LG[6]))) + w * (LG[1] + w * (LG[3] + w * LG[5]));
    k * 6.93147180369123816490e-01 - ((hfsq - (s * (hfsq + r) + k * 1.90821492927058770002e-10)) - f)
}

/// goo's exponential: x = k ln 2 + r with |r| <= ln 2 / 2, a rational form in r (constants from fdlibm, public
/// domain), then times 2^k. Like `ln`, made of operations IEEE 754 fixes, so the same bits everywhere. For x in
/// [-700, 700]; outside, the result is not meaningful (no branch guards it).
#[inline(always)]
#[allow(clippy::excessive_precision)] // the published constants, digit for digit
pub fn exp(x: f64) -> f64 {
    const P: [f64; 5] = [
        1.66666666666666019037e-01,
        -2.77777777770155933842e-03,
        6.61375632143793436117e-05,
        -1.65339022054652515390e-06,
        4.13813679705723846039e-08,
    ];
    let k = (x * std::f64::consts::LOG2_E + 0.5).floor();
    let hi = x - k * 6.93147180369123816490e-01;
    let lo = k * 1.90821492927058770002e-10;
    let r = hi - lo;
    let t = r * r;
    let c = r - t * (P[0] + t * (P[1] + t * (P[2] + t * (P[3] + t * P[4]))));
    let y = 1.0 - ((lo - (r * c) / (2.0 - c)) - hi);
    y * f64::from_bits(((k as i64 + 1023) as u64) << 52)
}

impl Real for f64 {
    #[inline(always)]
    fn c(x: f64) -> f64 {
        x
    }
    #[inline(always)]
    fn ln(self) -> f64 {
        ln(self)
    }
    #[inline(always)]
    fn exp(self) -> f64 {
        exp(self)
    }
    #[inline(always)]
    fn ln_share(self, rest: f64, inv_total: f64) -> f64 {
        ln_share(self, rest, inv_total)
    }
    #[inline(always)]
    fn if_positive(self, then: f64, otherwise: f64) -> f64 {
        if self > 0.0 {
            then
        } else {
            otherwise
        }
    }
}

/// N cells at once, element by element. No intrinsics: fixed-size arrays that the compiler turns into vector code.
/// Every operation acts on each element alone, so a lane's bits are the scalar's.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Lanes<const N: usize>(pub [f64; N]);

macro_rules! lanes_op {
    ($tr:ident, $f:ident, $op:tt) => {
        impl<const N: usize> $tr for Lanes<N> {
            type Output = Self;
            #[inline(always)]
            fn $f(self, o: Self) -> Self {
                let mut r = self.0;
                for i in 0..N {
                    r[i] = self.0[i] $op o.0[i];
                }
                Lanes(r)
            }
        }
    };
}
lanes_op!(Add, add, +);
lanes_op!(Sub, sub, -);
lanes_op!(Mul, mul, *);
lanes_op!(Div, div, /);

impl<const N: usize> Real for Lanes<N> {
    #[inline(always)]
    fn c(x: f64) -> Self {
        Lanes([x; N])
    }
    #[inline(always)]
    fn ln(self) -> Self {
        let mut r = self.0;
        for x in &mut r {
            *x = ln(*x);
        }
        Lanes(r)
    }
    #[inline(always)]
    fn exp(self) -> Self {
        let mut r = self.0;
        for x in &mut r {
            *x = exp(*x);
        }
        Lanes(r)
    }
    #[inline(always)]
    fn ln_share(self, rest: Self, inv_total: Self) -> Self {
        let mut r = self.0;
        for (i, x) in r.iter_mut().enumerate() {
            *x = ln_share(*x, rest.0[i], inv_total.0[i]);
        }
        Lanes(r)
    }
    #[inline(always)]
    fn if_positive(self, then: Self, otherwise: Self) -> Self {
        let mut r = self.0;
        for (i, x) in r.iter_mut().enumerate() {
            *x = if *x > 0.0 { then.0[i] } else { otherwise.0[i] };
        }
        Lanes(r)
    }
}

/// A `Real` that is a pack of plain numbers side by side, which a loop over cells can load from and store to planes.
pub trait Pack: Real {
    /// How many cells it holds.
    const CELLS: usize;
    fn load(from: &[f64]) -> Self;
    fn store(self, to: &mut [f64]);
}
impl Pack for f64 {
    const CELLS: usize = 1;
    #[inline(always)]
    fn load(from: &[f64]) -> f64 {
        from[0]
    }
    #[inline(always)]
    fn store(self, to: &mut [f64]) {
        to[0] = self;
    }
}
impl<const N: usize> Pack for Lanes<N> {
    const CELLS: usize = N;
    #[inline(always)]
    fn load(from: &[f64]) -> Self {
        Lanes(from[..N].try_into().unwrap())
    }
    #[inline(always)]
    fn store(self, to: &mut [f64]) {
        to[..N].copy_from_slice(&self.0);
    }
}

/// Four cells in one AVX2 register, by the instructions themselves. The same operations in the same order as the
/// scalar code, one per element, so the bits are the scalar's (tested). Compiled only where AVX2 is switched on.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub mod avx2 {
    use super::{Pack, Real};
    use std::arch::x86_64::*;
    use std::ops::{Add, Div, Mul, Sub};

    #[derive(Copy, Clone)]
    pub struct F4(pub __m256d);

    macro_rules! op {
        ($tr:ident, $f:ident, $i:ident) => {
            impl $tr for F4 {
                type Output = F4;
                #[inline(always)]
                fn $f(self, o: F4) -> F4 {
                    // SAFETY: this module is compiled only with AVX2 enabled for the whole crate.
                    F4(unsafe { $i(self.0, o.0) })
                }
            }
        };
    }
    op!(Add, add, _mm256_add_pd);
    op!(Sub, sub, _mm256_sub_pd);
    op!(Mul, mul, _mm256_mul_pd);
    op!(Div, div, _mm256_div_pd);

    impl Real for F4 {
        #[inline(always)]
        fn c(x: f64) -> F4 {
            // SAFETY: as above.
            F4(unsafe { _mm256_set1_pd(x) })
        }
        /// `super::ln`, four at a time: each line is that function's line.
        #[inline(always)]
        #[allow(clippy::excessive_precision)] // the published constants, digit for digit
        fn ln(self) -> F4 {
            let k = |x: f64| F4::c(x);
            // SAFETY: as above; the integer steps are the scalar's bit moves on each 64-bit element.
            let (kf, f) = unsafe {
                let bits = _mm256_castpd_si256(self.0);
                let hx = _mm256_add_epi64(bits, _mm256_set1_epi64x(((0x3ff0_0000u64 - 0x3fe6_a09e) << 32) as i64));
                let e = _mm256_srli_epi64(hx, 52);
                let e = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
                    e,
                    _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0),
                ));
                let kf = _mm256_cvtepi32_pd(_mm_sub_epi32(e, _mm_set1_epi32(0x3ff)));
                let hi = _mm256_and_si256(hx, _mm256_set1_epi64x(0x000f_ffff_0000_0000u64 as i64));
                let hi = _mm256_add_epi64(hi, _mm256_set1_epi64x(0x3fe6_a09e_0000_0000u64 as i64));
                let lo = _mm256_and_si256(bits, _mm256_set1_epi64x(0x0000_0000_ffff_ffffu64 as i64));
                (F4(kf), F4(_mm256_castsi256_pd(_mm256_or_si256(hi, lo))) - k(1.0))
            };
            let (hfsq, s) = (k(0.5) * f * f, f / (k(2.0) + f));
            let z = s * s;
            let w = z * z;
            let r = z
                * (k(6.666666666666735130e-01)
                    + w * (k(2.857142874366239149e-01)
                        + w * (k(1.818357216161805012e-01) + w * k(1.479819860511658591e-01))))
                + w * (k(3.999999999940941908e-01)
                    + w * (k(2.222219843214978396e-01) + w * k(1.531383769920937332e-01)));
            kf * k(6.93147180369123816490e-01) - ((hfsq - (s * (hfsq + r) + kf * k(1.90821492927058770002e-10))) - f)
        }
        /// `super::exp`, four at a time: each line is that function's line.
        #[inline(always)]
        #[allow(clippy::excessive_precision)] // the published constants, digit for digit
        fn exp(self) -> F4 {
            let c = |x: f64| F4::c(x);
            // SAFETY: as above. floor is the scalar's; 2^k is built in each 64-bit element from k as a 32-bit integer.
            let (k, scale) = unsafe {
                let k = _mm256_floor_pd((self * c(std::f64::consts::LOG2_E) + c(0.5)).0);
                let bits = _mm256_slli_epi64(
                    _mm256_cvtepi32_epi64(_mm_add_epi32(_mm256_cvtpd_epi32(k), _mm_set1_epi32(1023))),
                    52,
                );
                (F4(k), F4(_mm256_castsi256_pd(bits)))
            };
            let hi = self - k * c(6.93147180369123816490e-01);
            let lo = k * c(1.90821492927058770002e-10);
            let r = hi - lo;
            let t = r * r;
            let p = c(1.66666666666666019037e-01)
                + t * (c(-2.77777777770155933842e-03)
                    + t * (c(6.61375632143793436117e-05)
                        + t * (c(-1.65339022054652515390e-06) + t * c(4.13813679705723846039e-08))));
            let cc = r - t * p;
            let y = c(1.0) - ((lo - (r * cc) / (c(2.0) - cc)) - hi);
            y * scale
        }
        #[inline(always)]
        fn ln_share(self, rest: F4, inv_total: F4) -> F4 {
            self.ln_share4(rest, inv_total)
        }
        #[inline(always)]
        fn if_positive(self, then: F4, otherwise: F4) -> F4 {
            // SAFETY: as above. The mask is all ones where self > 0.
            F4(unsafe {
                _mm256_blendv_pd(
                    otherwise.0,
                    then.0,
                    _mm256_cmp_pd::<_CMP_GT_OQ>(self.0, _mm256_setzero_pd()),
                )
            })
        }
    }
    impl F4 {
        /// `super::ln_share`, four at a time: both candidates are formed and each element takes its own.
        #[inline(always)]
        fn ln_share4(self, rest: F4, inv_total: F4) -> F4 {
            let away = rest * inv_total;
            let near = F4::c(1.0) - away;
            let lost = (near - F4::c(1.0)) + away;
            let far = self * inv_total;
            // SAFETY: as above. The mask is all ones where part > rest.
            let (u, lost) = unsafe {
                let larger = _mm256_cmp_pd::<_CMP_GT_OQ>(self.0, rest.0);
                (
                    F4(_mm256_blendv_pd(far.0, near.0, larger)),
                    F4(_mm256_and_pd(lost.0, larger)),
                )
            };
            u.ln() - lost
        }
    }
    impl Pack for F4 {
        const CELLS: usize = 4;
        #[inline(always)]
        fn load(from: &[f64]) -> F4 {
            let a: &[f64; 4] = from[..4].try_into().unwrap();
            // SAFETY: `a` is four readable f64; the load is unaligned.
            F4(unsafe { _mm256_loadu_pd(a.as_ptr()) })
        }
        #[inline(always)]
        fn store(self, to: &mut [f64]) {
            let a: &mut [f64; 4] = (&mut to[..4]).try_into().unwrap();
            // SAFETY: `a` is four writable f64; the store is unaligned.
            unsafe { _mm256_storeu_pd(a.as_mut_ptr(), self.0) }
        }
    }
}
