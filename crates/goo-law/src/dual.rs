//! Dual numbers: exact derivatives of a law, by giving it numbers that carry them.
//!
//! These are the truth a written kernel is tested against. They are not the fast path: a gradient this way costs
//! about one evaluation per input (measured: twice a hand-written gradient at three substances).

#![allow(clippy::suspicious_arithmetic_impl)] // the product and quotient rules mix operators by nature

use crate::real::Real;
use std::ops::{Add, Div, Mul, Sub};

/// A value and its derivative along one direction.
#[derive(Copy, Clone, Debug)]
pub struct D1<T>(pub T, pub T);

impl<T: Real> Add for D1<T> {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        D1(self.0 + o.0, self.1 + o.1)
    }
}
impl<T: Real> Sub for D1<T> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        D1(self.0 - o.0, self.1 - o.1)
    }
}
impl<T: Real> Mul for D1<T> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        D1(self.0 * o.0, self.1 * o.0 + self.0 * o.1)
    }
}
impl<T: Real> Div for D1<T> {
    type Output = Self;
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        let v = self.0 / o.0;
        D1(v, (self.1 - v * o.1) / o.0)
    }
}
impl<T: Real> Real for D1<T> {
    #[inline(always)]
    fn c(x: f64) -> Self {
        D1(T::c(x), T::c(0.0))
    }
    #[inline(always)]
    fn ln(self) -> Self {
        D1(self.0.ln(), self.1 / self.0)
    }
    #[inline(always)]
    fn exp(self) -> Self {
        let e = self.0.exp();
        D1(e, e * self.1)
    }
    #[inline(always)]
    fn ln_share(self, rest: Self, inv_total: Self) -> Self {
        D1(
            self.0.ln_share(rest.0, inv_total.0),
            self.1 / self.0 + inv_total.1 / inv_total.0,
        )
    }
    #[inline(always)]
    fn if_positive(self, then: Self, otherwise: Self) -> Self {
        D1(
            self.0.if_positive(then.0, otherwise.0),
            self.0.if_positive(then.1, otherwise.1),
        )
    }
}

/// A value and its derivative with respect to each of P inputs: the whole gradient in one evaluation.
#[derive(Copy, Clone, Debug)]
pub struct DN<T, const P: usize>(pub T, pub [T; P]);

impl<T: Real, const P: usize> DN<T, P> {
    /// The inputs of a law, each seeded as the variable it is.
    pub fn inputs(x: &[T; P]) -> [Self; P] {
        std::array::from_fn(|i| DN(x[i], std::array::from_fn(|j| T::c(if i == j { 1.0 } else { 0.0 }))))
    }
}
impl<T: Real, const P: usize> Add for DN<T, P> {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        DN(self.0 + o.0, std::array::from_fn(|i| self.1[i] + o.1[i]))
    }
}
impl<T: Real, const P: usize> Sub for DN<T, P> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        DN(self.0 - o.0, std::array::from_fn(|i| self.1[i] - o.1[i]))
    }
}
impl<T: Real, const P: usize> Mul for DN<T, P> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        DN(self.0 * o.0, std::array::from_fn(|i| self.1[i] * o.0 + self.0 * o.1[i]))
    }
}
impl<T: Real, const P: usize> Div for DN<T, P> {
    type Output = Self;
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        let v = self.0 / o.0;
        DN(v, std::array::from_fn(|i| (self.1[i] - v * o.1[i]) / o.0))
    }
}
impl<T: Real, const P: usize> Real for DN<T, P> {
    #[inline(always)]
    fn c(x: f64) -> Self {
        DN(T::c(x), [T::c(0.0); P])
    }
    #[inline(always)]
    fn ln(self) -> Self {
        DN(self.0.ln(), std::array::from_fn(|i| self.1[i] / self.0))
    }
    #[inline(always)]
    fn exp(self) -> Self {
        let e = self.0.exp();
        DN(e, std::array::from_fn(|i| e * self.1[i]))
    }
    #[inline(always)]
    fn ln_share(self, rest: Self, inv_total: Self) -> Self {
        DN(
            self.0.ln_share(rest.0, inv_total.0),
            std::array::from_fn(|i| self.1[i] / self.0 + inv_total.1[i] / inv_total.0),
        )
    }
    #[inline(always)]
    fn if_positive(self, then: Self, otherwise: Self) -> Self {
        DN(
            self.0.if_positive(then.0, otherwise.0),
            std::array::from_fn(|i| self.0.if_positive(then.1[i], otherwise.1[i])),
        )
    }
}
