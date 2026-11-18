//! A cell exchanges a volatile substance with the air.
//!
//! The law is the boundary layer's, in activities: the volume leaving a cell per area and time is
//!
//! ```text
//! rate (a - a_air),      a = exp(v mu / kT)
//! ```
//!
//! with mu the substance's potential in the cell (from the mixing law), v its molecular volume, a_air the air's
//! activity of it (the humidity, for water) and `rate` the boundary layer's conductance over the liquid's density.
//! A cell with none of the substance has activity 0, so vapour condenses onto it at a finite rate. The Python
//! engine has this law too, but hands it to its world as a rate frozen over each step and linear in the potential,
//! and drops condensation onto a cell that holds none.
//!
//! The step is implicit: the amount e that leaves in dt solves
//!
//! ```text
//! e = dt rate (a(q - e) - a_air)
//! ```
//!
//! which is the minimising movement of this law's (convex, not quadratic) dissipation, so the free energy of film
//! and air cannot rise whatever dt. The left side minus the right rises with e, so the root is one and bracketed:
//! between nothing and all the cell holds when it evaporates, between what the air could give and nothing when it
//! condenses. Newton's steps are taken inside the bracket and replaced by bisection when they would leave it.
//!
//! `step` is one cell; `step_panel` is every wet cell of a panel of tiles, each on its own (the exchange has no
//! neighbours), so a panel that is the same everywhere is that one cell everywhere, to the bit.

use crate::panel::{Panel, Tile, TILE};
use goo_core::Pool;
use std::sync::Arc;

/// The air's side of the exchange of one volatile.
#[derive(Clone, Copy, Debug)]
pub struct Air {
    /// m/s per unit of activity difference: the boundary layer's mass conductance over the liquid's density.
    pub rate: f64,
    /// v / kT of the volatile, m^3/J.
    pub v_over_kt: f64,
    /// The air's activity of the volatile (relative humidity, for water). Greater than 0.
    pub activity: f64,
}

/// What one step of exchange did to a cell, per area of film.
#[derive(Clone, Copy, Debug, Default)]
pub struct Exchanged {
    /// The amount that left the cell, m (negative: condensed).
    pub left: f64,
    /// The work of the exchange against its force at the new state, J/m^2: e (mu - mu_air). Never negative.
    pub dissipated: f64,
    /// What the free energy of film and air fell by beyond that, J/m^2: the time step's own share. Never negative
    /// while the film's energy is convex in the volatile.
    pub numerical: f64,
    /// How many times the potential was evaluated.
    pub evaluations: u32,
}

/// One implicit step of exchange for a cell holding `q` of the volatile.
///
/// `potential(q)` gives the film's stored energy per area, the volatile's potential and that potential's derivative
/// with respect to its own amount, for the cell holding q of it and everything else unchanged.
pub fn step(q: f64, air: &Air, dt: f64, potential: impl Fn(f64) -> (f64, f64, f64)) -> Exchanged {
    assert!(
        q >= 0.0,
        "a cell holds {q:e} of its volatile: an amount below nothing is some step's fault before this one"
    );
    let activity = |mu: f64| goo_law::real::exp(air.v_over_kt * mu);
    let (f0, mu0, _) = potential(q);
    let mut evaluations = 1;
    let reach = dt * air.rate;
    // the bracket
    let (mut lo, mut hi) = if activity(mu0) > air.activity {
        (0.0, q)
    } else {
        (-reach * air.activity, 0.0)
    };
    let mut e = (reach * (activity(mu0) - air.activity)).clamp(lo, hi); // the explicit step, as a first guess
    if e >= q {
        e = 0.5 * q;
    }
    let (mut f1, mut mu1) = (f0, mu0);
    for _ in 0..80 {
        let (f, mu, dmu) = potential(q - e);
        evaluations += 1;
        (f1, mu1) = (f, mu);
        let a = activity(mu);
        let g = e - reach * (a - air.activity);
        if g > 0.0 {
            hi = e;
        } else {
            lo = e;
        }
        if g.abs() <= 4.0 * f64::EPSILON * (e.abs() + reach * (a + air.activity)) {
            break;
        }
        let newton = e - g / (1.0 + reach * a * air.v_over_kt * dmu);
        let next = if newton > lo && newton < hi {
            newton
        } else {
            0.5 * (lo + hi)
        };
        if next == e {
            break;
        }
        e = next;
    }
    let mu_air = air.activity.ln() / air.v_over_kt;
    let dissipated = e * (mu1 - mu_air);
    Exchanged {
        left: e,
        dissipated,
        numerical: -(f1 - f0 + mu_air * e) - dissipated,
        evaluations,
    }
}

/// What a step of exchange did to a panel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExchangedPanel {
    /// m^3: the volume that left the panel (negative: condensed onto it).
    pub left: f64,
    /// J: what the free energy of film and air fell by through the law; and the step's own share.
    pub dissipated: f64,
    pub numerical: f64,
    /// How many times the potential was worked out.
    pub evaluations: u64,
}

/// Every wet cell of a panel exchanges its volatile, plane `volatile`, with the air for `dt`: `step` in each
/// cell, on `pool`'s threads, whose number changes nothing in the result. `potential(cell, q)` is the mixing law
/// as `step` wants it for that cell with the volatile's amount put at `q`: (energy, the volatile's potential, its
/// own curvature). Bare ground takes nothing from the air and stays the same tiles. Each tile's entries are added
/// in the order of its cells, then the tiles in order.
pub fn step_panel<const P: usize, W>(
    panel: &mut Panel<P>,
    volatile: usize,
    air: &Air,
    dt: f64,
    potential: W,
    pool: Pool,
) -> ExchangedPanel
where
    W: Fn(&[f64; P], f64) -> (f64, f64, f64) + Sync,
{
    let cells = TILE * TILE;
    let made = pool.map(panel.tiles().len(), |k| {
        let old = &panel.tiles()[k];
        let mut booked = ExchangedPanel::default();
        if !old.wet() {
            return (old.clone(), booked);
        }
        let mut new: Vec<f64> = (0..P).flat_map(|i| old.plane(i).iter().copied()).collect();
        for at in 0..cells {
            let cell: [f64; P] = std::array::from_fn(|i| old.plane(i)[at]);
            if cell.iter().sum::<f64>() > 0.0 {
                let x = step(cell[volatile], air, dt, |q| potential(&cell, q));
                new[volatile * cells + at] = cell[volatile] - x.left;
                booked.left += x.left;
                booked.dissipated += x.dissipated;
                booked.numerical += x.numerical;
                booked.evaluations += x.evaluations as u64;
            }
        }
        (Arc::new(Tile::new(new, true)), booked)
    });
    let area = panel.dx() * panel.dx();
    let mut total = ExchangedPanel::default();
    for (_, b) in &made {
        total.left += b.left * area;
        total.dissipated += b.dissipated * area;
        total.numerical += b.numerical * area;
        total.evaluations += b.evaluations;
    }
    panel.replace(made.into_iter().map(|m| m.0).collect());
    total
}
