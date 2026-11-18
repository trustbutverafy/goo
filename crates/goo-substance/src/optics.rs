//! From what a paste is made of to what light meets in it.
//!
//! A substance has a dielectric description (`Dielectric`): measured refractive index and extinction on a grid of
//! wavelengths, for one ray or for the two of a crystal; or, for a binder nobody has measured, one lossless
//! oscillator in the ultraviolet whose strength gives the index at the sodium line.
//!
//! The spectrum is cut into `Bands`, each sampled at a few wavelengths.
//!
//! A population of particles in a host of real index n_h has, for each unit of its volume share and at each
//! wavelength, an absorption and a scattering coefficient (1/m) and a scattering pattern, from Mie's sphere over
//! its distribution of sizes (16 points of Gauss and Hermite on the logarithm of the diameter, by volume) and
//! over its rays. Those depend on the host's index, which changes as paint dries, so they are worked once on a
//! grid of host indices from 1.00 to 1.80 (`Tables`) and read between its points by a cubic through four.
//!
//! A cell's liquids make its host: their indices mix by Lorentz and Lorenz's rule. Past the point where the
//! liquid no longer fills the gaps between packed particles, air fills what the liquid leaves and joins the mix
//! (assumed: one effective index for binder and air together; the Python engine takes the midpoint of two
//! bounds). The cell's absorption is its particles' and its liquids' own (4 pi k / lambda); its scattering is its
//! particles'.
//!
//! Crowded particles do not scatter as if each were alone: their places are not independent, and what they
//! scatter together in a direction is their own pattern times the structure factor of hard spheres (Percus and
//! Yevick's; `mie::structure_factor`). It takes most from the forward directions, so the scattering falls and
//! what is left is less forward. Each size is taken as if all the particles were its size, and every population
//! is crowded by all the particles in the cell together (both assumed). The tables therefore have a third axis,
//! the share of the film the particles fill, to 0.5: past that (a packed, dried film) hard spheres are out of
//! Percus and Yevick's range, and the share is taken as 0.5.

// several arrays side by side for each substance: an index says it plainest
#![allow(clippy::needless_range_loop)]

use crate::mie::{complex, roots, sphere_at_shares, Complex};
use crate::nk::{self, Constants};
use crate::{Particles, Paste};
use goo_core::Pool;
use goo_law::real::{exp, ln};
use goo_light::Paint;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

/// h c / e, eV m; the sodium line (m); the binders' oscillator (eV).
const HC_EV: f64 = 6.62607015e-34 * 299792458.0 / 1.602176634e-19;
const SODIUM: f64 = 589.3e-9;
const BINDER_EV: f64 = 10.0;

/// How a substance answers light.
#[derive(Clone, Copy)]
pub enum Dielectric {
    /// Measured rays, each with the weight it has in a particle taken at every orientation.
    Measured(&'static [(f64, &'static Constants)]),
    /// One lossless oscillator at 10 eV, of the strength that gives this index at the sodium line.
    Binder { n_d: f64 },
}

impl std::fmt::Debug for Dielectric {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Dielectric::Measured(rays) => {
                write!(f, "Measured({:?})", rays.iter().map(|r| r.1.file).collect::<Vec<_>>())
            }
            Dielectric::Binder { n_d } => write!(f, "Binder {{ n_d: {n_d} }}"),
        }
    }
}

impl Dielectric {
    /// Each ray's weight and complex index at a wavelength (m): between the grid's points by a straight line,
    /// beyond its ends held.
    pub fn rays(&self, lam: f64) -> Vec<(f64, Complex)> {
        match self {
            Dielectric::Measured(rays) => rays
                .iter()
                .map(|(weight, c)| {
                    let at = ((lam - nk::FIRST) / nk::STEP).clamp(0.0, (nk::POINTS - 1) as f64);
                    let i = (at.floor() as usize).min(nk::POINTS - 2);
                    let t = at - i as f64;
                    (
                        *weight,
                        complex(c.n[i] + t * (c.n[i + 1] - c.n[i]), c.k[i] + t * (c.k[i + 1] - c.k[i])),
                    )
                })
                .collect(),
            Dielectric::Binder { n_d } => {
                let (e, e_d) = (HC_EV / lam, HC_EV / SODIUM);
                let eps =
                    1.0 + (n_d * n_d - 1.0) * (BINDER_EV * BINDER_EV - e_d * e_d) / (BINDER_EV * BINDER_EV - e * e);
                vec![(1.0, complex(eps.sqrt(), 0.0))]
            }
        }
    }
    /// Whether the wavelength lies where every ray was measured.
    pub fn described(&self, lam: f64) -> bool {
        match self {
            Dielectric::Measured(rays) => rays.iter().all(|(_, c)| c.range.0 <= lam && lam <= c.range.1),
            Dielectric::Binder { .. } => true,
        }
    }
}

/// The spectrum in bands: each a centre and a width (m).
#[derive(Clone, Debug)]
pub struct Bands {
    pub centres: Vec<f64>,
    pub widths: Vec<f64>,
}

impl Bands {
    /// 18 bands 20 nm wide from 380 to 740 nm.
    pub fn visible() -> Bands {
        Bands {
            centres: (0..18).map(|b| (390.0 + 20.0 * b as f64) * 1e-9).collect(),
            widths: vec![20e-9; 18],
        }
    }
    pub fn count(&self) -> usize {
        self.centres.len()
    }
    /// The wavelengths a band is sampled at: the middles of equal parts about 10 nm wide, eight at most.
    pub fn samples(&self, band: usize) -> Vec<f64> {
        let (c, w) = (self.centres[band], self.widths[band]);
        let n = ((w / 10e-9).round() as usize).clamp(1, 8);
        (0..n).map(|k| c - 0.5 * w + w * (k as f64 + 0.5) / n as f64).collect()
    }
}

/// Gauss and Hermite's 16 points for the weight e^(-t^2 / 2), and their weights made to add to 1.
fn gauss_hermite() -> &'static (Vec<f64>, Vec<f64>) {
    static NODES: OnceLock<(Vec<f64>, Vec<f64>)> = OnceLock::new();
    NODES.get_or_init(|| {
        let n = 16;
        let he = |x: f64, order: usize| -> f64 {
            let (mut a, mut b) = (1.0, x);
            for k in 1..order {
                let c = x * b - k as f64 * a;
                a = b;
                b = c;
            }
            if order == 0 {
                1.0
            } else {
                b
            }
        };
        let t = roots(|x| he(x, n), -9.0, 9.0, 4096);
        assert_eq!(t.len(), n);
        let w: Vec<f64> = t.iter().map(|x| 1.0 / he(*x, n - 1).powi(2)).collect();
        let all: f64 = w.iter().sum();
        (t, w.iter().map(|w| w / all).collect())
    })
}

/// A population's absorption and scattering coefficients for each unit of its volume share (1/m) and the first
/// `moments` moments of its scattering pattern (chi_0 = 1 on), at one wavelength in a host of real index `host`,
/// where particles fill each of `shares` of the film: one answer for each share.
pub fn population(p: &Particles, lam: f64, host: f64, moments: usize, shares: &[f64]) -> Vec<(f64, f64, Vec<f64>)> {
    let (t, w) = gauss_hermite();
    let s = ln(p.sigma_g.max(1.0));
    let sizes: Vec<(f64, f64)> = if s < 1e-9 {
        vec![(p.d50, 1.0)]
    } else {
        t.iter().zip(w).map(|(t, w)| (p.d50 * exp(s * t), *w)).collect()
    };
    let mut sums = vec![(0.0, 0.0, vec![0.0; moments]); shares.len()];
    for (ray, m) in p.optics.rays(lam) {
        let relative = complex(m.re / host, m.im / host);
        for (d, weight) in &sizes {
            let per_volume = ray * 1.5 * weight / d;
            for (sum, one) in sums
                .iter_mut()
                .zip(sphere_at_shares(relative, PI * d * host / lam, moments, shares))
            {
                sum.0 += per_volume * (one.q_ext - one.q_sca);
                sum.1 += per_volume * one.q_sca;
                for (c, m) in sum.2.iter_mut().zip(&one.chi) {
                    *c += per_volume * one.q_sca * m;
                }
            }
        }
    }
    sums.into_iter()
        .map(|(mu_a, mu_s, mut chi)| {
            if mu_s > 0.0 {
                chi.iter_mut().for_each(|c| *c /= mu_s);
            }
            // a particle that absorbs nothing leaves the rounding of two near-equal efficiencies, of either sign
            (mu_a.max(0.0), mu_s, chi)
        })
        .collect()
}

/// The host indices a population is tabulated at: 1.00 to 1.80, 0.01 apart.
pub const HOSTS: usize = 81;
/// The shares of the film filled by particles it is tabulated at: 0 to 0.5, 0.05 apart.
pub const SHARES: usize = 11;
const SHARE_STEP: f64 = 0.05;
/// How many moments of a pattern are kept beyond the zeroth: enough for eight diffuse directions.
pub const MOMENTS: usize = 16;
const KEPT: usize = 2 + MOMENTS;

/// One population's coefficients and pattern, in each band, on the grid of host indices and of shares.
#[derive(Clone, Debug)]
pub struct Tables {
    /// [band][share][host][absorption, scattering, chi_1 .. chi_16]
    at: Vec<Vec<Vec<[f64; KEPT]>>>,
}

/// The cubic through four equally spaced points (Catmull and Rom's), a fraction t of the way from the second to
/// the third.
fn cubic(p0: f64, p1: f64, p2: f64, p3: f64, t: f64) -> f64 {
    p1 + 0.5 * t * ((p2 - p0) + t * ((2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) + t * (3.0 * (p1 - p2) + p3 - p0)))
}

impl Tables {
    /// The population's tables in these bands. A population's tables are what its description makes them, so
    /// they are worked once in a run and kept.
    pub fn of(p: &Particles, bands: &Bands, pool: Pool) -> Arc<Tables> {
        static KEPT_TABLES: OnceLock<Mutex<HashMap<String, Arc<Tables>>>> = OnceLock::new();
        let key = format!(
            "{} {:?} {:?} {:?} {:?} {:?}",
            p.name,
            p.d50.to_bits(),
            p.sigma_g.to_bits(),
            p.optics,
            bands.centres,
            bands.widths
        );
        let kept = KEPT_TABLES.get_or_init(Default::default);
        if let Some(t) = kept.lock().unwrap().get(&key) {
            return t.clone();
        }
        let shares: Vec<f64> = (0..SHARES).map(|k| SHARE_STEP * k as f64).collect();
        // [host][band][share]
        let per_host: Vec<Vec<Vec<[f64; KEPT]>>> = pool.map(HOSTS, |h| {
            let host = 1.0 + 0.01 * h as f64;
            (0..bands.count())
                .map(|b| {
                    let samples = bands.samples(b);
                    let mut mean = vec![[0.0; KEPT]; SHARES];
                    for lam in &samples {
                        for (mean, (a, s, chi)) in mean.iter_mut().zip(population(p, *lam, host, MOMENTS + 1, &shares))
                        {
                            mean[0] += a / samples.len() as f64;
                            mean[1] += s / samples.len() as f64;
                            // a band's pattern is its samples' patterns weighted by what each scatters
                            for l in 1..=MOMENTS {
                                mean[1 + l] += s * chi[l] / samples.len() as f64;
                            }
                        }
                    }
                    for mean in mean.iter_mut() {
                        if mean[1] > 0.0 {
                            for l in 1..=MOMENTS {
                                mean[1 + l] /= mean[1];
                            }
                        }
                    }
                    mean
                })
                .collect()
        });
        let at = (0..bands.count())
            .map(|b| {
                (0..SHARES)
                    .map(|k| per_host.iter().map(|h| h[b][k]).collect())
                    .collect()
            })
            .collect();
        let made = Arc::new(Tables { at });
        kept.lock().unwrap().insert(key, made.clone());
        made
    }
    /// The band's values at a host index and a share of the film filled by particles: by the cubic through the
    /// four grid points round it each way. A share past the table's last is read as the last.
    pub fn read(&self, band: usize, host: f64, share: f64) -> [f64; KEPT] {
        let x = ((host - 1.0) / 0.01).clamp(0.0, (HOSTS - 1) as f64);
        let i = (x.floor() as usize).min(HOSTS - 2);
        let t = x - i as f64;
        // Beyond an end of the grid the cubic's fourth point is the straight line through the last two carried on:
        // holding the end value there would pull the curve flat.
        let along_host = |row: &[[f64; KEPT]]| -> [f64; KEPT] {
            std::array::from_fn(|k| {
                let before = if i > 0 {
                    row[i - 1][k]
                } else {
                    2.0 * row[0][k] - row[1][k]
                };
                let after = if i + 2 < HOSTS {
                    row[i + 2][k]
                } else {
                    2.0 * row[HOSTS - 1][k] - row[HOSTS - 2][k]
                };
                cubic(before, row[i][k], row[i + 1][k], after, t)
            })
        };
        let y = (share / SHARE_STEP).clamp(0.0, (SHARES - 1) as f64);
        let j = (y.floor() as usize).min(SHARES - 2);
        let u = y - j as f64;
        let rows = &self.at[band];
        let (q1, q2) = (along_host(&rows[j]), along_host(&rows[j + 1]));
        let q0: [f64; KEPT] = if j > 0 {
            along_host(&rows[j - 1])
        } else {
            std::array::from_fn(|k| 2.0 * q1[k] - q2[k])
        };
        let q3: [f64; KEPT] = if j + 2 < SHARES {
            along_host(&rows[j + 2])
        } else {
            std::array::from_fn(|k| 2.0 * q2[k] - q1[k])
        };
        std::array::from_fn(|k| cubic(q0[k], q1[k], q2[k], q3[k], u))
    }
}

/// What light meets in a cell, in one band.
#[derive(Clone, Copy, Debug)]
pub struct Lit<const L: usize> {
    /// The paint: its scattering share and pattern.
    pub paint: Paint<f64, L>,
    /// Its optical thickness as a beam meets it: (absorption + scattering) x thickness.
    pub tau: f64,
    /// The index of the host: what the surface shows the air and the particles sit in.
    pub host: f64,
    /// m: the film's thickness as it stands, the air in its gaps included.
    pub thickness: f64,
    /// How far the liquid has drawn back below the top of the particles: 0 where liquid or binder still covers
    /// them (a smooth surface), 1 where the air in the gaps is as deep as a particle is wide (a rough one).
    /// ASSUMED: the depth of air over the particles' own diameter (the one of their ratio of volume to surface),
    /// no more than 1.
    pub exposed: f64,
}

/// A paste's optics in a set of bands.
#[derive(Clone, Debug)]
pub struct Optics<const NL: usize, const NP: usize> {
    pub bands: Bands,
    /// For each liquid, in each band: the mean of its index and of its extinction over the band's samples.
    liquids: [Vec<(f64, f64)>; NL],
    particles: [Arc<Tables>; NP],
}

impl<const NL: usize, const NP: usize> Optics<NL, NP> {
    /// Works the paste's tables (once in a run for each population).
    pub fn of(paste: &Paste<NL, NP>, bands: Bands, pool: Pool) -> Self {
        let liquids = std::array::from_fn(|i| {
            (0..bands.count())
                .map(|b| {
                    let samples = bands.samples(b);
                    let index = |lam: &f64| {
                        paste.liquids[i]
                            .optics
                            .rays(*lam)
                            .iter()
                            .fold((0.0, 0.0), |m, (w, c)| (m.0 + w * c.re, m.1 + w * c.im))
                    };
                    let sum = samples
                        .iter()
                        .map(index)
                        .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
                    (sum.0 / samples.len() as f64, sum.1 / samples.len() as f64)
                })
                .collect()
        });
        let particles = std::array::from_fn(|p| Tables::of(&paste.particles[p], &bands, pool));
        Optics {
            bands,
            liquids,
            particles,
        }
    }

    /// m: the thickness of the film in a cell holding these amounts, the air in its gaps included.
    pub fn thickness(&self, paste: &Paste<NL, NP>, liquids: &[f64; NL], particles: &[f64; NP]) -> f64 {
        let (liquid, solid): (f64, f64) = (liquids.iter().sum(), particles.iter().sum());
        let air = if solid > 0.0 {
            (solid * (1.0 / paste.packing(particles) - 1.0) - liquid).max(0.0)
        } else {
            0.0
        };
        liquid + solid + air
    }

    /// What light meets in a cell holding these amounts (m), in a band. None where the cell holds nothing.
    pub fn lit<const L: usize>(
        &self,
        paste: &Paste<NL, NP>,
        band: usize,
        liquids: &[f64; NL],
        particles: &[f64; NP],
    ) -> Option<Lit<L>> {
        const { assert!(L <= MOMENTS, "the tables keep sixteen moments") };
        let (liquid, solid): (f64, f64) = (liquids.iter().sum(), particles.iter().sum());
        if liquid + solid <= 0.0 {
            return None;
        }
        // the air in the gaps of packed particles that the liquid no longer fills
        let air = if solid > 0.0 {
            (solid * (1.0 / paste.packing(particles) - 1.0) - liquid).max(0.0)
        } else {
            0.0
        };
        let thickness = liquid + solid + air;
        // the host: the liquids and the air, by Lorentz and Lorenz
        let mut ll = 0.0;
        let mut absorbed = 0.0;
        for i in 0..NL {
            let (n, k) = self.liquids[i][band];
            let eps = n * n - k * k;
            ll += liquids[i] / (liquid + air) * (eps - 1.0) / (eps + 2.0);
            absorbed += liquids[i] / thickness * 4.0 * PI * k / self.bands.centres[band];
        }
        let host = ((1.0 + 2.0 * ll) / (1.0 - ll)).sqrt();
        // how crowded the particles are: all of them together, as a share of the film as it stands
        let crowding = solid / thickness;
        let (mut scattered, mut chi) = (0.0, [0.0; L]);
        let mut forward = 0.0;
        for p in 0..NP {
            if particles[p] > 0.0 {
                let share = particles[p] / thickness;
                let row = self.particles[p].read(band, host, crowding);
                absorbed += share * row[0];
                scattered += share * row[1];
                for l in 1..L {
                    chi[l] += share * row[1] * row[1 + l];
                }
                forward += share * row[1] * row[1 + L];
            }
        }
        if scattered > 0.0 {
            chi.iter_mut().for_each(|c| *c /= scattered);
            forward /= scattered;
        }
        chi[0] = 1.0;
        let extinction = absorbed + scattered;
        let omega = if extinction > 0.0 { scattered / extinction } else { 0.0 };
        let width: f64 =
            (0..NP).map(|p| particles[p] * paste.particles[p].sauter()).sum::<f64>() / solid.max(f64::MIN_POSITIVE);
        let exposed = if air > 0.0 { (air / width).min(1.0) } else { 0.0 };
        Some(Lit {
            paint: Paint { omega, chi, forward },
            tau: extinction * thickness,
            host,
            thickness,
            exposed,
        })
    }
}
