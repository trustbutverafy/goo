//! Some liquids and some populations of particles, taken together at 20 C.

use crate::{library, packing, Liquid, Particles, K_B, N_A, T_ROOM};
use goo_law::kernels as k;
use goo_law::real::{exp, ln, Real};
use goo_world::exchange::Air;
use std::f64::consts::PI;

/// `NL` liquids and `NP` populations of particles: what the mixing law needs of them, worked out once, and the
/// maps of a cell's composition.
#[derive(Clone, Debug)]
pub struct Paste<const NL: usize, const NP: usize> {
    pub liquids: [Liquid; NL],
    pub particles: [Particles; NP],
    /// J: kT at 20 C.
    pub kt: f64,
    /// 1/m^3: each liquid's molecules per volume (0 for a macromolecular phase), and the liquids' pair terms
    /// (J/m^3).
    pub cl: [f64; NL],
    pub b: [[f64; NL]; NL],
    /// For each population: particles per volume; its random close packing alone; its entry point and the linear
    /// term that goes with it; and the capillary entry pressure (Pa).
    pub cp: [f64; NP],
    pub phim: [f64; NP],
    pub xe: [f64; NP],
    pub a: [f64; NP],
    pub pie: [f64; NP],
    /// What the maps would otherwise work out again in every cell. For each liquid: the logarithm of its
    /// viscosity, and v / (6 pi r), its mobility times the liquids' viscosity (0 for a macromolecular phase).
    ln_eta: [f64; NL],
    drag: [f64; NL],
    /// For each liquid, how far it falls short of a solvent in softening a glass-former: 1 less what it
    /// plasticises by; for one that is itself a glass-former, 1 / (1 - its glass composition), which is more than
    /// all of it. Exactly nothing for a liquid that says nothing.
    short: [f64; NL],
    /// For each population: the number moments of d^0 to d^3 of what a unit volume of it holds, and
    /// E[1/d] E[d^3] / 18, its mobility times the paste's viscosity.
    moments: [[f64; 4]; NP],
    stokes: [f64; NP],
}

/// x_e in (0, phi_m) where a population's excess osmotic pressure x^2 psi'(x), in units of kT c, reaches `p`.
fn entry_point(p: f64, phim: f64) -> f64 {
    if p <= 0.0 {
        return 0.0;
    }
    let a = 2.5 - 1.0 / phim;
    let (mut lo, mut hi) = (0.0, phim);
    for _ in 0..200 {
        let m = 0.5 * (lo + hi);
        if 4.0 * m * m * (1.0 + a * m) - p * (1.0 - m / phim) < 0.0 {
            lo = m;
        } else {
            hi = m;
        }
    }
    0.5 * (lo + hi)
}

impl<const NL: usize, const NP: usize> Paste<NL, NP> {
    pub fn of(liquids: [Liquid; NL], particles: [Particles; NP]) -> Self {
        let kt = K_B * T_ROOM;
        let cl = liquids.map(|l| {
            if l.molar_mass.is_finite() {
                1.0 / l.molecular_volume()
            } else {
                0.0
            }
        });
        let b = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                if i == j {
                    0.0
                } else {
                    library::pair(&liquids[i], &liquids[j])
                }
            })
        });
        // the liquid that has to be forced into the gaps of a packed population is the one of highest tension
        let gamma = liquids.iter().filter_map(|l| l.surface_tension).fold(0.0, f64::max);
        let cp = particles.map(|p| 1.0 / p.particle_volume());
        let phim = particles.map(|p| packing(p.number_moment(1), p.number_moment(2), p.number_moment(3)));
        let pie: [f64; NP] = std::array::from_fn(|p| gamma * 6.0 * phim[p] / ((1.0 - phim[p]) * particles[p].sauter()));
        let xe: [f64; NP] = std::array::from_fn(|p| entry_point(pie[p] / (kt * cp[p]), phim[p]));
        // the linear term that makes a dry powder's free energy nothing
        let a = std::array::from_fn(|p| {
            if xe[p] > 0.0 {
                let aa = 2.5 - 1.0 / phim[p];
                let psi =
                    -4.0 * aa * phim[p] * xe[p] - 4.0 * phim[p] * (1.0 + aa * phim[p]) * Real::ln_1m(xe[p] / phim[p]);
                kt * cp[p] * psi + pie[p] * (1.0 / xe[p] - 1.0)
            } else {
                0.0
            }
        });
        let ln_eta = liquids.map(|l| ln(l.eta));
        let drag = liquids.map(|l| {
            if l.molar_mass.is_finite() {
                l.molecular_volume() / (6.0 * PI * l.radius())
            } else {
                0.0
            }
        });
        let short = liquids.map(|l| match (l.glass, l.plasticises) {
            (Some(glass), _) => {
                assert!(
                    (0.0..1.0).contains(&glass),
                    "{}: a glass composition is a share below 1",
                    l.name
                );
                1.0 / (1.0 - glass)
            }
            (None, Some(by)) => {
                assert!(
                    by >= 0.0,
                    "{}: a liquid that hardens a mixture says so with `glass`",
                    l.name
                );
                1.0 - by
            }
            (None, None) => 0.0,
        });
        let moments = particles.map(|p| std::array::from_fn(|k| p.number_moment(k as i32) / p.particle_volume()));
        let stokes = particles.map(|p| p.number_moment(-1) * p.number_moment(3) / 18.0);
        Paste {
            liquids,
            particles,
            kt,
            cl,
            b,
            cp,
            phim,
            xe,
            a,
            pie,
            ln_eta,
            drag,
            short,
            moments,
            stokes,
        }
    }

    /// Pa s: the liquids' own viscosity, as if no particles were in them. Infinite: a glass, or no liquid.
    ///
    /// Glass is the mixture's. Count each liquid's share y for how it softens: a solvent as 1, a liquid that
    /// plasticises by p as p, a glass-former b as -k_b, with k_b = s_b / (1 - s_b) and s_b its glass composition.
    /// D, the sum of the shares so counted, is how far the mixture is from a glass: at or below nothing it is one.
    /// Above, each glass-former carries exp(k_b y_b / D). The arithmetic below is that, written from each
    /// glass-former's side so that one binder among liquids that say nothing is worked exactly as it was when the
    /// rule knew only a binder and its solvent: exp(y_b s_b / (s - s_b)), s the share of everything else.
    pub fn liquid_viscosity(&self, liquids: &[f64; NL]) -> f64 {
        let all: f64 = liquids.iter().sum();
        if all <= 0.0 {
            return f64::INFINITY;
        }
        let mut log = 0.0;
        // three arrays side by side for each liquid: an index says it plainest
        #[allow(clippy::needless_range_loop)]
        for i in 0..NL {
            let y = liquids[i] / all;
            log += y * self.ln_eta[i];
            if let (Some(glass), true) = (self.liquids[i].glass, liquids[i] > 0.0) {
                // a glass-former. What the other liquids fall short of a solvent by is taken from the whole: what
                // is left of them is its solvent, as a share of itself and that. Among liquids that say nothing
                // nothing is taken, the whole is 1, and these lines are the old rule's to the bit
                let mut lost = 0.0;
                for j in 0..NL {
                    if j != i {
                        lost += self.short[j] * (liquids[j] / all);
                    }
                }
                let counted = 1.0 - lost;
                if counted <= 0.0 {
                    return f64::INFINITY;
                }
                let solvent = (1.0 - y - lost) / counted;
                if solvent <= glass {
                    return f64::INFINITY;
                }
                log += (y / counted) * glass / (solvent - glass);
            }
        }
        // goo's exponential is meaningful up to 700: past e^690 Pa s the liquid is a glass by any measure
        if log < 690.0 {
            exp(log)
        } else {
            f64::INFINITY
        }
    }

    /// Random close packing of the populations a cell holds, taken together.
    pub fn packing(&self, particles: &[f64; NP]) -> f64 {
        // one population alone packs as it was worked out to; a mixture by its joint distribution of diameters
        let mut present = particles.iter().enumerate().filter(|(_, q)| **q > 0.0).map(|(p, _)| p);
        match (present.next(), present.next()) {
            (None, _) => 0.634,
            (Some(only), None) => self.phim[only],
            _ => {
                let mut m = [0.0; 4];
                for (per_volume, q) in self.moments.iter().zip(particles) {
                    for (m, of_one) in m.iter_mut().zip(per_volume) {
                        *m += q * of_one;
                    }
                }
                packing(m[1] / m[0], m[2] / m[0], m[3] / m[0])
            }
        }
    }

    /// Pa s: the paste's viscosity given its liquids' own. Infinite where it does not flow.
    fn thickened(&self, eta_l: f64, liquids: &[f64; NL], particles: &[f64; NP]) -> f64 {
        let (l, p): (f64, f64) = (liquids.iter().sum(), particles.iter().sum());
        if p <= 0.0 || !eta_l.is_finite() {
            return eta_l;
        }
        let phim = self.packing(particles);
        let room = 1.0 - p / (p + l) / phim;
        if room > 0.0 {
            eta_l * exp(-2.5 * phim * ln(room))
        } else {
            f64::INFINITY
        }
    }

    /// Pa s: the paste's viscosity. Infinite where it does not flow: a glass, no liquid, or particles packed.
    pub fn viscosity(&self, liquids: &[f64; NL], particles: &[f64; NP]) -> f64 {
        self.thickened(self.liquid_viscosity(liquids), liquids, particles)
    }

    /// m^2/(Pa s): each liquid's and each population's mobility in a cell of this composition, D v / kT by Stokes
    /// and Einstein: a molecule in the liquids' viscosity, a particle in the paste's. Zero where it cannot move.
    pub fn mobilities(&self, liquids: &[f64; NL], particles: &[f64; NP]) -> ([f64; NL], [f64; NP]) {
        let eta_l = self.liquid_viscosity(liquids);
        let eta = self.thickened(eta_l, liquids, particles);
        // a viscosity without bound gives nothing
        (self.drag.map(|d| d / eta_l), self.stokes.map(|s| s / eta))
    }

    /// The air's side of liquid `i`'s exchange with it: air of this relative humidity (of that liquid's vapour)
    /// beyond a still layer `boundary_layer` thick (m). None if the liquid does not evaporate.
    pub fn air(&self, i: usize, humidity: f64, boundary_layer: f64) -> Option<Air> {
        let l = &self.liquids[i];
        let v = l.volatile?;
        let mass = v.d_vapour * l.molar_mass * v.p_sat / (K_B * N_A * T_ROOM * boundary_layer);
        Some(Air {
            rate: mass / l.rho,
            v_over_kt: l.molecular_volume() / self.kt,
            activity: humidity,
        })
    }
}

/// The kernels are written for each number of liquids and populations: this joins a `Paste` of that many to them.
macro_rules! with_particles {
    ($nl:literal, $np:literal, $paste:ident, $curvature:ident, $rest:ident, $particles:ident) => {
        impl goo_world::diffuse::Paste<$nl, $np> for Paste<$nl, $np> {
            fn kt_c(&self) -> [f64; $nl] {
                self.cl.map(|c| self.kt * c)
            }
            fn kt_cp(&self) -> [f64; $np] {
                self.cp.map(|c| self.kt * c)
            }
            fn energy(&self, liquids: &[f64; $nl], particles: &[f64; $np]) -> f64 {
                k::$paste(
                    liquids, particles, self.kt, &self.cl, &self.b, &self.cp, &self.phim, &self.xe, &self.a, &self.pie,
                )
                .0
            }
            fn rest(&self, liquids: &[f64; $nl]) -> [f64; $nl] {
                k::$rest(liquids, self.kt, &self.cl, &self.b)
            }
            fn exchange(&self, particles: &[f64; $np], liquid: f64) -> [f64; $np] {
                k::$particles(
                    particles, liquid, self.kt, &self.cp, &self.phim, &self.xe, &self.a, &self.pie,
                )
                .1
            }
            fn mobility(&self, liquids: &[f64; $nl], particles: &[f64; $np]) -> ([f64; $nl], [f64; $np]) {
                self.mobilities(liquids, particles)
            }
        }
        impl Paste<$nl, $np> {
            /// A cell's stored energy per area, liquid `i`'s potential in it, and that potential's derivative with
            /// respect to the liquid's own amount: what the exchange with the air reads.
            pub fn potential(&self, i: usize, liquids: &[f64; $nl], particles: &[f64; $np]) -> (f64, f64, f64) {
                let (f, mu, _) = k::$paste(
                    liquids, particles, self.kt, &self.cl, &self.b, &self.cp, &self.phim, &self.xe, &self.a, &self.pie,
                );
                let mut along = [0.0; $nl];
                along[i] = 1.0;
                let (h, _) = k::$curvature(
                    liquids,
                    particles,
                    &along,
                    &[0.0; $np],
                    self.kt,
                    &self.cl,
                    &self.b,
                    &self.cp,
                    &self.phim,
                    &self.xe,
                    &self.a,
                    &self.pie,
                );
                (f, mu[i], h[i])
            }
        }
    };
}
with_particles!(1, 1, paste_1_1, paste_curvature_1_1, mixing_rest_1, particles_1);
with_particles!(2, 1, paste_2_1, paste_curvature_2_1, mixing_rest_2, particles_1);
with_particles!(2, 2, paste_2_2, paste_curvature_2_2, mixing_rest_2, particles_2);
with_particles!(3, 1, paste_3_1, paste_curvature_3_1, mixing_rest_3, particles_1);

macro_rules! liquids_alone {
    ($nl:literal, $mixing:ident, $curvature:ident, $rest:ident) => {
        impl goo_world::diffuse::Paste<$nl, 0> for Paste<$nl, 0> {
            fn kt_c(&self) -> [f64; $nl] {
                self.cl.map(|c| self.kt * c)
            }
            fn kt_cp(&self) -> [f64; 0] {
                []
            }
            fn energy(&self, liquids: &[f64; $nl], _: &[f64; 0]) -> f64 {
                k::$mixing(liquids, self.kt, &self.cl, &self.b).0
            }
            fn rest(&self, liquids: &[f64; $nl]) -> [f64; $nl] {
                k::$rest(liquids, self.kt, &self.cl, &self.b)
            }
            fn exchange(&self, _: &[f64; 0], _: f64) -> [f64; 0] {
                []
            }
            fn mobility(&self, liquids: &[f64; $nl], particles: &[f64; 0]) -> ([f64; $nl], [f64; 0]) {
                self.mobilities(liquids, particles)
            }
        }
        impl Paste<$nl, 0> {
            /// As for a paste with particles: energy, liquid `i`'s potential, and its own derivative.
            pub fn potential(&self, i: usize, liquids: &[f64; $nl], _: &[f64; 0]) -> (f64, f64, f64) {
                let (f, mu) = k::$mixing(liquids, self.kt, &self.cl, &self.b);
                let mut along = [0.0; $nl];
                along[i] = 1.0;
                (
                    f,
                    mu[i],
                    k::$curvature(liquids, &along, self.kt, &self.cl, &self.b)[i],
                )
            }
        }
    };
}
liquids_alone!(1, mixing_1, mixing_curvature_1, mixing_rest_1);
liquids_alone!(2, mixing_2, mixing_curvature_2, mixing_rest_2);
liquids_alone!(3, mixing_3, mixing_curvature_3, mixing_rest_3);
