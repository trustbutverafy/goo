//! goo's substances: what each is, with where each number comes from, and the maps from a cell's composition to
//! what the world's laws read.
//!
//! A substance is a description: a few measured or stated numbers (`Liquid`, `Particles`), each with its source and
//! how far the source is to be trusted (`Source`, `Evidence`). Nothing here is fitted to make a picture come out.
//! A `Paste` is some liquids and some populations of particles taken together at 20 C: it works out once what the
//! mixing law needs (goo-law's kernels take it from there), and gives cell by cell the viscosity and each
//! substance's mobility. It answers goo-world's `Paste`, so the world's steps run on it directly.
//!
//! The laws, as goo's Python engine has them (its `maps.py` states their sources) unless a line says otherwise:
//!
//! ```text
//! mixing             Flory and Huggins among the liquids, each with kT / v of its molecule, and a pair term B
//! packing            Desmond and Weeks (2014) on the particles' number distribution of diameters
//! entry              where a population's osmotic pressure reaches the capillary entry pressure 6 gamma phi_m / ((1 - phi_m) d32)
//! liquids' viscosity Arrhenius: the logarithms mixed by share; a binder near its glass composition s_g carries
//!                    exp(y_b s_g / (s - s_g)), and at or below it the liquid is a glass and nothing moves
//! glass              the mixture's, on a line straight in the shares, as Fox's rule and Gordon and Taylor's both
//!                    are at one temperature: s above is what the other liquids come to once each is counted for
//!                    how it softens the binder (`Liquid::plasticises`; another glass-former as less than nothing)
//! paste's viscosity  Krieger and Dougherty: eta_l (1 - x / phi_m)^(-5/2 phi_m); packed, nothing moves
//! mobility           Stokes and Einstein: a molecule v / (6 pi eta_l r), a particle E[1/d] E[d^3] / (18 eta)
//! evaporation        a still boundary layer of air: D_v M p_sat / (R T delta) for each unit of activity
//! ```
//!
//! Where this library leaves the Python (decided 2026-11-17): gum arabic has a molecule. The Python calls it a
//! macromolecular phase of infinite molecular volume, which gives it no entropy of its own and no mobility, so a
//! gum wash never mixes with water there. Here it has the molar mass and hydrodynamic radius reported for the
//! arabinogalactan that is nine tenths of the gum; its radius for Stokes and Einstein is that measured one, not
//! the radius of a compact sphere of its volume (`Liquid::hydrodynamic_radius`). A liquid given an infinite molar
//! mass is still the Python's kind of phase, which is how the tests compare the two libraries number for number.
//!
//! And glass is the mixture's (2026-11-27, living paint's R1: docs/LIVING.md). The Python takes every liquid but
//! the binder for the binder's solvent, so a binder holding a quarter of anything else never sets. Here a liquid
//! says how it softens a glass-former (`Liquid::plasticises`) or that it is one (`Liquid::glass`), and one that
//! says nothing is a solvent, which keeps one binder among such liquids at the bits it had. The form is assumed:
//! Fox's rule and Gordon and Taylor's are named from memory and were not read for it.
//!
//! Light: each substance has a dielectric description (`optics`), a population's scattering comes from Mie's
//! sphere (`mie`) over its sizes, and `optics::Optics` gives, for a cell and a band, the paint goo-light takes.
//!
//! Not here: any temperature but 20 C; the liquids' pair term from cohesion parameters (the one pair there is, is
//! given); reactions; the ground. And the maps are for one cell at a time.

pub mod library;
pub mod look;
pub mod mie;
pub mod nk;
pub mod optics;
pub mod paste;

use goo_law::real::{exp, ln};

pub use paste::Paste;

/// J/K, 1/mol, exact; and the one temperature this library knows, 20 C.
pub const K_B: f64 = 1.380649e-23;
pub const N_A: f64 = 6.02214076e23;
pub const T_ROOM: f64 = 293.15;

/// How far a number is to be trusted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Evidence {
    /// Read in a primary reference and compared.
    Checked,
    /// Read where another source reports it: the primary was not read.
    Cited,
    /// A stated model assumption.
    Assumed,
    /// A plausible value with nothing behind it yet.
    Guessed,
}

/// Where one number of a description comes from.
#[derive(Clone, Copy, Debug)]
pub struct Source {
    pub of: &'static str,
    pub evidence: Evidence,
    pub from: &'static str,
}

/// What makes a liquid leave for the air.
#[derive(Clone, Copy, Debug)]
pub struct Volatile {
    /// Pa: its vapour's pressure over the pure liquid.
    pub p_sat: f64,
    /// m^2/s: its vapour's diffusivity in air.
    pub d_vapour: f64,
}

/// A liquid, or a binder dissolved in one.
#[derive(Clone, Copy, Debug)]
pub struct Liquid {
    pub name: &'static str,
    /// kg/m^3.
    pub rho: f64,
    /// kg/mol. Infinite: a macromolecular phase, with no entropy of its own and no mobility.
    pub molar_mass: f64,
    /// m: the radius Stokes and Einstein are to use, where one has been measured. Otherwise the radius of a
    /// sphere of the molecular volume.
    pub hydrodynamic_radius: Option<f64>,
    /// Pa s, pure. For a binder that is a glass when pure, a parameter of the mixing rule.
    pub eta: f64,
    /// For a liquid that is a glass when pure: the share of solvent in its solution at or below which the solution
    /// is a glass. The solvent it was measured against is the measure of `plasticises`.
    pub glass: Option<f64>,
    /// How strongly it softens a glass-former, against the solvent that glass-former's `glass` was measured with:
    /// 1 if it says nothing, 0 if it only dilutes. By a rule linear in shares (Fox's is one) it is this liquid's
    /// T / T_g - 1 over the solvent's. Not read for a liquid that has a `glass`: that one hardens the mixture, by
    /// glass / (1 - glass).
    pub plasticises: Option<f64>,
    pub volatile: Option<Volatile>,
    /// N/m against air.
    pub surface_tension: Option<f64>,
    /// How it answers light.
    pub optics: optics::Dielectric,
    pub sources: &'static [Source],
}

impl Liquid {
    /// m^3: the molecule's volume, the unit of mixing.
    pub fn molecular_volume(&self) -> f64 {
        self.molar_mass / (self.rho * N_A)
    }
    /// m: the radius a molecule drags through the liquid.
    pub fn radius(&self) -> f64 {
        self.hydrodynamic_radius
            // the cube root by goo's own logarithm and exponential, which give the same bits on every machine
            .unwrap_or_else(|| exp(ln(3.0 * self.molecular_volume() / (4.0 * std::f64::consts::PI)) / 3.0))
    }
}

/// A population of spherical particles, its diameters log-normal by volume.
#[derive(Clone, Copy, Debug)]
pub struct Particles {
    pub name: &'static str,
    /// kg/m^3.
    pub rho: f64,
    /// m: the diameter half the volume lies below.
    pub d50: f64,
    /// The geometric standard deviation (1: all one size).
    pub sigma_g: f64,
    /// How it answers light.
    pub optics: optics::Dielectric,
    pub sources: &'static [Source],
}

impl Particles {
    /// The number mean of d^k, m^k.
    pub fn number_moment(&self, k: i32) -> f64 {
        let s = ln(self.sigma_g.max(1.0));
        let s2 = s * s;
        (self.d50 * exp(-3.0 * s2)).powi(k) * exp(0.5 * (k * k) as f64 * s2)
    }
    /// m^3: the number mean of a particle's volume, the unit of mixing.
    pub fn particle_volume(&self) -> f64 {
        std::f64::consts::PI / 6.0 * self.number_moment(3)
    }
    /// m: the diameter of the sphere with the population's ratio of volume to surface.
    pub fn sauter(&self) -> f64 {
        self.number_moment(3) / self.number_moment(2)
    }
}

/// Random close packing of spheres whose diameters have these number moments (of d, d^2, d^3), by Desmond and
/// Weeks (2014, Phys. Rev. E 90, 022204): 0.634 + 0.0658 delta + 0.0398 S delta^2, delta the polydispersity (taken
/// as 0.6 at most, where their fit ends) and S the skewness.
pub fn packing(m1: f64, m2: f64, m3: f64) -> f64 {
    let sd = (m2 - m1 * m1).max(0.0).sqrt();
    let delta = if m1 > 0.0 { sd / m1 } else { 0.0 };
    let skew = if sd > 0.0 {
        (m3 - 3.0 * m1 * m2 + 2.0 * m1.powi(3)) / sd.powi(3)
    } else {
        0.0
    };
    let dl = delta.min(0.6);
    (0.634 + 0.0658 * dl + 0.0398 * skew * dl * dl).min(0.87)
}

#[cfg(test)]
mod tests;
