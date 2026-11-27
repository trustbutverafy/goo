//! The substances: water, gum arabic, and two pigments. Each number has its source beside it.
//!
//! Water and the pigments are as goo's Python library has them (its sources are repeated here, shortened; it
//! records the date each was read). Gum arabic is the Python's but for its molecule.

use crate::optics::Dielectric;
use crate::Evidence::{Assumed, Checked, Cited, Guessed};
use crate::{nk, Liquid, Particles, Source, Volatile, K_B, T_ROOM};
use goo_law::real::ln;

pub fn water() -> Liquid {
    Liquid {
        name: "water",
        rho: 998.207,
        molar_mass: 18.0153e-3,
        hydrodynamic_radius: None,
        eta: 1.0016e-3,
        glass: None,
        plasticises: None,
        volatile: Some(Volatile { p_sat: 2339.3, d_vapour: 2.42e-5 }),
        surface_tension: Some(72.74e-3),
        optics: Dielectric::Measured(&[(1.0, &nk::WATER)]),
        sources: &[
            Source { of: "rho", evidence: Checked, from: "NIST Chemistry WebBook, SRD 69, Thermophysical Properties of Fluid Systems (IAPWS-95 for water): isobar 0.101325 MPa, 20 C: 998.207 kg/m^3" },
            Source { of: "molar_mass", evidence: Checked, from: "NIST Chemistry WebBook, water: molecular weight 18.0153" },
            Source { of: "eta", evidence: Checked, from: "the same NIST tables: isobar 0.101325 MPa, 20 C: 1.00160 mPa s" },
            Source { of: "p_sat", evidence: Checked, from: "the same NIST tables: saturation table, 2.3326 kPa at 19.953 C and 2.4242 kPa at 20.577 C" },
            Source { of: "d_vapour", evidence: Checked, from: "Marrero and Mason, J. Phys. Chem. Ref. Data 1, 3 (1972), Table 13, air-H2O: 0.242 cm^2/s at 293.15 K" },
            Source { of: "surface_tension", evidence: Checked, from: "the same NIST tables: saturation table, 0.072743 N/m at 19.953 C" },
            Source { of: "radius", evidence: Assumed, from: "a sphere of the molecular volume; Stokes and Einstein for a molecule are good to a factor of about 2" },
            Source { of: "optics", evidence: Checked, from: "Hale and Querry, Appl. Opt. 12, 555 (1973), as the refractiveindex.info database holds it (see nk.rs); measured at 25 C, used at 20 C" },
        ],
    }
}

/// kg of water held by a kg of dry gum arabic at 50 % relative humidity, and the densities that turn it into a
/// share by volume.
const GUM_WATER_AT_HALF: f64 = 0.135;
const GUM_RHO: f64 = 1400.0;
/// kg/mol and m: the arabinogalactan that is about nine tenths of the gum.
const GUM_MOLAR_MASS: f64 = 250.0;
const GUM_RADIUS: f64 = 15e-9;

/// Flory and Huggins' chi of gum arabic and water, from the water the gum holds at 50 % humidity:
/// ln a = ln phi + (1 - 1/N)(1 - phi) + chi (1 - phi)^2, phi the water's share by volume and N the molecules'
/// ratio of volumes. `n_inverse` is 1/N: 0 for the Python's infinite molecule.
pub fn gum_chi(n_inverse: f64) -> f64 {
    let w = water();
    let phi = (GUM_WATER_AT_HALF / w.rho) / (GUM_WATER_AT_HALF / w.rho + 1.0 / GUM_RHO);
    (ln(0.5) - ln(phi) - (1.0 - n_inverse) * (1.0 - phi)) / ((1.0 - phi) * (1.0 - phi))
}

/// The water's share by volume at which a gum solution of this chi has water activity `a`.
fn gum_water_at(a: f64, chi: f64, n_inverse: f64) -> f64 {
    let (mut lo, mut hi) = (1e-12, 1.0 - 1e-12);
    for _ in 0..200 {
        let m = 0.5 * (lo + hi);
        if ln(m) + (1.0 - n_inverse) * (1.0 - m) + chi * (1.0 - m) * (1.0 - m) < ln(a) {
            lo = m;
        } else {
            hi = m;
        }
    }
    0.5 * (lo + hi)
}

/// Gum arabic. `molar_mass` is its molecule's, kg/mol: `gum_arabic()` gives the one reported; infinity gives the
/// Python library's macromolecular phase.
pub fn gum_arabic_of(molar_mass: f64) -> Liquid {
    let n_inverse = water().molecular_volume() / (molar_mass / (GUM_RHO * crate::N_A));
    Liquid {
        name: "gum_arabic",
        rho: GUM_RHO,
        molar_mass,
        hydrodynamic_radius: Some(GUM_RADIUS),
        eta: 5e3,
        glass: Some(gum_water_at(0.575, gum_chi(n_inverse), n_inverse)),
        plasticises: None,
        volatile: None,
        surface_tension: None,
        optics: Dielectric::Binder { n_d: 1.50 },
        sources: &[
            Source { of: "rho", evidence: Guessed, from: "dry gum, 1.35 to 1.49 g/cm^3" },
            Source {
                of: "molar_mass",
                evidence: Cited,
                from: "Gashua, Williams and Baldwin, Food Hydrocolloids 61 (2016) 514-522, introduction: the arabinogalactan is about 90 % (w/w) of the gum of Acacia senegal and 'has been reported to have a molar mass and hydrodynamic radius of ~2.5 x 10^5 g/mol and ~15 nm' (they cite Randall, Phillips and Williams 1988 and Osman et al. 1993, not read). The other tenth, the arabinogalactan-protein, is 1 to 2 x 10^6 g/mol and ~23 nm, and is left out",
            },
            Source { of: "hydrodynamic_radius", evidence: Cited, from: "the same sentence: ~15 nm. A compact sphere of the molecular volume would be 4.1 nm" },
            Source { of: "eta", evidence: Guessed, from: "chosen so that a 30 % solution log-mixes to about 0.1 Pa s; the pure gum is a glass, so this is a parameter of the mixing rule" },
            Source {
                of: "chi",
                evidence: Assumed,
                from: "Ahmed and Abdelgadir, Moisture desorption and adsorption characteristics of gum arabic from Acacia senegal and A. seyal, U. of Khartoum J. Agric. Sci. 22(2) 2014: their 30 C adsorption regression gives 13.5 g water per 100 g dry gum at 50 % RH (used at 20 C). chi is what makes Flory and Huggins hold that much water at an activity of 0.5",
            },
            Source {
                of: "glass",
                evidence: Guessed,
                from: "the critical water activity 0.575 at 25 C of maltodextrin, a carbohydrate glass taken as a stand-in (J. Appl. Glycosci. 71(1), 2024, Table 1); no glass transition data for gum arabic against water was found. The share is where this solution has that activity",
            },
            Source {
                of: "optics",
                evidence: Guessed,
                from: "a dry gum film's index at the sodium line, 1.47 to 1.53: 1.50, as one lossless oscillator at 10 eV. No absorption: a real gum is faintly yellow",
            },
        ],
    }
}

pub fn gum_arabic() -> Liquid {
    gum_arabic_of(GUM_MOLAR_MASS)
}

/// The pair term B (J/m^3) of two liquids: their energy of mixing per volume is B times the product of their
/// shares. Liquids the library has no pair for do not interact.
pub fn pair(a: &Liquid, b: &Liquid) -> f64 {
    let gum_and_water = |g: &Liquid, w: &Liquid| {
        let n_inverse = w.molecular_volume() / g.molecular_volume();
        gum_chi(n_inverse) * K_B * T_ROOM / w.molecular_volume()
    };
    match (a.name, b.name) {
        ("gum_arabic", "water") => gum_and_water(a, b),
        ("water", "gum_arabic") => gum_and_water(b, a),
        _ => 0.0,
    }
}

/// Titanium dioxide, rutile (PW6).
pub fn rutile() -> Particles {
    Particles {
        name: "rutile",
        rho: 4230.0,
        d50: 0.25e-6,
        sigma_g: 1.35,
        // a crystal of two rays, at every orientation: two parts of the ordinary to one of the extraordinary (assumed)
        optics: Dielectric::Measured(&[(2.0 / 3.0, &nk::RUTILE_O), (1.0 / 3.0, &nk::RUTILE_E)]),
        sources: &[
            Source { of: "rho", evidence: Checked, from: "Wikipedia, Rutile, infobox: specific gravity 4.23" },
            Source {
                of: "size",
                evidence: Assumed,
                from: "d50 0.25 um, sigma_g 1.35; checked against the LBNL pigment database's commentary on whites (optimum about 0.2 um): the computed scattering agrees within 15 %",
            },
            Source {
                of: "optics",
                evidence: Checked,
                from: "Devore, J. Opt. Soc. Am. 41, 416 (1951), both rays, as the refractiveindex.info database holds them (see nk.rs): the index only, from 430 nm. Its absorption edge near 410 nm is missing (k = 0 is assumed everywhere), so below 430 nm this white absorbs nothing where a real one does",
            },
        ],
    }
}

/// Hematite, alpha-Fe2O3 (red iron oxide).
pub fn hematite() -> Particles {
    Particles {
        name: "hematite",
        rho: 5260.0,
        d50: 0.30e-6,
        sigma_g: 1.6,
        optics: Dielectric::Measured(&[(2.0 / 3.0, &nk::HEMATITE_O), (1.0 / 3.0, &nk::HEMATITE_E)]),
        sources: &[
            Source {
                of: "rho",
                evidence: Checked,
                from: "Wikipedia, Hematite, infobox: specific gravity 5.26",
            },
            Source {
                of: "size",
                evidence: Assumed,
                from: "log-normal by volume, d50 0.3 um, sigma_g 1.6 (the classic engine's sizes)",
            },
            Source {
                of: "optics",
                evidence: Checked,
                from: "Querry (1985), both rays, as the refractiveindex.info database holds them (see nk.rs). Its extinction in the red, where hematite is nearly clear, is probably too high",
            },
        ],
    }
}
