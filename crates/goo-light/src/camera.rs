//! What an eye or a camera makes of a spectrum.
//!
//! A reading is a reflectance (or a radiance as a share of a perfect matte white's) in each band. Under an
//! illuminant it is a colour: its three tristimulus values, the band readings weighed by the illuminant's power
//! and the observer's three sensitivities, both summed over each band a nanometre at a time; then adapted from
//! the illuminant's white to the display's (Bradford's transform) and taken to linear sRGB, so that a perfect
//! white is (1, 1, 1) under any illuminant.
//!
//! Stand-ins, and how far they are from the CIE's own tables (measured 2026-11-17 against local copies of the
//! CIE's two files, over ten paint-like spectra in 18 bands, as CIELAB differences, of which about 1
//! is just noticeable side by side; `tests::the_stand_ins_are_this_far_from_the_cies_tables` repeats it where the
//! copies are present):
//! - the observer is Wyman, Sloan and Shirley's analytic fit to the CIE 1931 2-degree colour-matching functions
//!   (JCGT 2(2), 2013): a published formula. Under the CIE's D65 it is 0.38 from the table on average and 0.97
//!   at worst (a narrow blue); 0.2 on a red earth wash.
//! - daylight is a black body at 6504 K, which is physics and nobody's table. It is 1.1 from the CIE's D65 on
//!   average, 0.12 on a red earth wash, and 5.5 for a violet: real daylight has less at 380 to 430 nm than a black
//!   body does.
//!
//! The CIE's tables themselves (DOI 10.25039/CIE.DS.xvudnb9b and 10.25039/CIE.DS.hjfjmt59) are published under
//! CC BY-SA 4.0, as their metadata files say: attribution, and adaptations shared alike. They are not in this
//! repository. `Camera::with` takes any observer and any illuminant, so a table can be given to it.
//!
//! Decided 2026-11-17: the analytic observer stays; daylight stays the black body until a blue or violet pigment
//! or a release makes its 5.5 matter, and then the CIE's D65 goes in as a separate, attributed file of its own
//! licence, read when the program runs.
//!
//! The sRGB primaries, its white and Bradford's matrix are the published constants as recalled (assumed).

use goo_law::real::{exp, ln};

type M3 = [[f64; 3]; 3];

fn mul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}
fn apply(a: &M3, v: &[f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|k| a[i][k] * v[k]).sum())
}
fn inverse(a: &M3) -> M3 {
    let c = |i: usize, j: usize| {
        a[(i + 1) % 3][(j + 1) % 3] * a[(i + 2) % 3][(j + 2) % 3]
            - a[(i + 1) % 3][(j + 2) % 3] * a[(i + 2) % 3][(j + 1) % 3]
    };
    let det = a[0][0] * c(0, 0) + a[0][1] * c(0, 1) + a[0][2] * c(0, 2);
    std::array::from_fn(|i| std::array::from_fn(|j| c(j, i) / det))
}

/// The observer's three sensitivities at a wavelength (m).
pub fn observer(lam: f64) -> [f64; 3] {
    let nm = lam * 1e9;
    let lobe = |centre: f64, below: f64, above: f64| {
        let t = (nm - centre) / if nm < centre { below } else { above };
        exp(-0.5 * t * t)
    };
    [
        1.056 * lobe(599.8, 37.9, 31.0) + 0.362 * lobe(442.0, 16.0, 26.7) - 0.065 * lobe(501.1, 20.4, 26.2),
        0.821 * lobe(568.8, 46.9, 40.5) + 0.286 * lobe(530.9, 16.3, 31.1),
        1.217 * lobe(437.0, 11.8, 36.0) + 0.681 * lobe(459.0, 26.0, 13.8),
    ]
}

/// A black body's power at a wavelength (m), by Planck, in units that do not matter here.
pub fn black_body(kelvin: f64, lam: f64) -> f64 {
    let microns = lam * 1e6;
    1.0 / (microns * microns * microns * microns * microns * (exp(1.438776877e-2 / (lam * kelvin)) - 1.0))
}

/// An illuminant and an observer, for a set of bands.
#[derive(Clone, Debug)]
pub struct Camera {
    /// For each band, what a reading of 1 in it adds to the three tristimulus values; a perfect white has Y = 1.
    weights: Vec<[f64; 3]>,
    /// From tristimulus values under this illuminant to linear sRGB.
    to_rgb: M3,
}

impl Camera {
    /// Under daylight (a black body at 6504 K).
    pub fn daylight(centres: &[f64], widths: &[f64]) -> Camera {
        Camera::under(centres, widths, |lam| black_body(6504.0, lam))
    }
    /// Under an illuminant of this power at each wavelength (m), seen by the analytic observer.
    pub fn under(centres: &[f64], widths: &[f64], power: impl Fn(f64) -> f64) -> Camera {
        Camera::with(centres, widths, observer, power)
    }
    /// With an observer of these three sensitivities and an illuminant of this power at each wavelength (m).
    pub fn with(
        centres: &[f64],
        widths: &[f64],
        observer: impl Fn(f64) -> [f64; 3],
        power: impl Fn(f64) -> f64,
    ) -> Camera {
        let mut weights: Vec<[f64; 3]> = centres
            .iter()
            .zip(widths)
            .map(|(c, w)| {
                let steps = (w * 1e9).round().max(1.0) as usize;
                let mut sum = [0.0; 3];
                for k in 0..steps {
                    let lam = c - 0.5 * w + w * (k as f64 + 0.5) / steps as f64;
                    let (see, lit) = (observer(lam), power(lam));
                    for (s, v) in sum.iter_mut().zip(see) {
                        *s += v * lit * w / steps as f64;
                    }
                }
                sum
            })
            .collect();
        let y: f64 = weights.iter().map(|w| w[1]).sum();
        weights.iter_mut().for_each(|w| w.iter_mut().for_each(|v| *v /= y));
        let white: [f64; 3] = std::array::from_fn(|k| weights.iter().map(|w| w[k]).sum());
        // sRGB: its primaries' chromaticities and its white's, which fix the matrix from linear RGB to XYZ
        let xyz = |x: f64, y: f64| [x / y, 1.0, (1.0 - x - y) / y];
        let (r, g, b, d65) = (xyz(0.64, 0.33), xyz(0.30, 0.60), xyz(0.15, 0.06), xyz(0.3127, 0.3290));
        let primaries: M3 = std::array::from_fn(|i| [r[i], g[i], b[i]]);
        let scale = apply(&inverse(&primaries), &d65);
        let rgb_to_xyz: M3 = std::array::from_fn(|i| std::array::from_fn(|j| primaries[i][j] * scale[j]));
        // Bradford: scale the three cone-like responses from this illuminant's white to the display's
        let bradford: M3 = [
            [0.8951, 0.2664, -0.1614],
            [-0.7502, 1.7135, 0.0367],
            [0.0389, -0.0685, 1.0296],
        ];
        let (from, to) = (apply(&bradford, &white), apply(&bradford, &d65));
        let scaled: M3 = std::array::from_fn(|i| std::array::from_fn(|j| bradford[i][j] * to[i] / from[i]));
        let adapt = mul(&inverse(&bradford), &scaled);
        Camera {
            weights,
            to_rgb: mul(&inverse(&rgb_to_xyz), &adapt),
        }
    }
    /// The tristimulus values of a reading in each band.
    pub fn xyz(&self, reading: &[f64]) -> [f64; 3] {
        std::array::from_fn(|k| reading.iter().zip(&self.weights).map(|(r, w)| r * w[k]).sum())
    }
    /// Linear sRGB of a reading in each band: not clipped, so a colour the display cannot show keeps its numbers.
    pub fn rgb(&self, reading: &[f64]) -> [f64; 3] {
        apply(&self.to_rgb, &self.xyz(reading))
    }
}

/// A linear sRGB value as the eight bits a display takes: clipped to what it can show, then sRGB's curve.
pub fn display(linear: f64) -> u8 {
    let c = linear.clamp(0.0, 1.0);
    let curved = if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * exp(ln(c) / 2.4) - 0.055
    };
    (curved * 255.0 + 0.5) as u8
}
