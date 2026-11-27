//! Looking at a cell of paint: from the amounts it holds to the colour a camera in front of it reads.
//!
//! The cell is a stack: a smooth surface of the host's index, a slab of the paste as `optics` describes it, and
//! a matte ground. The light is even from every direction (an overcast sky), and the reading in each band is the
//! radiance toward the steepest diffuse direction as a share of what a perfect matte white would send there:
//! with one diffuse direction that is the whole reflectance. The sky's reflection in the surface is part of it,
//! as it is for an eye.
//!
//! `seen` is the same cell under a lamp and a sky, from a camera placed anywhere, with the surface tilted as the
//! film's own thickness tilts it and rough where the pigment stands out of its liquid.
//!
//! One cell and one band at a time, and nothing kept between cells: the modes are worked afresh for every cell.

use crate::optics::{Bands, Lit, Optics};
use crate::Paste;
use goo_core::Pool;
use goo_light::boundary::{beckmann, fresnel, matte, Surfaces};
use goo_light::camera::Camera;
use goo_light::slab::{modes, slab};
use goo_light::{star, Layer, Streams};

/// A lamp, a sky and a camera. Directions are unit vectors from the painting, z up out of it.
#[derive(Clone, Copy, Debug)]
pub struct Lighting {
    /// Toward the lamp, and the lamp's radius as an angle (radians): a sun is 0.005, a window more.
    pub lamp: [f64; 3],
    pub lamp_radius: f64,
    /// The share of the light falling on a level matte white that comes from the sky, evenly from everywhere; the
    /// rest comes from the lamp. Readings are shares of that white's radiance.
    pub sky: f64,
    /// Toward the camera.
    pub camera: [f64; 3],
}

impl Lighting {
    /// A lamp and a camera at these angles from straight above (radians) and these compass bearings.
    pub fn at(lamp: (f64, f64), lamp_radius: f64, sky: f64, camera: (f64, f64)) -> Lighting {
        let toward = |(tilt, bearing): (f64, f64)| [tilt.sin() * bearing.cos(), tilt.sin() * bearing.sin(), tilt.cos()];
        Lighting {
            lamp: toward(lamp),
            lamp_radius,
            sky,
            camera: toward(camera),
        }
    }
}

/// A way of looking at a paste: its optics, the directions light is followed in (`C` - 1 diffuse ones, with
/// `L` = 2 (C - 1) moments of each pattern), the ground it lies on, and the camera.
pub struct Look<const NL: usize, const NP: usize, const C: usize, const L: usize> {
    pub optics: Optics<NL, NP>,
    streams: Streams<C, L>,
    surfaces: Surfaces<C>,
    ground: Layer<f64, C>,
    camera: Camera,
    even: [f64; C],
}

impl<const NL: usize, const NP: usize, const C: usize, const L: usize> Look<NL, NP, C, L> {
    /// On a matte ground sending back the share `ground` of the light in every band, under daylight.
    pub fn new(paste: &Paste<NL, NP>, ground: f64, pool: Pool) -> Self {
        let bands = Bands::visible();
        let streams = Streams::<C, L>::new();
        let camera = Camera::daylight(&bands.centres, &bands.widths);
        Look {
            optics: Optics::of(paste, bands, pool),
            surfaces: Surfaces::new(&streams),
            ground: matte(&streams, ground),
            even: streams.even(),
            camera,
            streams,
        }
    }
    /// The reading in each band for a cell holding these amounts (m).
    pub fn spectrum(&self, paste: &Paste<NL, NP>, liquids: &[f64; NL], particles: &[f64; NP]) -> Vec<f64> {
        let steepest = C - 2;
        (0..self.optics.bands.count())
            .map(|band| {
                let whole = match self.optics.lit::<L>(paste, band, liquids, particles) {
                    Some(Lit { paint, tau, host, .. }) => {
                        let film = slab(&self.streams, &modes(&self.streams, &paint), tau, 1.0);
                        star(&self.surfaces.of(host, 1.0).0, &star(&film, &self.ground))
                    }
                    // bare ground
                    None => self.ground,
                };
                (0..C - 1).map(|j| whole.r[steepest][j] * self.even[j]).sum::<f64>() / self.even[steepest]
            })
            .collect()
    }
    /// The reading in each band for a cell whose surface has this normal, under this lighting (see `Lighting`).
    ///
    /// Three parts. The sky's: as `spectrum`, read toward the camera's own cosine from the surface. The lamp's
    /// body light: its beam meets the surface at the surface's own angle, enters by Fresnel's share, is followed
    /// through the film as a beam and as diffuse light, and what comes back is read toward the camera; a surface
    /// turned to the lamp takes more of it. And the lamp's reflection: seen where the surface's facets stand half
    /// way between lamp and camera, which for a smooth surface is where the surface itself does, to within half
    /// the lamp's own radius; a rough surface (pigment standing out of a liquid drawn back) spreads it wide and
    /// thin. ASSUMED: the rough surface's slope is 0.5 where fully exposed; it still lets light in and out as a
    /// smooth one does; no cell shades another; and diffuse light forgets its compass bearing.
    pub fn seen(
        &self,
        paste: &Paste<NL, NP>,
        liquids: &[f64; NL],
        particles: &[f64; NP],
        normal: [f64; 3],
        lighting: &Lighting,
    ) -> Vec<f64> {
        let n = C - 1;
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let (toward_lamp, toward_camera, level) = (
            dot(normal, lighting.lamp),
            dot(normal, lighting.camera).max(0.02),
            lighting.lamp[2].max(0.02),
        );
        // the facet half way between lamp and camera, and its cosine from the surface's normal and from the lamp
        let half = {
            let h: [f64; 3] = std::array::from_fn(|k| lighting.lamp[k] + lighting.camera[k]);
            let size = dot(h, h).sqrt();
            h.map(|x| x / size)
        };
        // a reading toward the camera's cosine, from readings toward each stream's: between the two nearest
        let toward = |per_stream: &dyn Fn(usize) -> f64| -> f64 {
            let mu = &self.streams.mu;
            if n == 1 || toward_camera <= mu[0] {
                return per_stream(0);
            }
            if toward_camera >= mu[n - 1] {
                return per_stream(n - 1);
            }
            let i = (0..n - 1).find(|i| toward_camera < mu[i + 1]).unwrap_or(n - 2);
            let t = (toward_camera - mu[i]) / (mu[i + 1] - mu[i]);
            per_stream(i) + t * (per_stream(i + 1) - per_stream(i))
        };
        (0..self.optics.bands.count())
            .map(|band| {
                let lit = self.optics.lit::<L>(paste, band, liquids, particles);
                let (whole, host, exposed) = match &lit {
                    Some(Lit {
                        paint,
                        tau,
                        host,
                        exposed,
                        ..
                    }) => {
                        let (surface, inside) = self.surfaces.of(*host, toward_lamp.max(0.02));
                        (
                            star(
                                &surface,
                                &star(
                                    &slab(&self.streams, &modes(&self.streams, paint), *tau, inside),
                                    &self.ground,
                                ),
                            ),
                            *host,
                            *exposed,
                        )
                    }
                    None => (self.ground, 1.0, 1.0),
                };
                let sky = toward(&|i| (0..n).map(|j| whole.r[i][j] * self.even[j]).sum::<f64>() / self.even[i]);
                if toward_lamp <= 0.0 {
                    // the lamp is behind this surface
                    return lighting.sky * sky;
                }
                let body = toward(&|i| whole.r[i][n] / self.even[i]) * toward_lamp / level;
                // facets of slope 0.5 where the pigment stands fully out; and a lamp of some size is seen in facets
                // up to half its radius either way
                let slope = (0.25 * exposed * exposed + 0.25 * lighting.lamp_radius * lighting.lamp_radius).sqrt();
                let reflection = if host > 1.0 {
                    std::f64::consts::PI * fresnel(host, dot(half, lighting.lamp)) * beckmann(dot(normal, half), slope)
                        / (4.0 * toward_camera * level)
                } else {
                    0.0
                };
                (1.0 - lighting.sky) * (body + reflection) + lighting.sky * sky
            })
            .collect()
    }
    /// The colour of a cell under this lighting, in linear sRGB.
    pub fn colour_seen(
        &self,
        paste: &Paste<NL, NP>,
        liquids: &[f64; NL],
        particles: &[f64; NP],
        normal: [f64; 3],
        lighting: &Lighting,
    ) -> [f64; 3] {
        self.camera.rgb(&self.seen(paste, liquids, particles, normal, lighting))
    }
    /// The colour of a cell, in linear sRGB (a perfect matte white is 1, 1, 1).
    pub fn colour(&self, paste: &Paste<NL, NP>, liquids: &[f64; NL], particles: &[f64; NP]) -> [f64; 3] {
        self.camera.rgb(&self.spectrum(paste, liquids, particles))
    }
}
