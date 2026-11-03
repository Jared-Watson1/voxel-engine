//! The orbit ring of D44, measured in the headless harness: the planet seen straight down from
//! outside the atmosphere, its aerial perspective served by the froxels inside the disc and by
//! the per pixel march at the rim. The metric compares the frame with a frame marched per pixel
//! everywhere (the reference both estimators approximate): the luminance step across the froxel
//! to march handoff is their difference where the handoff starts, measured against the median
//! pixel to pixel step along the radius over the disc.

use glam::Vec3;

use super::froxel_angle_rad;
use super::tests::{Harness, Surface, frame_input};
use crate::FrameInput;

/// HDR luminance of a texel (Rec. 709 weights).
fn luminance(c: [f32; 4]) -> f64 {
    0.2126 * f64::from(c[0]) + 0.7152 * f64::from(c[1]) + 0.0722 * f64::from(c[2])
}

/// A luminance image with bilinear sampling at pixel coordinates (texel centres at +0.5).
pub(crate) struct Image {
    width: u32,
    height: u32,
    texels: Vec<f64>,
}

impl Image {
    fn from_hdr(h: &Harness) -> Self {
        Self {
            width: h.width,
            height: h.height,
            texels: h.read_hdr().into_iter().map(luminance).collect(),
        }
    }

    fn at(&self, x: i64, y: i64) -> f64 {
        let x = x.clamp(0, i64::from(self.width) - 1) as usize;
        let y = y.clamp(0, i64::from(self.height) - 1) as usize;
        self.texels[y * self.width as usize + x]
    }

    fn bilinear(&self, x: f64, y: f64) -> f64 {
        let (x, y) = (x - 0.5, y - 0.5);
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let top = self.at(x0, y0) * (1.0 - fx) + self.at(x0 + 1, y0) * fx;
        let bottom = self.at(x0, y0 + 1) * (1.0 - fx) + self.at(x0 + 1, y0 + 1) * fx;
        top * (1.0 - fy) + bottom * fy
    }
}

/// The view of a ring scene: a planet of `radius_m` from `altitude_m` above its north pole,
/// looking straight down with the game's 60 degree vertical field of view, the sun 78 degrees
/// above the point below the camera so the whole visible disc is lit.
pub(crate) fn straight_down(radius_m: f32, altitude_m: f32, w: u32, h: u32) -> FrameInput<'static> {
    frame_input(
        radius_m,
        altitude_m,
        Vec3::new(0.2, 1.0, 0.1),
        Vec3::NEG_Y,
        w,
        h,
    )
}

/// Angles from the nadir, in radians, that bound the handoff band of a scene.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Band {
    /// Where the march starts to take over (the froxels serve everything inside).
    pub inner_rad: f64,
    /// Where the march has taken over.
    pub outer_rad: f64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct RingMetric {
    /// Median of the radial pixel to pixel luminance step over the disc.
    pub median_step: f64,
    /// Median and largest over azimuths of the luminance difference between the froxels and the
    /// march where the handoff starts.
    pub handoff_step: f64,
    pub handoff_step_max: f64,
    /// Median and largest over azimuths of the largest radial step inside the band, over the
    /// median step.
    pub band_ratio: f64,
    pub band_ratio_max: f64,
    /// RMS and largest relative difference between the froxels and the march inside the band's
    /// inner edge (the slice structure across the disc).
    pub disc_error_rms: f64,
    pub disc_error_max: f64,
    /// Median over azimuths of the largest radial step inside the band's inner edge, over the
    /// median step.
    pub disc_ratio: f64,
}

impl RingMetric {
    /// The handoff step over the median step: the exit criterion of D44 holds below 2.
    pub fn step_ratio(&self) -> f64 {
        self.handoff_step / self.median_step
    }
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(f64::NAN)
}

/// The metric of a frame against its march reference. `ground_rad` and the band are angles from
/// the nadir; `focal_px` the projection's focal length in pixels.
pub(crate) fn ring_metric(
    frame: &Image,
    march: &Image,
    focal_px: f64,
    ground_rad: f64,
    band: Band,
) -> RingMetric {
    let (cx, cy) = (f64::from(frame.width) / 2.0, f64::from(frame.height) / 2.0);
    let radius_px = |angle: f64| focal_px * angle.tan();
    let ground_px = radius_px(ground_rad);
    let inner_px = radius_px(band.inner_rad);
    let outer_px = radius_px(band.outer_rad).min(ground_px - 3.0);
    let azimuths = 720;
    let mut steps = Vec::new();
    let mut handoff = Vec::new();
    let mut band_max = Vec::new();
    let mut disc_max = Vec::new();
    let mut errors = Vec::new();
    for a in 0..azimuths {
        let phi = std::f64::consts::TAU * f64::from(a) / f64::from(azimuths);
        let (s, c) = phi.sin_cos();
        let sample = |image: &Image, r: f64| image.bilinear(cx + r * c, cy + r * s);
        // The profile ends three pixels inside the ground's silhouette or at the screen edge.
        let to_edge_x = if c.abs() > 1.0e-9 {
            (cx - 1.0) / c.abs()
        } else {
            f64::INFINITY
        };
        let to_edge_y = if s.abs() > 1.0e-9 {
            (cy - 1.0) / s.abs()
        } else {
            f64::INFINITY
        };
        let last = (ground_px - 3.0).min(to_edge_x).min(to_edge_y).floor() as usize;
        let profile: Vec<f64> = (0..=last).map(|r| sample(frame, r as f64)).collect();
        let reference: Vec<f64> = (0..=last).map(|r| sample(march, r as f64)).collect();
        let mut in_band: f64 = 0.0;
        let mut in_disc: f64 = 0.0;
        for r in 0..last {
            let d = (profile[r + 1] - profile[r]).abs();
            steps.push(d);
            let rf = r as f64;
            if rf >= inner_px - 2.0 && rf <= outer_px + 2.0 {
                in_band = in_band.max(d);
            }
            if rf + 1.0 < inner_px - 2.0 {
                in_disc = in_disc.max(d);
                errors.push((profile[r] - reference[r]) / reference[r].max(1.0e-9));
            }
        }
        disc_max.push(in_disc);
        // Azimuths whose profile leaves the screen before the band count only for the disc.
        if inner_px + 2.0 < last as f64 {
            band_max.push(in_band);
            handoff.push((sample(frame, inner_px) - sample(march, inner_px)).abs());
        }
    }
    let median_step = median(&mut steps);
    let rms = (errors.iter().map(|e| e * e).sum::<f64>() / errors.len().max(1) as f64).sqrt();
    let error_max = errors.iter().fold(0.0_f64, |m, e| m.max(e.abs()));
    let handoff_max = handoff.iter().copied().fold(0.0, f64::max);
    let band_ratio_max = band_max.iter().copied().fold(0.0, f64::max) / median_step;
    RingMetric {
        median_step,
        handoff_step: median(&mut handoff),
        handoff_step_max: handoff_max,
        band_ratio: median(&mut band_max) / median_step,
        band_ratio_max,
        disc_error_rms: rms,
        disc_error_max: error_max,
        disc_ratio: median(&mut disc_max) / median_step,
    }
}

/// Writes the tonemapped frame as a binary PPM when `VX_RING_DIR` is set.
fn write_display(h: &Harness, name: &str) {
    let Ok(dir) = std::env::var("VX_RING_DIR") else {
        return;
    };
    let rgba = h.read_display();
    let mut ppm = format!("P6\n{} {}\n255\n", h.width, h.height).into_bytes();
    for px in rgba.chunks_exact(4) {
        ppm.extend_from_slice(&px[..3]);
    }
    let path = std::path::Path::new(&dir).join(format!("{name}.ppm"));
    std::fs::write(&path, ppm).expect("write ring image");
    eprintln!("wrote {}", path.display());
}

/// Renders a scene twice, as configured and with the march everywhere (`march_source` reloads
/// the lighting module so), and measures the ring.
pub(crate) fn measure_scene(
    h: &mut Harness,
    name: &str,
    radius_m: f32,
    altitude_m: f32,
    band: impl Fn(f64, f64) -> Band,
    march_everywhere: &dyn Fn(&mut Harness, bool),
) -> RingMetric {
    let frame = straight_down(radius_m, altitude_m, h.width, h.height);
    h.atmosphere
        .set_params(&vx_core::AtmosphereParams::default(), f64::from(radius_m));
    for _ in 0..3 {
        h.render(&frame, Surface::PlainSphere);
    }
    let image = Image::from_hdr(h);
    write_display(h, name);
    march_everywhere(h, true);
    h.render(&frame, Surface::PlainSphere);
    let march = Image::from_hdr(h);
    write_display(h, &format!("{name}-march"));
    march_everywhere(h, false);
    let k = h.atmosphere.coefficients();
    let camera_r = k.bottom_m + f64::from(altitude_m);
    let ground_rad = (k.bottom_m / camera_r).asin();
    let atmosphere_rad = (k.top_m / camera_r).min(1.0).asin();
    let froxel_rad = f64::from(froxel_angle_rad(frame.view_proj));
    let focal_px = f64::from(h.height) / 2.0 / (30.0_f64.to_radians()).tan();
    ring_metric(
        &image,
        &march,
        focal_px,
        ground_rad,
        band(atmosphere_rad, froxel_rad),
    )
}

fn report(name: &str, m: &RingMetric) {
    eprintln!(
        "{name}: median step {:.3e}, handoff step {:.3e} (max {:.3e}) = {:.2} x median; \
         band max step {:.2} x median (worst azimuth {:.2}); disc froxel error rms {:.4}, \
         max {:.4}; disc max step {:.2} x median",
        m.median_step,
        m.handoff_step,
        m.handoff_step_max,
        m.step_ratio(),
        m.band_ratio,
        m.band_ratio_max,
        m.disc_error_rms,
        m.disc_error_max,
        m.disc_ratio,
    );
}

/// The discriminating run of D44: the 600 km planet from 1,500 km and the 10 km planet from
/// 25 km, the same geometry scaled (the atmosphere is relative, D25). Equal metrics point to the
/// slice geometry, a ring only at 600 km to f32 precision.
#[test]
#[ignore]
fn ring_discriminating_run() {
    let Some(mut h) = Harness::new(1920, 1080) else {
        eprintln!("no GPU adapter available, skipping ring_discriminating_run");
        return;
    };
    let lighting = crate::lighting::LIGHTING_WGSL;
    let band = |atmosphere: f64, froxel: f64| Band {
        inner_rad: atmosphere - 2.0 * froxel,
        outer_rad: atmosphere - froxel,
    };
    let march = |h: &mut Harness, on: bool| {
        let device = h.device.clone();
        let source = if on {
            lighting.replace(
                "froxel_weight *= smoothstep(1.0, 2.0, margin);",
                "froxel_weight = 0.0;",
            )
        } else {
            lighting.to_owned()
        };
        assert_ne!(on, source == lighting, "the march patch applies");
        h.lighting
            .reload(&device, "lighting.wgsl", &source)
            .expect("lighting reloads");
    };
    for (name, radius_m, altitude_m) in [
        ("ring-600km-1500km", 600_000.0, 1_500_000.0),
        ("ring-10km-25km", 10_000.0, 25_000.0),
        ("ring-600km-300km", 600_000.0, 300_000.0),
        ("ring-10km-5km", 10_000.0, 5_000.0),
    ] {
        let m = measure_scene(&mut h, name, radius_m, altitude_m, band, &march);
        report(name, &m);
    }
}
