//! The orbit ring of D44, measured in the headless harness: the planet seen straight down from
//! outside the atmosphere, its aerial perspective served by the froxels inside the disc and by
//! the per pixel march at the rim. The metric compares the frame with a frame marched per pixel
//! everywhere with the lighting's 24 steps: the luminance step across the froxel to march handoff
//! is their difference where the handoff starts (the step a hard switch would show), measured
//! against the median pixel to pixel step along the radius over the disc. A third frame marched
//! with 256 steps is the accurate reference both estimators are held to.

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
/// looking straight down with the engine's 60 degree vertical field of view, the sun 78 degrees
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

/// The angles of a scene the band is placed by, in radians from the nadir.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Silhouettes {
    /// The mean radius sphere's, where the froxel segments end.
    pub ground_rad: f64,
    pub froxel_rad: f64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct RingMetric {
    /// Median of the radial pixel to pixel luminance step over the disc.
    pub median_step: f64,
    /// Median and largest over azimuths of the luminance difference between the froxels and the
    /// march where the handoff starts: the step the image takes across the handoff.
    pub handoff_step: f64,
    pub handoff_step_max: f64,
    /// Median and largest over azimuths of the largest radial step inside the band, over the
    /// median step.
    pub band_ratio: f64,
    pub band_ratio_max: f64,
    /// RMS and largest relative difference between the frame and an accurate march (256 steps)
    /// inside the band's inner edge: the slice structure across the disc.
    pub disc_error_rms: f64,
    pub disc_error_max: f64,
    /// Median over azimuths of the relative difference between the frame's march (24 steps) and
    /// the accurate march where the handoff starts.
    pub march_error: f64,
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

/// The metric of a frame against the frame marched everywhere (`march`) and an accurate march
/// (`truth`). `ground_rad` and the band are angles from the nadir; `focal_px` the projection's
/// focal length in pixels.
pub(crate) fn ring_metric(
    frame: &Image,
    march: &Image,
    truth: &Image,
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
    let mut march_errors = Vec::new();
    let mut band_max = Vec::new();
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
        let mut in_band: f64 = 0.0;
        for r in 0..last {
            let d = (profile[r + 1] - profile[r]).abs();
            steps.push(d);
            let rf = r as f64;
            if rf >= inner_px - 2.0 && rf <= outer_px + 2.0 {
                in_band = in_band.max(d);
            }
            if rf + 1.0 < inner_px - 2.0 {
                let t = sample(truth, rf);
                errors.push((profile[r] - t) / t.max(1.0e-9));
            }
        }
        // Azimuths whose profile leaves the screen before the band count only for the disc.
        if inner_px + 2.0 < last as f64 {
            band_max.push(in_band);
            handoff.push((sample(frame, inner_px) - sample(march, inner_px)).abs());
            let t = sample(truth, inner_px);
            march_errors.push((sample(march, inner_px) - t).abs() / t.max(1.0e-9));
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
        march_error: median(&mut march_errors),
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

/// A change to one file of the lighting module for one render.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Patch {
    pub file: &'static str,
    pub from: &'static str,
    pub to: &'static str,
}

/// The froxel weight from outside the atmosphere set to 0, so the march serves every pixel.
pub(crate) const MARCH_EVERYWHERE: Patch = Patch {
    file: "atmosphere.wgsl",
    from: "froxel_weight *= smootherstep(band_start, band_end, margin);",
    to: "froxel_weight = 0.0;",
};

/// The lighting pass's march with 256 steps instead of 24, the accurate reference.
pub(crate) const ACCURATE_MARCH: Patch = Patch {
    file: "lighting.wgsl",
    from: "const VIEW_STEPS: f32 = 24.0;",
    to: "const VIEW_STEPS: f32 = 256.0;",
};

/// The built in source of a lighting module file the patches change.
fn builtin_source(file: &str) -> &'static str {
    match file {
        "atmosphere.wgsl" => super::ATMOSPHERE_WGSL,
        "lighting.wgsl" => crate::lighting::LIGHTING_WGSL,
        other => panic!("no patch for {other}"),
    }
}

/// Renders `frame` with the lighting module changed by `patches`, then restores the module.
fn render_patched(h: &mut Harness, frame: &FrameInput, patches: &[Patch], name: &str) -> Image {
    let device = h.device.clone();
    for patch in patches {
        let source = builtin_source(patch.file).replace(patch.from, patch.to);
        assert!(
            source.contains(patch.to),
            "the patch applies to {}",
            patch.file
        );
        h.lighting
            .reload(&device, patch.file, &source)
            .expect("the patched module builds");
    }
    for _ in 0..2 {
        h.render(frame, Surface::PlainSphere);
    }
    let image = Image::from_hdr(h);
    write_display(h, name);
    for patch in patches {
        let source = builtin_source(patch.file);
        h.lighting
            .reload(&device, patch.file, source)
            .expect("the module builds");
    }
    image
}

/// Renders a scene as configured, marched everywhere and marched accurately everywhere, and
/// measures the ring with the band `band` places.
pub(crate) fn measure_scene(
    h: &mut Harness,
    name: &str,
    radius_m: f32,
    altitude_m: f32,
    band: impl Fn(Silhouettes) -> Band,
) -> RingMetric {
    let frame = straight_down(radius_m, altitude_m, h.width, h.height);
    h.atmosphere
        .set_params(&vx_core::AtmosphereParams::default(), f64::from(radius_m));
    h.render(&frame, Surface::PlainSphere);
    let image = render_patched(h, &frame, &[], name);
    let march = render_patched(h, &frame, &[MARCH_EVERYWHERE], &format!("{name}-march"));
    let truth = render_patched(
        h,
        &frame,
        &[MARCH_EVERYWHERE, ACCURATE_MARCH],
        &format!("{name}-truth"),
    );
    let k = h.atmosphere.coefficients();
    let camera_r = k.bottom_m + f64::from(altitude_m);
    let silhouettes = Silhouettes {
        ground_rad: (k.bottom_m / camera_r).asin(),
        froxel_rad: f64::from(froxel_angle_rad(frame.view_proj)),
    };
    let focal_px = f64::from(h.height) / 2.0 / (30.0_f64.to_radians()).tan();
    ring_metric(
        &image,
        &march,
        &truth,
        focal_px,
        (k.bottom_m / camera_r).asin(),
        band(silhouettes),
    )
}

fn report(name: &str, m: &RingMetric) {
    eprintln!(
        "{name}: median step {:.3e}, handoff step {:.3e} (max {:.3e}) = {:.2} x median; \
         band max step {:.2} x median (worst azimuth {:.2}); disc error against the accurate \
         march rms {:.4}, max {:.4}; the 24 step march's error at the handoff {:.4}",
        m.median_step,
        m.handoff_step,
        m.handoff_step_max,
        m.step_ratio(),
        m.band_ratio,
        m.band_ratio_max,
        m.disc_error_rms,
        m.disc_error_max,
        m.march_error,
    );
}

/// The band of `aerial_froxel` in atmosphere.wgsl, from its constants: the froxels hand over to
/// the march between the band's end and start in froxels inside the mean radius silhouette, the
/// band narrowing as the disc widens.
fn froxel_band(s: Silhouettes) -> Band {
    let constant = |name: &str| {
        let line = super::ATMOSPHERE_WGSL
            .lines()
            .find(|l| l.starts_with(&format!("const {name}: f32 = ")))
            .unwrap_or_else(|| panic!("{name} in atmosphere.wgsl"));
        line.rsplit(' ')
            .next()
            .and_then(|v| v.trim_end_matches(';').parse::<f64>().ok())
            .unwrap_or_else(|| panic!("{line}"))
    };
    let (small, wide) = (
        constant("FROXEL_BAND_SMALL_DISC_RAD"),
        constant("FROXEL_BAND_WIDE_DISC_RAD"),
    );
    let t = ((s.ground_rad - small) / (wide - small)).clamp(0.0, 1.0);
    let w = t * t * (3.0 - 2.0 * t);
    let mix = |a: &str, b: &str| constant(a) + (constant(b) - constant(a)) * w;
    let start = mix("FROXEL_BAND_START", "FROXEL_BAND_START_WIDE");
    let end = mix("FROXEL_BAND_END", "FROXEL_BAND_END_WIDE");
    Band {
        inner_rad: s.ground_rad - end * s.froxel_rad,
        outer_rad: s.ground_rad - start * s.froxel_rad,
    }
}

/// The scenes of the discriminating run of D44: the 600 km planet from 1,500 km and the 10 km
/// planet from 25 km are the same geometry scaled (the atmosphere is relative, D25), as are the
/// two closer views.
const SCENES: [(&str, f32, f32); 4] = [
    ("ring-600km-1500km", 600_000.0, 1_500_000.0),
    ("ring-10km-25km", 10_000.0, 25_000.0),
    ("ring-600km-300km", 600_000.0, 300_000.0),
    ("ring-10km-5km", 10_000.0, 5_000.0),
];

/// The exit criterion of D44 at 1,500 km over the 600 km planet and the same geometry at 10 km:
/// the step across the froxel to march handoff is under twice the median radial pixel to pixel
/// step over the disc. The numbers of all four scenes print with `--nocapture`; set
/// `VX_RING_DIR` to write the frames. Before the fix (86b9711) the step was 13.3 times the
/// median at both radii (the slices were quadratic over the 550 km range, about ten kilometres
/// apart where the rays meet the dense air), the same at both radii, so the ring was geometry;
/// the froxels also erred by 1.3 % RMS across the disc. After: 0.70 and 0.71 times the median,
/// 0.04 % RMS. From 300 km (and 5 km over the 10 km planet) the step is 3.7 times a median
/// step ten times smaller (the disc fills the frame), 1.6e-5 in HDR luminance, against 198
/// times before; the band is narrower there to keep the march's cost down.
#[test]
fn the_orbit_ring_is_under_twice_the_median_step() {
    let Some(mut h) = Harness::new(1920, 1080) else {
        eprintln!(
            "no GPU adapter available, skipping the_orbit_ring_is_under_twice_the_median_step"
        );
        return;
    };
    let mut ratios = Vec::new();
    for (name, radius_m, altitude_m) in SCENES {
        let m = measure_scene(&mut h, name, radius_m, altitude_m, froxel_band);
        report(name, &m);
        ratios.push((name, m.step_ratio()));
    }
    let (_, far_600) = ratios[0];
    let (_, far_10) = ratios[1];
    assert!(
        (far_600 / far_10 - 1.0).abs() < 0.05,
        "the scaled scenes agree: {ratios:?}"
    );
    assert!(far_600 < 2.0 && far_10 < 2.0, "{ratios:?}");
}
