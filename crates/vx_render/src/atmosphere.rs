//! The atmosphere LUTs (D8, D25, D44), after Hillaire 2020 ("A Scalable and Production Ready Sky
//! and Atmosphere Rendering Technique"; reference code sebh/UnrealEngineSkyAtmosphere, MIT;
//! Bevy's `bevy_pbr` atmosphere, MIT or Apache-2.0).
//!
//! Four LUTs, each written by its own compute pass so it can be timed at a pass boundary:
//! transmittance (256 x 64) and multiple scattering (32 x 32, with a sky irradiance LUT of the
//! same shape written by the same pass) when the parameters change, sky view (192 x 108) and
//! aerial perspective (32 x 32 x 32) every frame, the same two for the second light in the
//! twilight band (D43), and the sky SH buffer the lighting reads for its directional ambient
//! (D39), projected from the sky view LUT every frame. The lighting pass ([`crate::lighting`])
//! then lights the G-buffer and draws the sky into the HDR target through this pass's shared
//! group 0, which also carries the exposure buffer (D41) and the second light's LUTs.
//!
//! Units: metres for every length and per metre coefficients (engineering rule 9). LUT values
//! are per unit of sun illuminance above the atmosphere. The only position given to the shaders
//! is the camera relative to the planet centre, the negated [`crate::PlanetView::centre_m`] (D4).
//!
//! The atmosphere's ground is the planet's mean radius from [`crate::PlanetView::radius_m`];
//! [`AtmospherePass::set_params`] supplies the optical depths and scale heights, which scale with
//! that radius ([`AtmosphereParams`]).

use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering};

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use vx_core::AtmosphereParams;
use wgpu::util::DeviceExt;

use crate::post::{Exposure, uniform_entry};
use crate::timing::GpuTimer;
use crate::{AirView, FrameInput};

pub(crate) const ATMOSPHERE_WGSL: &str = include_str!("../../../assets/shaders/atmosphere.wgsl");

pub(crate) const TRANSMITTANCE_SIZE: [u32; 2] = [256, 64];
pub(crate) const MULTI_SCATTERING_SIZE: u32 = 32;
pub(crate) const SKY_VIEW_SIZE: [u32; 2] = [192, 108];
pub(crate) const AERIAL_SIZE: u32 = 32;
/// Storage writable and filterable without optional features.
const LUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Pass names (and texture labels) of the second light's LUTs (D43), in
/// [`crate::GpuTimings::SKY_AND_LIGHTING_PASSES`].
pub(crate) const SKY_VIEW_SECOND_PASS: &str = "sky view lut (second light)";
pub(crate) const AERIAL_SECOND_PASS: &str = "aerial perspective lut (second light)";
/// The sky SH's partial sums: nine RGB coefficients (as `vec4`) per sky view row.
const SKY_SH_ROWS_BYTES: u64 = SKY_VIEW_SIZE[1] as u64 * 9 * 16;
/// Steps of the transmittance integral, mirrored from `TRANSMITTANCE_STEPS` in atmosphere.wgsl.
#[cfg(test)]
pub(crate) const TRANSMITTANCE_STEPS: u32 = 128;

/// Matches `struct Atmosphere` in `assets/shaders/atmosphere.wgsl` (engineering rule 9).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct AtmosphereUniform {
    /// x: ground radius. y: top radius. z: Mie asymmetry. w: aerial perspective range. Metres.
    pub radii: [f32; 4],
    /// rgb: Rayleigh scattering per metre at the ground. w: inverse scale height.
    pub rayleigh: [f32; 4],
    /// rgb: Mie scattering per metre at the ground, the grey value times `mie_tint` (D44).
    /// w: inverse scale height.
    pub mie: [f32; 4],
    /// rgb: Mie extinction (scattering plus absorption) per metre at the ground. w: unused.
    pub mie_extinction: [f32; 4],
    /// rgb: ozone absorption per metre at the tent's peak. w: altitude of the peak.
    pub ozone: [f32; 4],
    /// rgb: ground albedo. w: half width of the ozone tent.
    pub ground: [f32; 4],
}

const _: () = assert!(size_of::<AtmosphereUniform>() == 96);
const _: () = assert!(std::mem::offset_of!(AtmosphereUniform, rayleigh) == 16);
const _: () = assert!(std::mem::offset_of!(AtmosphereUniform, mie) == 32);
const _: () = assert!(std::mem::offset_of!(AtmosphereUniform, mie_extinction) == 48);
const _: () = assert!(std::mem::offset_of!(AtmosphereUniform, ozone) == 64);
const _: () = assert!(std::mem::offset_of!(AtmosphereUniform, ground) == 80);

/// Matches `struct AtmosphereFrame` in `assets/shaders/atmosphere.wgsl`: the per frame terms of the
/// atmosphere beyond [`ViewUniform`] (whose 224 bytes are frozen), at group 0 binding 6.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct AtmosphereFrame {
    /// xyz: unit direction towards the second light, the moon (D43). w: the weight of the LUT
    /// set and the marches built for it in the sky view, aerial perspective and SH lookups, the
    /// moon's share added to the sun's set, which always counts in full (D43 as amended:
    /// additive, not a crossfade); 0 leaves every lookup as it is with the sun alone.
    pub second_light: [f32; 4],
    /// rgb: the second light's illuminance above the atmosphere in the units of the sun's.
    /// w: unused.
    pub second_illuminance: [f32; 4],
    /// rgb: the night sky's radiance per unit sun illuminance,
    /// `AtmosphereParams::night_radiance` (D41, D44): the floor the lighting adds to the sky (as
    /// airglow along the ray), the terrain and the water, which the exposure adapts to at night.
    /// w: unused.
    pub night_radiance: [f32; 4],
    /// The height fog (D60). x: extinction per metre at its bottom, 0 without fog. y: inverse of
    /// the height over which it thins by a factor e. z: height of the camera above its bottom in
    /// metres. w: distance up to which a ray through it counts as straight.
    pub fog: [f32; 4],
    /// The cloud layer (D60). x: its radius. y: the noise value its clouds begin at. z: its
    /// opacity, 0 without a layer. w: pattern periods per metre.
    pub cloud: [f32; 4],
    /// xyz: the camera in the pattern in periods. w: share of the direct light a thick cloud
    /// blocks.
    pub cloud_origin: [f32; 4],
    /// x, y: cosine and sine of the pattern's turn. z: how closed the deck is. w: share of the
    /// direct light blocked everywhere when no layer is drawn.
    pub cloud_wind: [f32; 4],
}

const _: () = assert!(size_of::<AtmosphereFrame>() == 112);

impl AtmosphereFrame {
    pub(crate) fn new(frame: &FrameInput, params: &AtmosphereParams, air: &AirView) -> Self {
        let [nr, ng, nb] = params.night_radiance.map(|x| x as f32);
        let (second_light, second_illuminance) = match frame.moon {
            Some(moon) if moon.light_blend > 0.0 => {
                // The moon's direction from the planet centre; both positions are camera
                // relative, and the parallax of the camera is negligible at the moon's distance.
                let direction = (moon.centre_m - frame.planet.centre_m).normalize_or(Vec3::Y);
                (
                    direction.extend(moon.light_blend.min(1.0)).to_array(),
                    moon.illuminance.extend(0.0).to_array(),
                )
            }
            _ => ([0.0, 1.0, 0.0, 0.0], [0.0; 4]),
        };
        let [cloud, cloud_origin, cloud_wind] = air.cloud_uniform(f64::from(frame.planet.radius_m));
        Self {
            second_light,
            second_illuminance,
            night_radiance: [nr, ng, nb, 0.0],
            fog: air.fog_uniform(f64::from(frame.planet.centre_m.length())),
            cloud,
            cloud_origin,
            cloud_wind,
        }
    }
}

/// Matches `struct View` in `assets/shaders/atmosphere.wgsl` (engineering rule 9).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct ViewUniform {
    /// Clip space to camera relative metres.
    pub inv_view_proj: [[f32; 4]; 4],
    /// xyz: camera relative to the planet centre in metres. w: radius the terrain never dips
    /// below (the ground fallback sphere), 0 to use the mean radius.
    pub camera: [f32; 4],
    /// xyz: unit direction towards the sun. w: angular radius.
    pub sun_direction: [f32; 4],
    /// rgb: sun illuminance above the atmosphere. w: unused.
    pub sun_illuminance: [f32; 4],
    /// xyz: moon centre relative to the camera in metres. w: radius, 0 without a moon.
    pub moon: [f32; 4],
    /// rgb: zero, unused since the night floor moved to [`AtmosphereFrame::night_radiance`]
    /// (D41); kept so the 224 byte layout stays frozen. w: moon albedo.
    pub night: [f32; 4],
    /// x, y: target size in pixels. z: sky ambient scale. w: angular size of a froxel in
    /// radians (the larger of its width and height).
    pub params: [f32; 4],
    /// rgb: the moon's illuminance above the atmosphere by its phase, in the units of
    /// `sun_illuminance` (D43). w: phase angle in radians, 0 at full moon.
    pub moon_light: [f32; 4],
    /// Columns of the rotation from celestial (system) axes to body fixed axes, each padded to
    /// four floats as a WGSL `mat3x3<f32>` (D43).
    pub celestial: [[f32; 4]; 3],
}

const _: () = assert!(size_of::<ViewUniform>() == 224);
const _: () = assert!(std::mem::offset_of!(ViewUniform, camera) == 64);
const _: () = assert!(std::mem::offset_of!(ViewUniform, sun_direction) == 80);
const _: () = assert!(std::mem::offset_of!(ViewUniform, sun_illuminance) == 96);
const _: () = assert!(std::mem::offset_of!(ViewUniform, moon) == 112);
const _: () = assert!(std::mem::offset_of!(ViewUniform, night) == 128);
const _: () = assert!(std::mem::offset_of!(ViewUniform, params) == 144);
const _: () = assert!(std::mem::offset_of!(ViewUniform, moon_light) == 160);
const _: () = assert!(std::mem::offset_of!(ViewUniform, celestial) == 176);

/// Matches `struct SkySh` in `assets/shaders/atmosphere.wgsl`: the sky's irradiance shape as nine
/// L2 spherical harmonic coefficients, written by the sky SH pass and read by the lighting at
/// group 2 binding 6 (D39).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct SkySh {
    /// rgb per coefficient; w as `project_sky_sh` documents it.
    pub coefficients: [[f32; 4]; 9],
    /// rgb: radiance of the height fog from the light scattered around in it (D60). w: unused.
    pub fog_light: [f32; 4],
    /// rgb: factor of the fog's forward lobe about the light. w: 1 when that light is the second.
    pub fog_beam: [f32; 4],
    /// rgb: illuminance of that light at the cloud layer. w: the softened sine of its elevation.
    pub cloud_light: [f32; 4],
    /// rgb: irradiance of the sky over the cloud layer. w: unused.
    pub cloud_sky: [f32; 4],
}

const _: () = assert!(size_of::<SkySh>() == 208);

impl ViewUniform {
    /// The view of `frame` on a `width` x `height` target, the sky ambient scaled by
    /// `sky_ambient_scale` (`AtmosphereParams::sky_ambient_scale`, D44).
    pub(crate) fn new(frame: &FrameInput, width: u32, height: u32, sky_ambient_scale: f32) -> Self {
        let (moon, albedo, moon_light) = match frame.moon {
            Some(m) => (
                m.centre_m.extend(m.radius_m).to_array(),
                m.albedo,
                m.illuminance.extend(m.phase_angle_rad).to_array(),
            ),
            None => ([0.0; 4], 0.0, [0.0; 4]),
        };
        let rotation = frame.night.celestial_to_body;
        Self {
            inv_view_proj: frame.view_proj.inverse().to_cols_array_2d(),
            camera: (-frame.planet.centre_m)
                .extend(frame.planet.occluder_radius_m)
                .to_array(),
            sun_direction: frame
                .sun
                .direction
                .normalize_or(Vec3::Y)
                .extend(frame.sun.angular_radius_rad)
                .to_array(),
            sun_illuminance: frame.sun.illuminance.extend(0.0).to_array(),
            moon,
            night: [0.0, 0.0, 0.0, albedo],
            params: [
                width as f32,
                height as f32,
                sky_ambient_scale,
                froxel_angle_rad(frame.view_proj),
            ],
            moon_light,
            celestial: [rotation.x_axis, rotation.y_axis, rotation.z_axis]
                .map(|column| column.extend(0.0).to_array()),
        }
    }
}

/// Angular size of a froxel: the field of view over the froxel count, along the wider axis. The
/// view is rotation only, so a row of the projection's upper 3 x 3 block keeps its focal scale.
fn froxel_angle_rad(view_proj: glam::Mat4) -> f32 {
    let focal = view_proj
        .row(0)
        .truncate()
        .length()
        .min(view_proj.row(1).truncate().length())
        .max(1.0e-6);
    2.0 * (1.0 / focal).atan() / AERIAL_SIZE as f32
}

/// Single scattering albedo of the haze of a planet without aerosols of its own.
const HAZE_ALBEDO: f64 = 0.9;
/// How much of the planet's `mie_tint` a haze takes on, in its single scattering albedo alone. Its
/// grains are far larger than a wavelength and dim every colour alike; what colours a dust is the
/// light it absorbs. A tinted extinction would filter its own colour out of the sunlight, and a
/// thick red dust would leave a blue scene.
const HAZE_TINT: f64 = 0.35;
/// Change of the aerosols' extinction, as a share of it, after which the static LUTs follow a
/// drifting haze (D60). The optical depth along any ray changes by at most this share, so the
/// transmittance steps by well under one step of an 8 bit display.
const HAZE_STEP: f64 = 0.006;
/// Depth of the mixed layer a thick haze fills, whatever the planet's own aerosols do, and its
/// largest share of the atmosphere on a small planet.
const HAZE_HEIGHT_M: f64 = 800.0;
const HAZE_HEIGHT_FRACTION: f64 = 0.04;
/// Asymmetry of the light scattered by a thick haze: it is scattered more than once on its way, so
/// it whitens the whole sky and not only the surroundings of the sun.
const HAZE_ASYMMETRY: f64 = 0.55;

/// Share of the haze in all aerosols, and the scale height of both together, for `haze_per_m` of
/// extinction added at the mean radius of a planet of `radius_m`.
fn haze_layer(haze_per_m: f64, params: &AtmosphereParams, radius_m: f64) -> (f64, f64) {
    let height = params.top_m(radius_m);
    let own_height = params.mie_scale_height_fraction * height;
    let (scattering, absorption) = params.mie_per_m(radius_m);
    let share = haze_per_m / (haze_per_m + scattering + absorption).max(f64::MIN_POSITIVE);
    let haze_height = HAZE_HEIGHT_M.min(HAZE_HEIGHT_FRACTION * height);
    (share, own_height + (haze_height - own_height) * share)
}

/// Single scattering albedo of the haze per channel, `albedo` in the channel the planet's aerosols
/// scatter most.
fn haze_albedo(albedo: f64, params: &AtmosphereParams) -> [f64; 3] {
    let most = params.mie_tint.into_iter().fold(0.0, f64::max);
    params.mie_tint.map(|tint| {
        let tint = if most > 0.0 { tint / most } else { 1.0 };
        albedo * (1.0 + HAZE_TINT * (tint - 1.0))
    })
}

/// The haze at the mean radius that has the extinction `per_m` on ground `ground_m` above it, by
/// the scale height of its layer; ground over `max_heights` of them looks down on the haze.
pub(crate) fn haze_at_datum(
    per_m: f64,
    ground_m: f64,
    max_heights: f64,
    params: &AtmosphereParams,
    radius_m: f64,
) -> f64 {
    let mut haze = per_m;
    for _ in 0..12 {
        let (_, height) = haze_layer(haze, params, radius_m);
        haze = per_m * (ground_m / height).clamp(0.0, max_heights).exp();
    }
    haze
}

/// Per metre coefficients and radii derived from [`AtmosphereParams`] and the planet radius, in
/// f64. The single derivation behind the uniform and the CPU reference of the transmittance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Coefficients {
    pub bottom_m: f64,
    pub top_m: f64,
    pub rayleigh_per_m: [f64; 3],
    pub inv_rayleigh_height_per_m: f64,
    /// Per channel: the grey Mie coefficients times `mie_tint` (D44).
    pub mie_scattering_per_m: [f64; 3],
    pub mie_absorption_per_m: [f64; 3],
    pub inv_mie_height_per_m: f64,
    pub mie_asymmetry: f64,
    pub ozone_per_m: [f64; 3],
    pub ozone_centre_m: f64,
    pub ozone_half_width_m: f64,
    pub ground_albedo: [f64; 3],
}

impl Coefficients {
    pub(crate) fn new(params: &AtmosphereParams, radius_m: f64) -> Self {
        let height = params.top_m(radius_m);
        let (mie_scattering_per_m, mie_absorption_per_m) = params.mie_per_m(radius_m);
        Self {
            bottom_m: radius_m,
            top_m: radius_m + height,
            rayleigh_per_m: params.rayleigh_scattering_per_m(radius_m),
            inv_rayleigh_height_per_m: 1.0 / (params.rayleigh_scale_height_fraction * height),
            mie_scattering_per_m: params.mie_tint.map(|t| mie_scattering_per_m * t),
            mie_absorption_per_m: params.mie_tint.map(|t| mie_absorption_per_m * t),
            inv_mie_height_per_m: 1.0 / (params.mie_scale_height_fraction * height),
            mie_asymmetry: params.mie_asymmetry,
            ozone_per_m: params.ozone_absorption_per_m(radius_m),
            ozone_centre_m: params.ozone_centre_fraction * height,
            ozone_half_width_m: 0.5 * params.ozone_width_fraction * height,
            ground_albedo: params.ground_albedo,
        }
    }

    /// These coefficients with `haze_per_m` of extinction at the mean radius added to the aerosols
    /// (D60), the same in every channel, scattered and absorbed in the planet's own proportions
    /// with its tint in the absorption ([`HAZE_TINT`]); a planet without aerosols takes
    /// [`HAZE_ALBEDO`]. 0 changes nothing.
    pub(crate) fn with_haze(mut self, haze_per_m: f64, params: &AtmosphereParams) -> Self {
        if haze_per_m <= 0.0 {
            return self;
        }
        let (scattering, absorption) = params.mie_per_m(self.bottom_m);
        let own = scattering + absorption;
        let albedo = if own > 0.0 {
            scattering / own
        } else {
            HAZE_ALBEDO
        };
        let albedo = haze_albedo(albedo, params);
        for (c, albedo) in albedo.into_iter().enumerate() {
            self.mie_scattering_per_m[c] += haze_per_m * albedo;
            self.mie_absorption_per_m[c] += haze_per_m * (1.0 - albedo);
        }
        let (share, height) = haze_layer(haze_per_m, params, self.bottom_m);
        self.inv_mie_height_per_m = 1.0 / height;
        self.mie_asymmetry += (HAZE_ASYMMETRY.min(self.mie_asymmetry) - self.mie_asymmetry) * share;
        self
    }

    /// Longest segment inside the atmosphere that misses the ground: the chord through the top
    /// sphere tangent to the ground. Every visible ground point is closer than this to the camera
    /// (inside the atmosphere) or to where the view ray enters it (outside), so the froxels,
    /// whose slices start at that entry, cover all terrain but valleys below the mean radius.
    pub(crate) fn aerial_range_m(&self) -> f64 {
        2.0 * ((self.top_m - self.bottom_m) * (self.top_m + self.bottom_m)).sqrt()
    }

    #[cfg(test)]
    /// Extinction per metre at radius `r_m`, as `sample_medium` in atmosphere.wgsl.
    pub(crate) fn extinction_per_m(&self, r_m: f64) -> [f64; 3] {
        let h = (r_m - self.bottom_m).max(0.0);
        let rayleigh = (-h * self.inv_rayleigh_height_per_m).exp();
        let mie = (-h * self.inv_mie_height_per_m).exp();
        let ozone = (1.0 - (h - self.ozone_centre_m).abs() / self.ozone_half_width_m).max(0.0);
        std::array::from_fn(|c| {
            let mie_ext = (self.mie_scattering_per_m[c] + self.mie_absorption_per_m[c]) * mie;
            self.rayleigh_per_m[c] * rayleigh + mie_ext + self.ozone_per_m[c] * ozone
        })
    }

    #[cfg(test)]
    /// Optical depth from radius `r_m` to the top along a ray of zenith cosine `mu`, by the
    /// quadrature of the transmittance pass: midpoints of a quadratic parameter.
    pub(crate) fn optical_depth_to_top(&self, r_m: f64, mu: f64, steps: u32) -> [f64; 3] {
        let disc = (self.top_m - r_m) * (self.top_m + r_m) + r_m * r_m * mu * mu;
        let t_max = (-r_m * mu + disc.max(0.0).sqrt()).max(0.0);
        let sin = (1.0 - mu * mu).max(0.0).sqrt();
        let n = f64::from(steps);
        let mut depth = [0.0; 3];
        for i in 0..steps {
            let s = (f64::from(i) + 0.5) / n;
            let t = s * s * t_max;
            let dt = 2.0 * s * t_max / n;
            let (x, z) = (t * sin, r_m + t * mu);
            let e = self.extinction_per_m((x * x + z * z).sqrt());
            for c in 0..3 {
                depth[c] += e[c] * dt;
            }
        }
        depth
    }

    #[cfg(test)]
    /// (r, mu) of a transmittance LUT texture coordinate, as `transmittance_r_mu`.
    pub(crate) fn transmittance_r_mu(&self, u: f64, v: f64) -> (f64, f64) {
        let unit = |u: f64, size: u32| {
            let size = f64::from(size);
            (u - 0.5 / size) * (size / (size - 1.0))
        };
        let x_mu = unit(u, TRANSMITTANCE_SIZE[0]);
        let x_r = unit(v, TRANSMITTANCE_SIZE[1]);
        let h = ((self.top_m - self.bottom_m) * (self.top_m + self.bottom_m)).sqrt();
        let rho = h * x_r;
        let r = (rho * rho + self.bottom_m * self.bottom_m).sqrt();
        let d_min = self.top_m - r;
        let d_max = rho + h;
        let d = d_min + x_mu * (d_max - d_min);
        let mu = if d > 0.0 {
            (h * h - rho * rho - d * d) / (2.0 * r * d)
        } else {
            1.0
        };
        (r, mu.clamp(-1.0, 1.0))
    }

    pub(crate) fn uniform(&self) -> AtmosphereUniform {
        let f = |x: f64| x as f32;
        let [rr, rg, rb] = self.rayleigh_per_m.map(f);
        let [or, og, ob] = self.ozone_per_m.map(f);
        let [gr, gg, gb] = self.ground_albedo.map(f);
        let [sr, sg, sb] = self.mie_scattering_per_m.map(f);
        let [er, eg, eb] =
            std::array::from_fn(|c| f(self.mie_scattering_per_m[c] + self.mie_absorption_per_m[c]));
        AtmosphereUniform {
            radii: [
                f(self.bottom_m),
                f(self.top_m),
                f(self.mie_asymmetry),
                f(self.aerial_range_m()),
            ],
            rayleigh: [rr, rg, rb, f(self.inv_rayleigh_height_per_m)],
            mie: [sr, sg, sb, f(self.inv_mie_height_per_m)],
            mie_extinction: [er, eg, eb, 0.0],
            ozone: [or, og, ob, f(self.ozone_centre_m)],
            ground: [gr, gg, gb, f(self.ozone_half_width_m)],
        }
    }
}

/// Distinguishes [`crate::FrameTargets`] instances so cached bind groups follow a resize.
static TARGETS_GENERATION: AtomicU64 = AtomicU64::new(1);

/// GPU bytes of the LUTs (both lights' sky view and aerial perspective sets included) and the
/// sky SH buffers, fixed at creation (D46, `GpuMemory::lut_bytes`).
pub(crate) fn lut_bytes() -> usize {
    let [tw, th] = TRANSMITTANCE_SIZE.map(|x| x as usize);
    let [sw, sh] = SKY_VIEW_SIZE.map(|x| x as usize);
    let ms = MULTI_SCATTERING_SIZE as usize;
    let froxels = (AERIAL_SIZE as usize).pow(3);
    let texels = tw * th + 2 * ms * ms + 2 * sw * sh + 2 * froxels;
    texels * crate::texel_bytes(LUT_FORMAT) + size_of::<SkySh>() + SKY_SH_ROWS_BYTES as usize
}

pub(crate) fn next_targets_generation() -> u64 {
    TARGETS_GENERATION.fetch_add(1, Ordering::Relaxed)
}

struct Lut {
    view: wgpu::TextureView,
}

impl Lut {
    fn new(device: &wgpu::Device, label: &str, size: [u32; 3], storage: bool) -> Self {
        let mut usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC;
        // Tests upload known LUT contents (the sky SH of a constant sky).
        if cfg!(test) {
            usage |= wgpu::TextureUsages::COPY_DST;
        }
        if storage {
            usage |= wgpu::TextureUsages::STORAGE_BINDING;
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: size[2],
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: if size[2] > 1 {
                wgpu::TextureDimension::D3
            } else {
                wgpu::TextureDimension::D2
            },
            format: LUT_FORMAT,
            usage,
            view_formats: &[],
        });
        Self {
            view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
        }
    }
}

struct Luts {
    transmittance: Lut,
    multi_scattering: Lut,
    irradiance: Lut,
    sky_view: Lut,
    aerial: Lut,
    /// The sky view and aerial perspective LUTs of the second light (D43), written only while
    /// its weight is above 0.
    sky_view_second: Lut,
    aerial_second: Lut,
}

/// The static LUTs are recomputed over two frames, transmittance then multiple scattering (which
/// reads it), so a parameter change never puts both passes in one frame's sky budget. The frame
/// between lights with the new transmittance and the previous multiple scattering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StaticLuts {
    Current,
    MultiScattering,
    Both,
}

struct LutPipelines {
    transmittance: wgpu::ComputePipeline,
    multi_scattering: wgpu::ComputePipeline,
    sky_view: wgpu::ComputePipeline,
    aerial: wgpu::ComputePipeline,
    sky_view_second: wgpu::ComputePipeline,
    aerial_second: wgpu::ComputePipeline,
    /// The sky SH's two dispatches: per LUT row partial sums, then their total.
    sky_sh_rows: wgpu::ComputePipeline,
    sky_sh: wgpu::ComputePipeline,
}

/// Bind group layouts and pipeline layouts, fixed for the pass's lifetime.
pub(crate) struct Layouts {
    pub(crate) shared: wgpu::BindGroupLayout,
    out_transmittance: wgpu::BindGroupLayout,
    out_multi_scattering: wgpu::BindGroupLayout,
    out_sky_view: wgpu::BindGroupLayout,
    out_aerial: wgpu::BindGroupLayout,
    out_sky_sh: wgpu::BindGroupLayout,
    transmittance: wgpu::PipelineLayout,
    multi_scattering: wgpu::PipelineLayout,
    sky_view: wgpu::PipelineLayout,
    aerial: wgpu::PipelineLayout,
    sky_sh: wgpu::PipelineLayout,
}

pub(crate) struct AtmospherePass {
    params: AtmosphereParams,
    radius_m: f64,
    /// Set by [`AtmospherePass::set_params`]; a frame whose planet radius differs is then logged.
    explicit_radius: bool,
    warned_radius: bool,
    /// The local air of the frame (D60), and the haze the uniform and the static LUTs were last
    /// built with.
    air: AirView,
    drawn_haze_per_m: f64,
    /// Static LUTs still to recompute after a parameter change.
    dirty: StaticLuts,
    atmosphere_uniform: wgpu::Buffer,
    view_uniform: wgpu::Buffer,
    luts: Luts,
    pub(crate) layouts: Layouts,
    /// What group 0 binds besides the LUTs, kept to rebuild it for new exposure buffers.
    shared_inputs: SharedInputs,
    /// Group 0 for the transmittance pass (both sampled LUTs are placeholders), the multiple
    /// scattering pass (the multiple scattering LUT is a placeholder), the second light's passes
    /// (its LUTs are placeholders) and every later pass, the last once per exposure buffer
    /// ([`AtmospherePass::shared_full`]). A texture cannot be bound for sampling and storage in
    /// one dispatch.
    shared: SharedGroups,
    out_transmittance: wgpu::BindGroup,
    out_multi_scattering: wgpu::BindGroup,
    out_sky_view: wgpu::BindGroup,
    out_aerial: wgpu::BindGroup,
    /// The second light's LUTs at the bindings of the sun's, so the same layouts serve.
    out_sky_view_second: wgpu::BindGroup,
    out_aerial_second: wgpu::BindGroup,
    out_sky_sh: wgpu::BindGroup,
    /// Without fog and overcast, and with them (`WEATHER` in the shader).
    pipelines: [LutPipelines; 2],
    /// [`SkySh`] for the lighting's group 2 binding 6.
    sky_sh: wgpu::Buffer,
    /// The frame's [`AtmosphereFrame`], as written by [`AtmospherePass::prepare_frame`].
    sky_frame: AtmosphereFrame,
}

/// The resources of group 0 other than the LUTs and the exposure buffers.
struct SharedInputs {
    atmosphere_uniform: wgpu::Buffer,
    view_uniform: wgpu::Buffer,
    /// [`AtmosphereFrame`] at binding 6.
    sky_frame: wgpu::Buffer,
    sampler: wgpu::Sampler,
    /// Stand in for a 2D or a 3D LUT a pass writes while group 0 is bound.
    placeholder: Lut,
    placeholder_3d: Lut,
}

/// The group 0 variants; see [`AtmospherePass::shared`].
struct SharedGroups {
    transmittance: wgpu::BindGroup,
    multi_scattering: wgpu::BindGroup,
    second_light: wgpu::BindGroup,
    /// Index `i` binds exposure buffer `i` (D41).
    full: [wgpu::BindGroup; 2],
}

/// The LUTs one group 0 variant samples.
struct SampledLuts<'a> {
    transmittance: &'a wgpu::TextureView,
    multi_scattering: &'a wgpu::TextureView,
    sky_view_second: &'a wgpu::TextureView,
    aerial_second: &'a wgpu::TextureView,
}

/// Builds every group 0 variant with `exposure` at binding 5; the LUT passes never read it, so
/// they bind the first buffer.
fn shared_groups(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    inputs: &SharedInputs,
    luts: &Luts,
    exposure: [&wgpu::Buffer; 2],
) -> SharedGroups {
    let group = |label, sampled: SampledLuts, exposure: &wgpu::Buffer| {
        let view = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: inputs.atmosphere_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: inputs.view_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&inputs.sampler),
                },
                view(3, sampled.transmittance),
                view(4, sampled.multi_scattering),
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: exposure.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: inputs.sky_frame.as_entire_binding(),
                },
                view(7, sampled.sky_view_second),
                view(8, sampled.aerial_second),
            ],
        })
    };
    let placeholder = &inputs.placeholder.view;
    let full = || SampledLuts {
        transmittance: &luts.transmittance.view,
        multi_scattering: &luts.multi_scattering.view,
        sky_view_second: &luts.sky_view_second.view,
        aerial_second: &luts.aerial_second.view,
    };
    SharedGroups {
        transmittance: group(
            "atmosphere shared (transmittance pass)",
            SampledLuts {
                transmittance: placeholder,
                multi_scattering: placeholder,
                ..full()
            },
            exposure[0],
        ),
        multi_scattering: group(
            "atmosphere shared (multiple scattering pass)",
            SampledLuts {
                multi_scattering: placeholder,
                ..full()
            },
            exposure[0],
        ),
        second_light: group(
            "atmosphere shared (second light passes)",
            SampledLuts {
                sky_view_second: placeholder,
                aerial_second: &inputs.placeholder_3d.view,
                ..full()
            },
            exposure[0],
        ),
        full: [0, 1].map(|i| group("atmosphere shared", full(), exposure[i])),
    }
}

/// A LUT sampled with the filtering sampler of group 0.
pub(crate) fn sampled_entry(
    binding: u32,
    dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: dimension,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_entry(
    binding: u32,
    dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: LUT_FORMAT,
            view_dimension: dimension,
        },
        count: None,
    }
}

fn layouts(device: &wgpu::Device) -> Layouts {
    use wgpu::TextureViewDimension::{D2, D3};
    let shared = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("atmosphere shared"),
        entries: &[
            uniform_entry(0),
            uniform_entry(1),
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            sampled_entry(3, D2),
            sampled_entry(4, D2),
            // The exposure buffer (D41), owned by the post pass.
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(size_of::<Exposure>() as u64),
                },
                count: None,
            },
            uniform_entry(6),
            // The second light's LUTs (D43): with them the lighting's fragment stage samples 16
            // textures, the default limit.
            sampled_entry(7, D2),
            sampled_entry(8, D3),
        ],
    });
    let output = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries,
        })
    };
    let out_transmittance = output("transmittance out", &[storage_entry(0, D2)]);
    let out_multi_scattering = output(
        "multiple scattering out",
        &[storage_entry(1, D2), storage_entry(2, D2)],
    );
    let out_sky_view = output("sky view out", &[storage_entry(3, D2)]);
    let out_aerial = output("aerial perspective out", &[storage_entry(4, D3)]);
    let storage = |binding, size: u64| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(size),
        },
        count: None,
    };
    let out_sky_sh = output(
        "sky sh out",
        &[
            sampled_entry(20, D2),
            storage(21, size_of::<SkySh>() as u64),
            storage(22, SKY_SH_ROWS_BYTES),
        ],
    );
    let pipeline = |label, out: &wgpu::BindGroupLayout| {
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(&shared), Some(out)],
            immediate_size: 0,
        })
    };
    let transmittance = pipeline("transmittance lut", &out_transmittance);
    let multi_scattering = pipeline("multiple scattering lut", &out_multi_scattering);
    let sky_view = pipeline("sky view lut", &out_sky_view);
    let aerial = pipeline("aerial perspective lut", &out_aerial);
    let sky_sh = pipeline("sky sh", &out_sky_sh);
    Layouts {
        shared,
        out_transmittance,
        out_multi_scattering,
        out_sky_view,
        out_aerial,
        out_sky_sh,
        transmittance,
        multi_scattering,
        sky_view,
        aerial,
        sky_sh,
    }
}

/// Builds the LUT and sky SH pipelines from one atmosphere.wgsl source inside a validation scope,
/// without the fog and the closed deck and with them.
fn lut_pipelines(
    device: &wgpu::Device,
    layouts: &Layouts,
    source: &str,
) -> Result<[LutPipelines; 2], String> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("atmosphere.wgsl"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
    });
    let pipelines = [0.0, 1.0].map(|weather| {
        let constants = [("WEATHER", weather)];
        let build_with = |label, layout, entry, zero_initialize_workgroup_memory| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    zero_initialize_workgroup_memory,
                },
                cache: None,
            })
        };
        let build = |label, layout, entry| build_with(label, layout, entry, true);
        LutPipelines {
            transmittance: build("transmittance lut", &layouts.transmittance, "transmittance"),
            multi_scattering: build(
                "multiple scattering lut",
                &layouts.multi_scattering,
                "multiple_scattering",
            ),
            sky_view: build("sky view lut", &layouts.sky_view, "sky_view"),
            aerial: build(
                "aerial perspective lut",
                &layouts.aerial,
                "aerial_perspective",
            ),
            sky_view_second: build(SKY_VIEW_SECOND_PASS, &layouts.sky_view, "sky_view_second"),
            aerial_second: build(
                AERIAL_SECOND_PASS,
                &layouts.aerial,
                "aerial_perspective_second",
            ),
            // Without the zero initialisation of workgroup memory (see `sh_row` in the shader).
            sky_sh_rows: build_with("sky sh rows", &layouts.sky_sh, "project_sky_sh_rows", false),
            sky_sh: build("sky sh", &layouts.sky_sh, "project_sky_sh"),
        }
    });
    match pollster::block_on(scope.pop()) {
        None => Ok(pipelines),
        Some(error) => Err(error.to_string()),
    }
}

impl AtmospherePass {
    /// The LUTs and their passes. Group 0 binds a placeholder exposure buffer (a pre-exposure of
    /// 1) until [`AtmospherePass::set_exposure_buffers`] hands it the post pass's pair (D41).
    pub(crate) fn new(device: &wgpu::Device, _queue: &wgpu::Queue) -> Self {
        let atmosphere_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("atmosphere uniform"),
            size: size_of::<AtmosphereUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let view_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("atmosphere view uniform"),
            size: size_of::<ViewUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("atmosphere lut sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let [tw, th] = TRANSMITTANCE_SIZE;
        let [sw, sh] = SKY_VIEW_SIZE;
        let ms = MULTI_SCATTERING_SIZE;
        let froxels = [AERIAL_SIZE, AERIAL_SIZE, AERIAL_SIZE];
        let luts = Luts {
            transmittance: Lut::new(device, "transmittance lut", [tw, th, 1], true),
            multi_scattering: Lut::new(device, "multiple scattering lut", [ms, ms, 1], true),
            irradiance: Lut::new(device, "sky irradiance lut", [ms, ms, 1], true),
            sky_view: Lut::new(device, "sky view lut", [sw, sh, 1], true),
            aerial: Lut::new(device, "aerial perspective lut", froxels, true),
            sky_view_second: Lut::new(device, SKY_VIEW_SECOND_PASS, [sw, sh, 1], true),
            aerial_second: Lut::new(device, AERIAL_SECOND_PASS, froxels, true),
        };
        let layouts = layouts(device);
        let sky_frame = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("atmosphere sky frame uniform"),
            size: size_of::<AtmosphereFrame>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shared_inputs = SharedInputs {
            atmosphere_uniform: atmosphere_uniform.clone(),
            view_uniform: view_uniform.clone(),
            sky_frame,
            sampler,
            placeholder: Lut::new(device, "lut placeholder", [1, 1, 1], false),
            placeholder_3d: Lut::new(device, "lut placeholder (3D)", [1, 1, 2], false),
        };
        let exposure = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("exposure placeholder"),
            contents: bytemuck::bytes_of(&Exposure::INITIAL),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let shared = shared_groups(
            device,
            &layouts.shared,
            &shared_inputs,
            &luts,
            [&exposure, &exposure],
        );
        let out = |label, layout: &wgpu::BindGroupLayout, entries: &[(u32, &Lut)]| {
            let entries: Vec<_> = entries
                .iter()
                .map(|(binding, lut)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: wgpu::BindingResource::TextureView(&lut.view),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries,
            })
        };
        let out_transmittance = out(
            "transmittance out",
            &layouts.out_transmittance,
            &[(0, &luts.transmittance)],
        );
        let out_multi_scattering = out(
            "multiple scattering out",
            &layouts.out_multi_scattering,
            &[(1, &luts.multi_scattering), (2, &luts.irradiance)],
        );
        let out_sky_view = out(
            "sky view out",
            &layouts.out_sky_view,
            &[(3, &luts.sky_view)],
        );
        let out_aerial = out(
            "aerial perspective out",
            &layouts.out_aerial,
            &[(4, &luts.aerial)],
        );
        let out_sky_view_second = out(
            "sky view out (second light)",
            &layouts.out_sky_view,
            &[(3, &luts.sky_view_second)],
        );
        let out_aerial_second = out(
            "aerial perspective out (second light)",
            &layouts.out_aerial,
            &[(4, &luts.aerial_second)],
        );

        let pipelines = lut_pipelines(device, &layouts, ATMOSPHERE_WGSL)
            .expect("the built in atmosphere shader must compile");
        let sky_sh = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sky sh"),
            contents: bytemuck::bytes_of(&SkySh::zeroed()),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        let out_sky_sh = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky sh out"),
            layout: &layouts.out_sky_sh,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 20,
                    resource: wgpu::BindingResource::TextureView(&luts.sky_view.view),
                },
                wgpu::BindGroupEntry {
                    binding: 21,
                    resource: sky_sh.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 22,
                    resource: device
                        .create_buffer(&wgpu::BufferDescriptor {
                            label: Some("sky sh rows"),
                            size: SKY_SH_ROWS_BYTES,
                            usage: wgpu::BufferUsages::STORAGE,
                            mapped_at_creation: false,
                        })
                        .as_entire_binding(),
                },
            ],
        });
        Self {
            params: AtmosphereParams::default(),
            radius_m: 10_000.0,
            explicit_radius: false,
            warned_radius: false,
            air: AirView::default(),
            drawn_haze_per_m: 0.0,
            dirty: StaticLuts::Both,
            atmosphere_uniform,
            view_uniform,
            luts,
            layouts,
            shared_inputs,
            shared,
            out_transmittance,
            out_multi_scattering,
            out_sky_view,
            out_aerial,
            out_sky_view_second,
            out_aerial_second,
            out_sky_sh,
            pipelines,
            sky_sh,
            sky_frame: AtmosphereFrame::zeroed(),
        }
    }

    /// Prebuilds group 0 once per exposure buffer (D41): `exposure[i]` is the buffer the
    /// exposure pass writes on frames of parity `i`. Called once with the post pass's pair; no
    /// bind group is created per frame.
    pub(crate) fn set_exposure_buffers(
        &mut self,
        device: &wgpu::Device,
        exposure: [&wgpu::Buffer; 2],
    ) {
        self.shared = shared_groups(
            device,
            &self.layouts.shared,
            &self.shared_inputs,
            &self.luts,
            exposure,
        );
    }

    /// Group 0 for a pass of a frame of parity `parity` that reads the pre-exposure: the variant
    /// binding the buffer the previous frame wrote, `1 - parity` (D41).
    pub(crate) fn shared_full(&self, parity: usize) -> &wgpu::BindGroup {
        &self.shared.full[1 - (parity & 1)]
    }

    /// The irradiance, sky view and aerial perspective LUTs, for the lighting's group 2.
    pub(crate) fn lut_views(&self) -> (&wgpu::TextureView, &wgpu::TextureView, &wgpu::TextureView) {
        (
            &self.luts.irradiance.view,
            &self.luts.sky_view.view,
            &self.luts.aerial.view,
        )
    }

    /// The [`SkySh`] buffer, for the lighting's group 2 binding 6.
    pub(crate) fn sky_sh_buffer(&self) -> &wgpu::Buffer {
        &self.sky_sh
    }
}

impl AtmospherePass {
    /// New optical depths and scale heights; the static LUTs are recomputed before the next
    /// frame. The radius sets the atmosphere's ground until a frame brings a different
    /// [`crate::PlanetView::radius_m`].
    pub(crate) fn set_params(&mut self, params: &AtmosphereParams, planet_radius_m: f64) {
        if let Err(error) = params.validate() {
            tracing::warn!("atmosphere parameters out of range, used as given: {error}");
        }
        self.params = *params;
        self.radius_m = planet_radius_m;
        self.explicit_radius = true;
        self.warned_radius = false;
        self.dirty = StaticLuts::Both;
    }

    pub(crate) fn coefficients(&self) -> Coefficients {
        Coefficients::new(&self.params, self.radius_m)
            .with_haze(self.drawn_haze_per_m, &self.params)
    }

    /// Takes the local air of the next frames (D60).
    pub(crate) fn set_air(&mut self, air: &AirView) {
        self.air = *air;
    }

    /// Whether the haze has drifted [`HAZE_STEP`] away from the one drawn. Clear air is always
    /// drawn exactly.
    fn haze_moved(&self) -> bool {
        let (scattering, absorption) = self.params.mie_per_m(self.radius_m);
        let moved = (self.air.haze_per_m - self.drawn_haze_per_m).abs();
        moved > HAZE_STEP * (scattering + absorption + self.drawn_haze_per_m)
            || (self.air.haze_per_m == 0.0 && moved > 0.0)
    }

    /// Writes the frame's uniforms. The frame's planet radius is the atmosphere's ground: when it
    /// differs from the one given to [`AtmospherePass::set_params`] the coefficients are derived
    /// again from it (logged once), so the LUTs always match the geometry the camera is in.
    pub(crate) fn prepare_frame(
        &mut self,
        queue: &wgpu::Queue,
        frame: &FrameInput,
        width: u32,
        height: u32,
    ) {
        let frame_radius_m = f64::from(frame.planet.radius_m);
        if frame_radius_m > 0.0 && ((frame_radius_m - self.radius_m) / self.radius_m).abs() > 1.0e-5
        {
            if self.explicit_radius && !self.warned_radius {
                tracing::warn!(
                    "frame planet radius {frame_radius_m} m differs from the atmosphere's {} m; \
                     the atmosphere follows the frame",
                    self.radius_m
                );
                self.warned_radius = true;
            }
            self.radius_m = frame_radius_m;
            self.dirty = StaticLuts::Both;
        }
        // One rebuild takes two frames; a haze that drifts on during it waits for the next.
        if self.dirty == StaticLuts::Current && self.haze_moved() {
            self.dirty = StaticLuts::Both;
        }
        if self.dirty == StaticLuts::Both {
            self.drawn_haze_per_m = self.air.haze_per_m;
            let uniform = self.coefficients().uniform();
            queue.write_buffer(&self.atmosphere_uniform, 0, bytemuck::bytes_of(&uniform));
        }
        let view = ViewUniform::new(frame, width, height, self.params.sky_ambient_scale as f32);
        queue.write_buffer(&self.view_uniform, 0, bytemuck::bytes_of(&view));
        let sky_frame = AtmosphereFrame::new(frame, &self.params, &self.air);
        queue.write_buffer(
            &self.shared_inputs.sky_frame,
            0,
            bytemuck::bytes_of(&sky_frame),
        );
        self.sky_frame = sky_frame;
    }

    /// Encodes the LUT passes this frame needs: transmittance or multiple scattering in the two
    /// frames after a parameter change, sky view and aerial perspective always.
    pub(crate) fn encode_luts(&mut self, encoder: &mut wgpu::CommandEncoder, timer: &mut GpuTimer) {
        profiling::scope!("atmosphere luts");
        let groups = |size: u32, workgroup: u32| size.div_ceil(workgroup);
        if self.dirty == StaticLuts::Both {
            let [tw, th] = TRANSMITTANCE_SIZE;
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("transmittance lut"),
                timestamp_writes: timer.compute_writes("transmittance lut"),
            });
            pass.set_pipeline(&self.pipelines[usize::from(self.air.has_weather())].transmittance);
            pass.set_bind_group(0, &self.shared.transmittance, &[]);
            pass.set_bind_group(1, &self.out_transmittance, &[]);
            pass.dispatch_workgroups(groups(tw, 8), groups(th, 8), 1);
            drop(pass);
            self.dirty = StaticLuts::MultiScattering;
        } else if self.dirty == StaticLuts::MultiScattering {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("multiple scattering lut"),
                timestamp_writes: timer.compute_writes("multiple scattering lut"),
            });
            pass.set_pipeline(
                &self.pipelines[usize::from(self.air.has_weather())].multi_scattering,
            );
            pass.set_bind_group(0, &self.shared.multi_scattering, &[]);
            pass.set_bind_group(1, &self.out_multi_scattering, &[]);
            pass.dispatch_workgroups(MULTI_SCATTERING_SIZE, MULTI_SCATTERING_SIZE, 1);
            drop(pass);
            self.dirty = StaticLuts::Current;
        }

        let [sw, sh] = SKY_VIEW_SIZE;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sky view lut"),
            timestamp_writes: timer.compute_writes("sky view lut"),
        });
        pass.set_pipeline(&self.pipelines[usize::from(self.air.has_weather())].sky_view);
        pass.set_bind_group(0, &self.shared.full[0], &[]);
        pass.set_bind_group(1, &self.out_sky_view, &[]);
        pass.dispatch_workgroups(groups(sw, 8), groups(sh, 8), 1);
        drop(pass);

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("aerial perspective lut"),
            timestamp_writes: timer.compute_writes("aerial perspective lut"),
        });
        pass.set_pipeline(&self.pipelines[usize::from(self.air.has_weather())].aerial);
        pass.set_bind_group(0, &self.shared.full[0], &[]);
        pass.set_bind_group(1, &self.out_aerial, &[]);
        pass.dispatch_workgroups(groups(AERIAL_SIZE, 8), groups(AERIAL_SIZE, 8), 1);
        drop(pass);

        // The second light's pair (D43), only in the band where the dominant light changes.
        if self.sky_frame.second_light[3] > 0.0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(SKY_VIEW_SECOND_PASS),
                timestamp_writes: timer.compute_writes(SKY_VIEW_SECOND_PASS),
            });
            pass.set_pipeline(&self.pipelines[usize::from(self.air.has_weather())].sky_view_second);
            pass.set_bind_group(0, &self.shared.second_light, &[]);
            pass.set_bind_group(1, &self.out_sky_view_second, &[]);
            pass.dispatch_workgroups(groups(sw, 8), groups(sh, 8), 1);
            drop(pass);

            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(AERIAL_SECOND_PASS),
                timestamp_writes: timer.compute_writes(AERIAL_SECOND_PASS),
            });
            pass.set_pipeline(&self.pipelines[usize::from(self.air.has_weather())].aerial_second);
            pass.set_bind_group(0, &self.shared.second_light, &[]);
            pass.set_bind_group(1, &self.out_aerial_second, &[]);
            pass.dispatch_workgroups(groups(AERIAL_SIZE, 8), groups(AERIAL_SIZE, 8), 1);
        }
    }

    /// The L2 SH projection of the sky view LUTs into [`SkySh`] in one workgroup, timed as
    /// `"sky sh"` (D39). The convention, as `project_sky_sh` in atmosphere.wgsl writes it and
    /// the lighting reads it: nine real SH coefficients of the sky's irradiance in body fixed
    /// axes, in the order (l, m) = (0, 0), (1, -1), (1, 0), (1, 1), (2, -2), (2, -1), (2, 0),
    /// (2, 1), (2, 2), the clamped cosine convolution included, so `sh_irradiance(c, n)` is the
    /// irradiance from the sky at the camera on a surface facing `n` in the renderer's units with
    /// the lights' illuminance applied (the second light added by its weight, D43). The
    /// lighting takes the shape `sh(n) / sh(up)` near the ground and blends it into the
    /// hemisphere weighting a few kilometres up, where the camera's sky no longer stands for the
    /// sky over the terrain (`sky_shapes` in lighting.wgsl).
    pub(crate) fn encode_sky_sh(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        timer: &mut GpuTimer,
    ) {
        profiling::scope!("sky sh");
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sky sh"),
            timestamp_writes: timer.compute_writes("sky sh"),
        });
        pass.set_bind_group(0, &self.shared.full[0], &[]);
        pass.set_bind_group(1, &self.out_sky_sh, &[]);
        // One workgroup per LUT row, then one for the total; wgpu orders the second dispatch's
        // reads after the first's writes.
        pass.set_pipeline(&self.pipelines[usize::from(self.air.has_weather())].sky_sh_rows);
        pass.dispatch_workgroups(SKY_VIEW_SIZE[1], 1, 1);
        pass.set_pipeline(&self.pipelines[usize::from(self.air.has_weather())].sky_sh);
        pass.dispatch_workgroups(1, 1, 1);
    }

    /// Rebuilds the LUT pipelines from new `atmosphere.wgsl` source and recomputes the static
    /// LUTs. All or nothing: on any error the previous pipelines stay. The lighting module,
    /// which includes the file, is rebuilt by the caller ([`crate::FramePasses`]).
    pub(crate) fn reload_luts(
        &mut self,
        device: &wgpu::Device,
        source: &str,
    ) -> Result<(), String> {
        self.pipelines = lut_pipelines(device, &self.layouts, source)?;
        self.dirty = StaticLuts::Both;
        Ok(())
    }
}

#[cfg(test)]
mod ring_tests;

#[cfg(test)]
pub(crate) mod lookup_tests;

#[cfg(test)]
pub(crate) mod tests {

    use glam::{Mat4, Vec3};
    use vx_core::{Budgets, Projection};

    use super::*;
    use crate::ao::AoPass;
    use crate::lighting::{LightResources, LightingPass, lighting_source};
    use crate::post::PostPass;
    use crate::shadow::ShadowPass;
    use crate::stars::StarBuffer;
    use crate::water::WaterPass;
    use crate::{FrameTargets, GpuTimings, MoonLight, PlanetView, SunLight};

    /// Size in bytes and member offsets of a struct declared in WGSL, from naga's front end.
    pub(crate) fn wgsl_struct_layout(source: &str, name: &str) -> (u32, Vec<u32>) {
        let module = wgpu::naga::front::wgsl::parse_str(source).expect("WGSL parses");
        let ty = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("struct {name} not found"))
            .1;
        match &ty.inner {
            wgpu::naga::TypeInner::Struct { members, span } => {
                (*span, members.iter().map(|m| m.offset).collect())
            }
            other => panic!("{name} is not a struct: {other:?}"),
        }
    }

    #[test]
    fn uniform_layouts_match_the_wgsl() {
        let lighting = lighting_source();
        for source in [ATMOSPHERE_WGSL, lighting.as_str()] {
            let (size, offsets) = wgsl_struct_layout(source, "Atmosphere");
            assert_eq!(size as usize, size_of::<AtmosphereUniform>());
            assert_eq!(
                offsets,
                [
                    std::mem::offset_of!(AtmosphereUniform, radii),
                    std::mem::offset_of!(AtmosphereUniform, rayleigh),
                    std::mem::offset_of!(AtmosphereUniform, mie),
                    std::mem::offset_of!(AtmosphereUniform, mie_extinction),
                    std::mem::offset_of!(AtmosphereUniform, ozone),
                    std::mem::offset_of!(AtmosphereUniform, ground),
                ]
                .map(|o| o as u32)
            );
            let (size, offsets) = wgsl_struct_layout(source, "View");
            assert_eq!(size as usize, size_of::<ViewUniform>());
            assert_eq!(
                offsets,
                [
                    std::mem::offset_of!(ViewUniform, inv_view_proj),
                    std::mem::offset_of!(ViewUniform, camera),
                    std::mem::offset_of!(ViewUniform, sun_direction),
                    std::mem::offset_of!(ViewUniform, sun_illuminance),
                    std::mem::offset_of!(ViewUniform, moon),
                    std::mem::offset_of!(ViewUniform, night),
                    std::mem::offset_of!(ViewUniform, params),
                    std::mem::offset_of!(ViewUniform, moon_light),
                    std::mem::offset_of!(ViewUniform, celestial),
                ]
                .map(|o| o as u32)
            );
            let (size, offsets) = wgsl_struct_layout(source, "SkySh");
            assert_eq!(size as usize, size_of::<SkySh>());
            assert_eq!(
                offsets,
                [
                    std::mem::offset_of!(SkySh, coefficients),
                    std::mem::offset_of!(SkySh, fog_light),
                    std::mem::offset_of!(SkySh, fog_beam),
                    std::mem::offset_of!(SkySh, cloud_light),
                    std::mem::offset_of!(SkySh, cloud_sky),
                ]
                .map(|o| o as u32)
            );
            let (size, offsets) = wgsl_struct_layout(source, "AtmosphereFrame");
            assert_eq!(size as usize, size_of::<AtmosphereFrame>());
            assert_eq!(
                offsets,
                [
                    std::mem::offset_of!(AtmosphereFrame, second_light),
                    std::mem::offset_of!(AtmosphereFrame, second_illuminance),
                    std::mem::offset_of!(AtmosphereFrame, night_radiance),
                    std::mem::offset_of!(AtmosphereFrame, fog),
                    std::mem::offset_of!(AtmosphereFrame, cloud),
                    std::mem::offset_of!(AtmosphereFrame, cloud_origin),
                    std::mem::offset_of!(AtmosphereFrame, cloud_wind),
                ]
                .map(|o| o as u32)
            );
        }
    }

    fn sum3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|c| a[c] + b[c])
    }

    #[test]
    fn coefficients_give_the_configured_zenith_optical_depths() {
        let fractions = AtmosphereParams::HEIGHT_FRACTION_RANGE;
        let cases = [
            (AtmosphereParams::default(), 10_000.0),
            (AtmosphereParams::default(), 50_000.0),
            (AtmosphereParams::default(), 1_000.0),
            (AtmosphereParams::default(), 6_371_000.0),
            (
                AtmosphereParams {
                    height_fraction: *fractions.start(),
                    ..AtmosphereParams::default()
                },
                10_000.0,
            ),
            (
                AtmosphereParams {
                    height_fraction: *fractions.end(),
                    ..AtmosphereParams::default()
                },
                10_000.0,
            ),
            // Coloured aerosols: the tint scales each channel's Mie depths (D44).
            (
                AtmosphereParams {
                    mie_tint: [1.0, 0.5, 0.25],
                    ..AtmosphereParams::default()
                },
                600_000.0,
            ),
        ];
        for (params, radius_m) in cases {
            let k = Coefficients::new(&params, radius_m);
            let depth = k.optical_depth_to_top(k.bottom_m, 1.0, TRANSMITTANCE_STEPS);
            let mie = params.mie_scattering_optical_depth + params.mie_absorption_optical_depth;
            let ray_ozone = sum3(params.rayleigh_optical_depth, params.ozone_optical_depth);
            let expected: [f64; 3] =
                std::array::from_fn(|c| ray_ozone[c] + mie * params.mie_tint[c]);
            for c in 0..3 {
                let error = (depth[c] - expected[c]).abs() / expected[c];
                assert!(
                    error < 0.002,
                    "radius {radius_m}: channel {c} zenith depth {} vs {}",
                    depth[c],
                    expected[c]
                );
            }
            // The Mie layer alone, whose scale height is 1.2 % of the column, is the hardest
            // part of the quadrature; the total would hide its error.
            let mie_only = Coefficients {
                rayleigh_per_m: [0.0; 3],
                ozone_per_m: [0.0; 3],
                ..k
            };
            let depth = mie_only.optical_depth_to_top(k.bottom_m, 1.0, TRANSMITTANCE_STEPS)[0];
            assert!(
                (depth - mie).abs() / mie < 0.005,
                "Mie column {depth} vs {mie}"
            );
            // Earth's sea level coefficients (Hillaire 2020) times the shrink of the scale height.
            let shrink = 8_000.0 / (params.rayleigh_scale_height_fraction * params.top_m(radius_m));
            let earth_blue_per_m = 33.1e-6 * shrink;
            assert!((k.rayleigh_per_m[2] - earth_blue_per_m).abs() / earth_blue_per_m < 0.001);
        }
    }

    #[test]
    fn transmittance_quadrature_matches_a_thin_homogeneous_layer() {
        let tau = 0.3;
        let thickness_m = 100.0;
        let k = Coefficients {
            bottom_m: 1.0e9,
            top_m: 1.0e9 + thickness_m,
            rayleigh_per_m: [tau / thickness_m; 3],
            inv_rayleigh_height_per_m: 0.0,
            mie_scattering_per_m: [0.0; 3],
            mie_absorption_per_m: [0.0; 3],
            inv_mie_height_per_m: 0.0,
            mie_asymmetry: 0.8,
            ozone_per_m: [0.0; 3],
            ozone_centre_m: 0.0,
            ozone_half_width_m: 1.0,
            ground_albedo: [0.3; 3],
        };
        for zenith_deg in [0.0_f64, 30.0, 60.0, 75.0] {
            let mu = zenith_deg.to_radians().cos();
            let depth = k.optical_depth_to_top(k.bottom_m, mu, TRANSMITTANCE_STEPS)[0];
            let analytic = (-tau / mu).exp();
            let transmittance = (-depth).exp();
            assert!(
                (transmittance - analytic).abs() < 1.0e-4,
                "zenith {zenith_deg}: {transmittance} vs {analytic}"
            );
        }
    }

    fn f16_to_f32(bits: u16) -> f32 {
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exponent = i32::from((bits >> 10) & 0x1f);
        let mantissa = f32::from(bits & 0x3ff);
        sign * match exponent {
            0 => mantissa * 2.0_f32.powi(-24),
            31 => {
                if mantissa == 0.0 {
                    f32::INFINITY
                } else {
                    f32::NAN
                }
            }
            e => (1.0 + mantissa / 1024.0) * 2.0_f32.powi(e - 15),
        }
    }

    /// `None` when the machine has no adapter, unless `VX_REQUIRE_GPU` is set: the gate and CI set
    /// it so that a missing driver fails the GPU tests instead of skipping them.
    pub(crate) fn headless_device(features: wgpu::Features) -> Option<(wgpu::Device, wgpu::Queue)> {
        let device = try_headless_device(features);
        assert!(
            device.is_some() || std::env::var_os("VX_REQUIRE_GPU").is_none(),
            "VX_REQUIRE_GPU is set and no GPU device is available"
        );
        device
    }

    fn try_headless_device(features: wgpu::Features) -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .ok()?;
        let required_features = adapter.features() & features;
        pollster::block_on(
            adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("vx_render atmosphere test device"),
                required_features,
                required_limits: wgpu::Limits {
                    max_sampled_textures_per_shader_stage: crate::SAMPLED_TEXTURES_PER_STAGE
                        .min(adapter.limits().max_sampled_textures_per_shader_stage),
                    ..Default::default()
                },
                ..Default::default()
            }),
        )
        .ok()
    }

    /// Texels of an Rgba16Float texture (2D or 3D), row major, slices last.
    pub(crate) fn read_lut(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view: &wgpu::TextureView,
    ) -> Vec<[f32; 4]> {
        let texture = view.texture();
        let (w, h, d) = (
            texture.width(),
            texture.height(),
            texture.depth_or_array_layers(),
        );
        let bytes_per_row = (w * 8).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lut readback"),
            size: u64::from(bytes_per_row * h * d),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            texture.size(),
        );
        queue.submit([encoder.finish()]);
        buffer.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let data = buffer.get_mapped_range(..).expect("mapped").to_vec();
        let mut texels = Vec::with_capacity((w * h * d) as usize);
        for row in data.chunks_exact(bytes_per_row as usize) {
            for px in row[..(w * 8) as usize].chunks_exact(8) {
                texels.push(std::array::from_fn(|c| {
                    f16_to_f32(u16::from_le_bytes([px[2 * c], px[2 * c + 1]]))
                }));
            }
        }
        texels
    }

    /// A planet of `radius_m` with the camera `altitude_m` above its north pole (+Y up), the
    /// camera looking along `forward`.
    pub(crate) fn frame_input(
        radius_m: f32,
        altitude_m: f32,
        sun: Vec3,
        forward: Vec3,
        width: u32,
        height: u32,
    ) -> FrameInput<'static> {
        let projection = Projection {
            fov_y_rad: 60.0_f32.to_radians(),
            aspect: width as f32 / height as f32,
            near_m: 0.1,
        };
        let up = if forward.cross(Vec3::Y).length() < 1.0e-3 {
            Vec3::Z
        } else {
            Vec3::Y
        };
        let f = forward.normalize();
        let right = f.cross(up).normalize();
        let view = Mat4::from_mat3(glam::Mat3::from_cols(right, right.cross(f), -f).transpose());
        FrameInput {
            view_proj: projection.matrix() * view,
            camera_offset_m: Vec3::ZERO,
            planet: PlanetView {
                centre_m: Vec3::new(0.0, -(radius_m + altitude_m), 0.0),
                radius_m,
                occluder_radius_m: radius_m * 0.9,
            },
            sun: SunLight {
                direction: sun.normalize(),
                ..Default::default()
            },
            moon: None,
            water: crate::WaterView::default(),
            shadow: None,
            night: crate::NightView::default(),
            exposure: crate::ExposureControl::Fixed { ev: 0.0 },
            ships: &[],
            ship_light: None,
            panel: None,
            egui: None,
            hologram: None,
        }
    }

    #[test]
    fn the_view_uniform_carries_the_moonlight_and_the_sky_rotation() {
        let mut frame = frame_input(10_000.0, 30.0, Vec3::Y, Vec3::X, 64, 64);
        let rotation = glam::Mat3::from_cols(Vec3::Z, Vec3::X, Vec3::Y);
        frame.night = crate::NightView {
            celestial_to_body: rotation,
        };
        frame.moon = Some(MoonLight {
            centre_m: Vec3::new(1.0e6, 0.0, 0.0),
            radius_m: 1.0e5,
            albedo: 0.12,
            illuminance: Vec3::splat(2.2e-5),
            phase_angle_rad: 0.5,
            light_blend: 0.0,
        });
        let view = ViewUniform::new(&frame, 64, 64, 1.0);
        assert_eq!(view.moon_light, [2.2e-5, 2.2e-5, 2.2e-5, 0.5]);
        assert_eq!(view.celestial[0], [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(view.celestial[2], [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(view.night[3], 0.12);
    }

    pub(crate) fn sun_at_elevation(elevation_deg: f32) -> Vec3 {
        let e = elevation_deg.to_radians();
        Vec3::new(e.cos(), e.sin(), 0.0)
    }

    pub(crate) fn run_luts(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut AtmospherePass,
        frame: &FrameInput,
    ) {
        let mut timer = GpuTimer::new(device, queue);
        // Two frames, so static LUTs pending after a parameter change are both done.
        for _ in 0..2 {
            pass.prepare_frame(queue, frame, 64, 64);
            let mut encoder = device.create_command_encoder(&Default::default());
            pass.encode_luts(&mut encoder, &mut timer);
            pass.encode_sky_sh(&mut encoder, &mut timer);
            queue.submit([encoder.finish()]);
        }
    }

    /// The haze dims every channel alike and carries the planet's tint in its absorption.
    #[test]
    fn haze_is_grey_and_absorbs_the_planets_tint() {
        let haze = 3.0e-4;
        for (params, albedo) in [
            (AtmosphereParams::default(), 0.02 / 0.022),
            (
                AtmosphereParams {
                    mie_scattering_optical_depth: 0.0,
                    mie_absorption_optical_depth: 0.0,
                    mie_tint: [1.0, 0.5, 0.25],
                    ..Default::default()
                },
                HAZE_ALBEDO,
            ),
            (
                AtmosphereParams {
                    mie_tint: [0.0; 3],
                    ..Default::default()
                },
                0.02 / 0.022,
            ),
        ] {
            let clear = Coefficients::new(&params, 600_000.0);
            assert_eq!(clear.with_haze(0.0, &params), clear);
            let hazy = clear.with_haze(haze, &params);
            for c in 0..3 {
                let added =
                    hazy.extinction_per_m(600_000.0)[c] - clear.extinction_per_m(600_000.0)[c];
                assert!((added / haze - 1.0).abs() < 1.0e-9);
                let scattered = hazy.mie_scattering_per_m[c] - clear.mie_scattering_per_m[c];
                let tint = if params.mie_tint[0] > 0.0 {
                    params.mie_tint[c]
                } else {
                    1.0
                };
                let want = haze * albedo * (1.0 - HAZE_TINT * (1.0 - tint));
                assert!((scattered / want - 1.0).abs() < 1.0e-9);
            }
        }
    }

    /// A dense haze leaves the sunlight of every preset the colour the planet's own air gives it:
    /// tinted extinction let more than twice as much blue as red through the dusty preset's. Its layer adds its own column to the planet's, however high the planet's dust reaches.
    #[test]
    fn haze_does_not_turn_the_light_of_a_dusty_planet_blue() {
        for preset in ["default", "light-dry-old", "heavy-wet-young"] {
            let planet = vx_core::PlanetParams::load_preset(preset).unwrap();
            let (params, radius_m) = (planet.atmosphere, planet.radius_m());
            let haze = haze_at_datum(1.0e-3, 0.0, 1.4, &params, radius_m);
            let clear = Coefficients::new(&params, radius_m);
            let hazy = clear.with_haze(haze, &params);
            let depth = |k: &Coefficients| k.optical_depth_to_top(k.bottom_m, 1.0, 4000);
            let (own, both) = (depth(&clear), depth(&hazy));
            let column = haze * HAZE_HEIGHT_M;
            // One layer holds both, at the height that keeps the column of a grey dust: a channel
            // the planet's own dust hardly dims loses somewhat more to it, never less.
            let [r, g, b] = std::array::from_fn(|c| (both[c] - own[c]) / column);
            assert!((r - 1.0).abs() < 0.05, "{preset}: {r}");
            assert!(b > r - 0.05 && b < 1.5, "{preset}: {r} {g} {b}");
        }
    }

    /// A haze thickening from clear to dense over a minute rebuilds the static LUTs in a small
    /// share of the frames, never lags by more than two steps, and settles on clear exactly.
    #[test]
    fn drifting_haze_rebuilds_the_static_luts_at_a_cadence() {
        let Some((device, queue)) = headless_device(wgpu::Features::empty()) else {
            eprintln!("no GPU adapter available, skipping the haze cadence");
            return;
        };
        let radius_m = 600_000.0_f32;
        let mut pass = AtmospherePass::new(&device, &queue);
        pass.set_params(&AtmosphereParams::default(), f64::from(radius_m));
        let frame = frame_input(radius_m, 2.0, Vec3::Y, Vec3::X, 64, 64);
        let mut timer = GpuTimer::new(&device, &queue);
        let mut step = |pass: &mut AtmospherePass, haze_per_m: f64| {
            pass.set_air(&AirView {
                haze_per_m,
                ..Default::default()
            });
            pass.prepare_frame(&queue, &frame, 64, 64);
            let rebuilt = pass.dirty == StaticLuts::Both;
            let mut encoder = device.create_command_encoder(&Default::default());
            pass.encode_luts(&mut encoder, &mut timer);
            queue.submit([encoder.finish()]);
            rebuilt
        };
        for _ in 0..4 {
            step(&mut pass, 0.0);
        }
        let own = 0.022 / 720.0;
        let dense = 8.8e-4;
        let frames = 3600;
        let mut rebuilds = 0;
        for i in 1..=frames {
            // The visibility eases on a logarithmic scale.
            let haze = own * ((dense / own + 1.0f64).powf(f64::from(i) / f64::from(frames)) - 1.0);
            rebuilds += u32::from(step(&mut pass, haze));
            let lag = (haze - pass.drawn_haze_per_m).abs() / (own + haze);
            assert!(lag < 2.0 * HAZE_STEP, "{lag} at {i}");
        }
        assert!((200..800).contains(&rebuilds), "{rebuilds} rebuilds");
        for _ in 0..4 {
            step(&mut pass, 0.0);
        }
        assert_eq!(pass.drawn_haze_per_m, 0.0);
        assert!(!step(&mut pass, 0.0));
    }

    /// Prints the GPU time of one rebuild of the static LUTs, which a drifting haze spreads over
    /// two frames.
    #[test]
    #[ignore = "a measurement"]
    fn measure_a_static_lut_rebuild() {
        let Some((device, queue)) = headless_device(wgpu::Features::TIMESTAMP_QUERY) else {
            eprintln!("no GPU adapter available, skipping the rebuild measurement");
            return;
        };
        let radius_m = 300_000.0_f32;
        let mut pass = AtmospherePass::new(&device, &queue);
        pass.set_params(&AtmosphereParams::default(), f64::from(radius_m));
        let frame = frame_input(radius_m, 2.0, Vec3::Y, Vec3::X, 64, 64);
        let mut timer = GpuTimer::new(&device, &queue);
        let mut sums = std::collections::BTreeMap::<&'static str, (f64, u32)>::new();
        for i in 0..400 {
            pass.set_air(&AirView {
                haze_per_m: 1.0e-5 * f64::from(1 + i),
                ..Default::default()
            });
            pass.prepare_frame(&queue, &frame, 64, 64);
            timer.begin_frame(&device);
            let mut encoder = device.create_command_encoder(&Default::default());
            pass.encode_luts(&mut encoder, &mut timer);
            timer.end_frame(&mut encoder);
            queue.submit([encoder.finish()]);
            timer.after_submit();
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            timer.poll(&device);
            let Some(timings) = timer.timings() else {
                continue;
            };
            for name in ["transmittance lut", "multiple scattering lut"] {
                if let Some(ms) = timings.pass_ms(name) {
                    let sum = sums.entry(name).or_default();
                    *sum = (sum.0 + ms, sum.1 + 1);
                }
            }
        }
        for (name, (sum, n)) in sums {
            println!("LUT-REBUILD {name}: {:.4} ms over {n}", sum / f64::from(n));
        }
    }

    /// Row of the sky view LUT whose texel centre is the last one above the horizon.
    fn last_row_above_horizon() -> usize {
        let h = SKY_VIEW_SIZE[1] as f64;
        (0..SKY_VIEW_SIZE[1] as usize)
            .rev()
            .find(|&row| {
                let v = (row as f64 + 0.5) / h;
                (v - 0.5 / h) * (h / (h - 1.0)) < 0.5
            })
            .expect("a row above the horizon")
    }

    fn luminance(c: [f32; 4]) -> f32 {
        0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    }

    #[test]
    fn atmosphere_luts_on_the_gpu() {
        let Some((device, queue)) = headless_device(wgpu::Features::empty()) else {
            eprintln!("no GPU adapter available, skipping atmosphere_luts_on_the_gpu");
            return;
        };
        let radius_m = 10_000.0_f32;
        let mut pass = AtmospherePass::new(&device, &queue);
        pass.set_params(&AtmosphereParams::default(), f64::from(radius_m));

        let noon = frame_input(radius_m, 2.0, Vec3::Y, Vec3::X, 64, 64);
        run_luts(&device, &queue, &mut pass, &noon);
        let transmittance = read_lut(&device, &queue, &pass.luts.transmittance.view);
        let [tw, th] = TRANSMITTANCE_SIZE.map(|x| x as usize);
        let k = pass.coefficients();

        // Column 0 looks straight up: 1 at the top row, decreasing towards the ground.
        let column: Vec<f32> = (0..th).map(|row| transmittance[row * tw][2]).collect();
        assert!(
            column[th - 1] > 0.999,
            "top of the atmosphere: {}",
            column[th - 1]
        );
        assert!(
            column.windows(2).all(|w| w[0] <= w[1] + 1.0e-3),
            "transmittance must not decrease with altitude: {column:?}"
        );
        // The GPU table against the CPU reference at a spread of texels (f16 storage).
        for (x, y) in [(0, 0), (40, 3), (128, 20), (200, 40), (250, 63), (255, 0)] {
            let (r, mu) =
                k.transmittance_r_mu((x as f64 + 0.5) / tw as f64, (y as f64 + 0.5) / th as f64);
            let depth = k.optical_depth_to_top(r, mu, TRANSMITTANCE_STEPS);
            let gpu = transmittance[y * tw + x];
            for c in 0..3 {
                let cpu = (-depth[c]).exp() as f32;
                assert!(
                    (gpu[c] - cpu).abs() < 2.0e-3 + 0.01 * cpu,
                    "texel ({x}, {y}) channel {c}: gpu {} cpu {cpu}",
                    gpu[c]
                );
            }
        }

        let multi = read_lut(&device, &queue, &pass.luts.multi_scattering.view);
        let irradiance = read_lut(&device, &queue, &pass.luts.irradiance.view);
        let ms = MULTI_SCATTERING_SIZE as usize;
        // Sun at the zenith (last column) at the ground (row 0).
        let noon_ms = multi[ms - 1];
        let noon_irradiance = irradiance[ms - 1];
        assert!(noon_ms.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(
            noon_ms[2] > noon_ms[0],
            "multiple scattering is blue: {noon_ms:?}"
        );
        // Sky irradiance on a horizontal surface at noon is about a tenth to a quarter of the
        // sun's (clear sky, Earth like optical depths), bluer than the sun.
        assert!(
            noon_irradiance[2] > 0.08 && noon_irradiance[2] < 0.4,
            "sky irradiance at noon {noon_irradiance:?}"
        );
        assert!(noon_irradiance[2] > noon_irradiance[1] && noon_irradiance[1] > noon_irradiance[0]);
        // Night: sun far below the horizon (first column).
        assert!(irradiance[0].iter().take(3).all(|v| *v < 1.0e-3));

        let sky_noon = read_lut(&device, &queue, &pass.luts.sky_view.view);
        let [sw, _] = SKY_VIEW_SIZE.map(|x| x as usize);
        let zenith = sky_noon[0];
        assert!(
            zenith[2] > zenith[1] && zenith[1] > zenith[0] && zenith[0] > 0.0,
            "zenith sky is blue: {zenith:?}"
        );
        let horizon_row = last_row_above_horizon();
        let noon_horizon = sky_noon[horizon_row * sw];

        let low = frame_input(radius_m, 2.0, sun_at_elevation(2.0), Vec3::X, 64, 64);
        run_luts(&device, &queue, &mut pass, &low);
        let sky_low = read_lut(&device, &queue, &pass.luts.sky_view.view);
        let low_horizon = sky_low[horizon_row * sw];
        let redness = |c: [f32; 4]| c[0] / c[2];
        eprintln!(
            "horizon towards the sun, noon {noon_horizon:?} r/b {:.3}, sun 2 deg {low_horizon:?} r/b {:.3}",
            redness(noon_horizon),
            redness(low_horizon)
        );
        assert!(
            redness(low_horizon) > 1.3 * redness(noon_horizon),
            "a low sun reddens the horizon"
        );

        // From 100 km the planet (10 km) is a disc of about 5 degrees; the atmosphere is a thin
        // blue ring just above the planet's horizon, black space above it.
        let tilted = Vec3::new(1.0, 1.0, 0.0).normalize();
        let orbit = frame_input(radius_m, 100_000.0, tilted, Vec3::X, 64, 64);
        run_luts(&device, &queue, &mut pass, &orbit);
        let sky_orbit = read_lut(&device, &queue, &pass.luts.sky_view.view);
        let column: Vec<[f32; 4]> = (0..=horizon_row).map(|row| sky_orbit[row * sw]).collect();
        let peak = column
            .iter()
            .copied()
            .max_by(|a, b| luminance(*a).total_cmp(&luminance(*b)))
            .expect("rows");
        let peak_row = column.iter().position(|c| *c == peak).expect("peak row");
        eprintln!("orbit limb: peak {peak:?} at row {peak_row} of {horizon_row}");
        assert!(luminance(peak) > 1.0e-3, "the limb is lit: {peak:?}");
        assert!(peak[2] > peak[0], "the limb is blue: {peak:?}");
        assert!(peak_row + 6 >= horizon_row, "the rim hugs the horizon");
        assert!(
            column[..horizon_row / 2]
                .iter()
                .all(|c| luminance(*c) < 1.0e-5),
            "space above the limb is black"
        );

        // Aerial perspective from the ground at noon: more haze with distance.
        let aerial = read_lut(&device, &queue, &pass.luts.aerial.view);
        assert!(aerial.iter().all(|c| c.iter().all(|v| v.is_finite())));
        run_luts(&device, &queue, &mut pass, &noon);
        let aerial = read_lut(&device, &queue, &pass.luts.aerial.view);
        let a = AERIAL_SIZE as usize;
        let centre = |slice: usize| aerial[slice * a * a + (a / 2) * a + a / 2];
        let near = centre(1);
        let far = centre(a - 1);
        assert!(
            far[3] > near[3] && far[3] <= 1.0,
            "opacity grows: {near:?} {far:?}"
        );
        assert!(far[2] > near[2], "in-scattering grows: {near:?} {far:?}");
    }

    /// The radius independent LUT checks at both ends of the radius range (D11) and at the 50 km
    /// configuration of the exit criteria: finite everywhere, a blue zenith, the transmittance 1
    /// at the top and never decreasing upwards, and the GPU table matching the CPU reference.
    #[test]
    fn atmosphere_luts_across_the_radius_range() {
        let Some((device, queue)) = headless_device(wgpu::Features::empty()) else {
            eprintln!("no GPU adapter available, skipping atmosphere_luts_across_the_radius_range");
            return;
        };
        let mut pass = AtmospherePass::new(&device, &queue);
        let [tw, th] = TRANSMITTANCE_SIZE.map(|x| x as usize);
        for radius_m in [1_000.0_f32, 50_000.0, 6_371_000.0] {
            pass.set_params(&AtmosphereParams::default(), f64::from(radius_m));
            let frame = frame_input(radius_m, 2.0, Vec3::new(0.4, 0.9, 0.2), Vec3::X, 64, 64);
            run_luts(&device, &queue, &mut pass, &frame);
            for (name, view) in [
                ("transmittance", &pass.luts.transmittance.view),
                ("multiple scattering", &pass.luts.multi_scattering.view),
                ("irradiance", &pass.luts.irradiance.view),
                ("sky view", &pass.luts.sky_view.view),
                ("aerial perspective", &pass.luts.aerial.view),
            ] {
                let texels = read_lut(&device, &queue, view);
                assert!(
                    texels
                        .iter()
                        .all(|c| c.iter().all(|v| v.is_finite() && *v >= 0.0)),
                    "{name} LUT finite and non negative at radius {radius_m}"
                );
            }
            let sky = read_lut(&device, &queue, &pass.luts.sky_view.view);
            let zenith = sky[0];
            assert!(
                zenith[2] > zenith[1] && zenith[1] > zenith[0] && zenith[0] > 0.0,
                "zenith sky is blue at radius {radius_m}: {zenith:?}"
            );
            let transmittance = read_lut(&device, &queue, &pass.luts.transmittance.view);
            let column: Vec<f32> = (0..th).map(|row| transmittance[row * tw][2]).collect();
            assert!(
                column[th - 1] > 0.999,
                "radius {radius_m}: top {}",
                column[th - 1]
            );
            assert!(column.windows(2).all(|w| w[0] <= w[1] + 1.0e-3));
            let k = pass.coefficients();
            for (x, y) in [(0, 0), (64, 10), (128, 32), (220, 50), (255, 63)] {
                let (r, mu) = k
                    .transmittance_r_mu((x as f64 + 0.5) / tw as f64, (y as f64 + 0.5) / th as f64);
                let depth = k.optical_depth_to_top(r, mu, TRANSMITTANCE_STEPS);
                let gpu = transmittance[y * tw + x];
                for c in 0..3 {
                    let cpu = (-depth[c]).exp() as f32;
                    assert!(
                        (gpu[c] - cpu).abs() < 3.0e-3 + 0.01 * cpu,
                        "radius {radius_m}, texel ({x}, {y}) channel {c}: gpu {} cpu {cpu}",
                        gpu[c]
                    );
                }
            }
        }
    }

    /// Every LUT texel finite and non negative.
    fn assert_luts_finite(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &AtmospherePass,
        what: &str,
    ) {
        for (name, view) in [
            ("transmittance", &pass.luts.transmittance.view),
            ("multiple scattering", &pass.luts.multi_scattering.view),
            ("irradiance", &pass.luts.irradiance.view),
            ("sky view", &pass.luts.sky_view.view),
            ("aerial perspective", &pass.luts.aerial.view),
        ] {
            let texels = read_lut(device, queue, view);
            assert!(
                texels
                    .iter()
                    .all(|c| c.iter().all(|v| v.is_finite() && *v >= 0.0)),
                "{name} LUT finite and non negative with {what}"
            );
        }
    }

    /// The LUTs rebuild at both ends of every [`AtmosphereParams`] range (D44): each field at the
    /// start and at the end of the range `validate` accepts, the others at their defaults, on the
    /// 600 km design planet seen from the ground and from 1,500 km. The ozone tent's width must
    /// be positive, so its lower end is 0.001 of the atmosphere.
    #[test]
    fn atmosphere_luts_at_both_ends_of_every_parameter_range() {
        let Some((device, queue)) = headless_device(wgpu::Features::empty()) else {
            eprintln!(
                "no GPU adapter available, skipping atmosphere_luts_at_both_ends_of_every_parameter_range"
            );
            return;
        };
        type Set = fn(&mut AtmosphereParams, f64);
        let p = AtmosphereParams::default;
        let fields: [(&str, (f64, f64), Set); 14] = [
            (
                "height_fraction",
                AtmosphereParams::HEIGHT_FRACTION_RANGE.into_inner(),
                |p, v| p.height_fraction = v,
            ),
            (
                "rayleigh_optical_depth",
                AtmosphereParams::OPTICAL_DEPTH_RANGE.into_inner(),
                |p, v| p.rayleigh_optical_depth = [v; 3],
            ),
            (
                "rayleigh_scale_height_fraction",
                AtmosphereParams::SCALE_HEIGHT_FRACTION_RANGE.into_inner(),
                |p, v| p.rayleigh_scale_height_fraction = v,
            ),
            (
                "mie_scattering_optical_depth",
                AtmosphereParams::OPTICAL_DEPTH_RANGE.into_inner(),
                |p, v| p.mie_scattering_optical_depth = v,
            ),
            (
                "mie_absorption_optical_depth",
                AtmosphereParams::OPTICAL_DEPTH_RANGE.into_inner(),
                |p, v| p.mie_absorption_optical_depth = v,
            ),
            (
                "mie_scale_height_fraction",
                AtmosphereParams::SCALE_HEIGHT_FRACTION_RANGE.into_inner(),
                |p, v| p.mie_scale_height_fraction = v,
            ),
            (
                "mie_asymmetry",
                AtmosphereParams::MIE_ASYMMETRY_RANGE.into_inner(),
                |p, v| p.mie_asymmetry = v,
            ),
            (
                "ozone_optical_depth",
                AtmosphereParams::OPTICAL_DEPTH_RANGE.into_inner(),
                |p, v| p.ozone_optical_depth = [v; 3],
            ),
            (
                "ozone_centre_fraction",
                AtmosphereParams::FRACTION_RANGE.into_inner(),
                |p, v| p.ozone_centre_fraction = v,
            ),
            (
                "ozone_width_fraction",
                (1.0e-3, *AtmosphereParams::FRACTION_RANGE.end()),
                |p, v| p.ozone_width_fraction = v,
            ),
            (
                "ground_albedo",
                AtmosphereParams::FRACTION_RANGE.into_inner(),
                |p, v| p.ground_albedo = [v; 3],
            ),
            (
                "mie_tint",
                AtmosphereParams::FRACTION_RANGE.into_inner(),
                |p, v| p.mie_tint = [v; 3],
            ),
            (
                "night_radiance",
                AtmosphereParams::NIGHT_RADIANCE_RANGE.into_inner(),
                |p, v| p.night_radiance = [v; 3],
            ),
            (
                "sky_ambient_scale",
                AtmosphereParams::SKY_AMBIENT_SCALE_RANGE.into_inner(),
                |p, v| p.sky_ambient_scale = v,
            ),
        ];
        let radius_m = 600_000.0_f32;
        let sun = Vec3::new(0.4, 0.9, 0.2);
        let views = [
            frame_input(radius_m, 2.0, sun, Vec3::X, 64, 64),
            frame_input(radius_m, 1.5e6, sun, Vec3::NEG_Y, 64, 64),
        ];
        let mut pass = AtmospherePass::new(&device, &queue);
        for (name, (start, end), set) in fields {
            for value in [start, end] {
                let mut params = p();
                set(&mut params, value);
                params
                    .validate()
                    .unwrap_or_else(|e| panic!("{name} = {value} is in range: {e}"));
                pass.set_params(&params, f64::from(radius_m));
                for frame in &views {
                    run_luts(&device, &queue, &mut pass, frame);
                    assert_luts_finite(&device, &queue, &pass, &format!("{name} = {value}"));
                }
            }
        }
    }

    /// Fills the G-buffer for the full frame tests: a sphere planet with a rolling normal
    /// pattern (grass, rock on steep normals), a constant distance surface, or only sky.
    const SCENE_WGSL: &str = r"
struct Scene {
    inv_view_proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    // xyz: planet centre relative to the camera. w: radius.
    planet: vec4<f32>,
    // x, y: size. z: mode (0 sphere, 1 constant distance, 2 sky, 3 plain sphere). w: distance
    // for mode 1.
    params: vec4<f32>,
};
@group(0) @binding(0) var<uniform> scene: Scene;

struct GBuffer {
    @location(0) albedo: vec4<f32>,
    @location(1) normal: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

fn depth_of(p: vec3<f32>) -> f32 {
    let clip = scene.view_proj * vec4<f32>(p, 1.0);
    return clip.z / clip.w;
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> GBuffer {
    let uv = pos.xy / scene.params.xy;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let near = scene.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let dir = normalize(near.xyz / near.w);
    let centre = scene.planet.xyz;
    let up = normalize(-centre);
    var out: GBuffer;
    out.albedo = vec4<f32>(0.0);
    out.normal = vec4<f32>(0.0);
    out.depth = 0.0;
    let grass = vec3<f32>(0.12, 0.25, 0.03);
    let mode = u32(scene.params.z + 0.5);
    if mode == 2u {
        return out;
    }
    if mode == 1u {
        let p = dir * scene.params.w;
        out.albedo = vec4<f32>(grass, 1.0);
        out.normal = vec4<f32>(up, 0.0);
        out.depth = depth_of(p);
        return out;
    }
    let oc = -centre;
    let r = length(oc);
    let radius = scene.planet.w;
    let b = dot(oc, dir);
    let c = (r - radius) * (r + radius);
    let disc = b * b - c;
    if disc < 0.0 || -b + sqrt(disc) < 0.0 {
        return out;
    }
    var t = -b - sqrt(disc);
    if t < 0.0 {
        t = -b + sqrt(disc);
    }
    let p = t * dir;
    let local = p - centre;
    let n0 = normalize(local);
    let q = local / 120.0;
    let bump = vec3<f32>(cos(q.x * 1.7 + sin(q.z)), cos(q.y * 1.3 + sin(q.x * 0.7)), cos(q.z * 1.1 + sin(q.y))) * 0.6;
    var n = normalize(n0 + bump - n0 * dot(bump, n0));
    var albedo = grass;
    if dot(n, n0) < 0.8 {
        albedo = vec3<f32>(0.42, 0.40, 0.34);
    }
    if mode == 3u {
        n = n0;
        albedo = grass;
    }
    out.albedo = vec4<f32>(albedo, 1.0);
    out.normal = vec4<f32>(n, 0.0);
    out.depth = depth_of(p);
    return out;
}
";

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Pod, Zeroable)]
    struct SceneUniform {
        inv_view_proj: [[f32; 4]; 4],
        view_proj: [[f32; 4]; 4],
        planet: [f32; 4],
        params: [f32; 4],
    }

    #[derive(Debug, Clone, Copy)]
    pub(crate) enum Surface {
        Sphere,
        PlainSphere,
        Distance(f32),
        Sky,
    }

    /// The atmosphere, the lighting and the tonemap over a test scene's G-buffer; the shadow,
    /// AO, water and star resources are the lighting's group 3 inputs, none of them drawn.
    pub(crate) struct Harness {
        pub device: wgpu::Device,
        pub queue: wgpu::Queue,
        pub atmosphere: AtmospherePass,
        pub lighting: LightingPass,
        post: PostPass,
        shadow: ShadowPass,
        ship: crate::ship::ShipPass,
        ao: AoPass,
        water: WaterPass,
        pub stars: StarBuffer,
        pub timer: GpuTimer,
        targets: FrameTargets,
        display: wgpu::TextureView,
        scene_uniform: wgpu::Buffer,
        scene_group: wgpu::BindGroup,
        scene_pipeline: wgpu::RenderPipeline,
        pub width: u32,
        pub height: u32,
    }

    impl Harness {
        pub(crate) fn new(width: u32, height: u32) -> Option<Self> {
            let (device, queue) = headless_device(wgpu::Features::TIMESTAMP_QUERY)?;
            let post = PostPass::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb);
            let mut atmosphere = AtmospherePass::new(&device, &queue);
            atmosphere.set_exposure_buffers(&device, post.exposure_buffers());
            let lighting = LightingPass::new(&device, &queue, &atmosphere);
            let water = WaterPass::new(&device, &queue, &atmosphere, &lighting);
            let shadow = ShadowPass::new(&device);
            let ship = crate::ship::ShipPass::new(&device);
            let ao = AoPass::new(&device, &queue);
            let stars = StarBuffer::new(&device);
            let timer = GpuTimer::new(&device, &queue);
            let targets = FrameTargets::new(&device, width, height);
            let display = device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("display"),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                })
                .create_view(&Default::default());
            let scene_uniform = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene uniform"),
                size: size_of::<SceneUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("scene"),
                entries: &[uniform_entry(0)],
            });
            let scene_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("scene"),
                layout: &layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: scene_uniform.as_entire_binding(),
                }],
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("scene"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("scene"),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(SCENE_WGSL)),
            });
            let target = |format| {
                Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })
            };
            let scene_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("scene"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: crate::DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[
                        target(crate::GBUFFER_ALBEDO_FORMAT),
                        target(crate::GBUFFER_NORMAL_FORMAT),
                    ],
                }),
                multiview_mask: None,
                cache: None,
            });
            Some(Self {
                device,
                queue,
                atmosphere,
                lighting,
                post,
                shadow,
                ship,
                ao,
                water,
                stars,
                timer,
                targets,
                display,
                scene_uniform,
                scene_group,
                scene_pipeline,
                width,
                height,
            })
        }

        /// Renders one frame and waits for it; returns that frame's GPU timings.
        pub(crate) fn render(
            &mut self,
            frame: &FrameInput,
            surface: Surface,
        ) -> Option<GpuTimings> {
            let (mode, distance) = match surface {
                Surface::Sphere => (0.0, 0.0),
                Surface::PlainSphere => (3.0, 0.0),
                Surface::Distance(d) => (1.0, d),
                Surface::Sky => (2.0, 0.0),
            };
            let scene = SceneUniform {
                inv_view_proj: frame.view_proj.inverse().to_cols_array_2d(),
                view_proj: frame.view_proj.to_cols_array_2d(),
                planet: frame
                    .planet
                    .centre_m
                    .extend(frame.planet.radius_m)
                    .to_array(),
                params: [self.width as f32, self.height as f32, mode, distance],
            };
            self.queue
                .write_buffer(&self.scene_uniform, 0, bytemuck::bytes_of(&scene));
            self.timer.begin_frame(&self.device);
            self.atmosphere
                .prepare_frame(&self.queue, frame, self.width, self.height);
            self.post.prepare_frame(&self.queue, frame);
            let mut encoder = self.device.create_command_encoder(&Default::default());
            {
                let attachment = |view| {
                    Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })
                };
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("scene"),
                    color_attachments: &[
                        attachment(&self.targets.albedo),
                        attachment(&self.targets.normal),
                    ],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.targets.depth,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(crate::DEPTH_CLEAR),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: self.timer.render_writes("gbuffer (test scene)"),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.scene_pipeline);
                pass.set_bind_group(0, &self.scene_group, &[]);
                pass.draw(0..3, 0..1);
            }
            self.atmosphere.encode_luts(&mut encoder, &mut self.timer);
            self.atmosphere.encode_sky_sh(&mut encoder, &mut self.timer);
            self.lighting.encode(
                &self.device,
                &mut encoder,
                &self.targets,
                &self.atmosphere,
                &LightResources {
                    ship: &self.ship,
                    shadow: &self.shadow,
                    ao: &self.ao,
                    water: &self.water,
                    stars: &self.stars,
                },
                0,
                &mut self.timer,
            );
            self.post.encode_tonemap(
                &self.device,
                &mut encoder,
                &self.targets,
                &self.display,
                &mut self.timer,
            );
            self.timer.end_frame(&mut encoder);
            self.queue.submit([encoder.finish()]);
            self.timer.after_submit();
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            self.timer.poll(&self.device);
            self.timer.timings().filter(|t| t.frames_old == 0)
        }

        /// The tonemapped frame as sRGB encoded RGBA8.
        pub(crate) fn read_display(&self) -> Vec<u8> {
            let texture = self.display.texture();
            let bytes_per_row = (self.width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
                * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("display readback"),
                size: u64::from(bytes_per_row * self.height),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = self.device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_buffer(
                texture.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(bytes_per_row),
                        rows_per_image: Some(self.height),
                    },
                },
                texture.size(),
            );
            self.queue.submit([encoder.finish()]);
            buffer.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            let data = buffer.get_mapped_range(..).expect("mapped");
            data.chunks_exact(bytes_per_row as usize)
                .flat_map(|row| row[..(self.width * 4) as usize].to_vec())
                .collect()
        }

        pub(crate) fn read_hdr(&self) -> Vec<[f32; 4]> {
            read_lut(&self.device, &self.queue, &self.targets.hdr)
        }

        /// The G-buffer normals of the last frame (xyz, zero where the sky shows), read by a
        /// compute pass (the G-buffer targets are not copyable).
        pub(crate) fn read_normals(&self) -> Vec<[f32; 4]> {
            const SOURCE: &str = r"
@group(0) @binding(0) var normal: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<vec4<f32>>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(normal);
    if id.x < size.x && id.y < size.y {
        out[id.y * size.x + id.x] = textureLoad(normal, id.xy, 0);
    }
}
";
            let device = &self.device;
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("normal readback"),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(SOURCE)),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("normal readback"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            let bytes = u64::from(self.width * self.height) * 16;
            let out = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("normal readback out"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("normal readback"),
                size: bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("normal readback"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&self.targets.normal),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: out.as_entire_binding(),
                    },
                ],
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
            }
            encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, bytes);
            self.queue.submit([encoder.finish()]);
            readback.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            bytemuck::pod_collect_to_vec(&readback.get_mapped_range(..).expect("mapped"))
        }
    }

    /// Ground at 30 m, sky and terrain, sun 50 degrees up behind the right shoulder.
    fn ground_view(
        width: u32,
        height: u32,
        sun_elevation_deg: f32,
        forward: Vec3,
    ) -> FrameInput<'static> {
        let e = sun_elevation_deg.to_radians();
        let sun = Vec3::new(0.5 * e.cos(), e.sin(), 0.85 * e.cos());
        frame_input(10_000.0, 30.0, sun, forward, width, height)
    }

    /// The sun's colour reaches every term (D44): with a sun of illuminance (1, 0, 0) the red
    /// channel of the HDR frame is a white sun's and green and blue keep only the light that does
    /// not come from the sun (the night floor), so the sky, the aerial perspective (froxels and
    /// march), the ambient and the terrain's sun term all scale per channel.
    #[test]
    fn the_sun_colour_scales_every_term_per_channel() {
        let Some(mut h) = Harness::new(160, 90) else {
            eprintln!(
                "no GPU adapter available, skipping the_sun_colour_scales_every_term_per_channel"
            );
            return;
        };
        let (w, hh) = (h.width, h.height);
        let views = [
            ground_view(w, hh, 20.0, Vec3::new(1.0, -0.05, 0.0)),
            frame_input(
                10_000.0,
                30_000.0,
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(0.0, -1.0, 0.05),
                w,
                hh,
            ),
        ];
        for mut frame in views {
            let mut hdr = |illuminance: Vec3| {
                frame.sun.illuminance = illuminance;
                h.render(&frame, Surface::Sphere);
                h.render(&frame, Surface::Sphere);
                h.read_hdr()
            };
            let white = hdr(Vec3::ONE);
            let red = hdr(Vec3::X);
            let dark = hdr(Vec3::ZERO);
            let close = |a: f32, b: f32| (a - b).abs() <= 1.0e-6 + 2.0e-3 * a.abs().max(b.abs());
            let mut lit = 0;
            for ((w, r), d) in white.iter().zip(&red).zip(&dark) {
                assert!(close(r[0], w[0]), "red follows the white sun: {r:?} {w:?}");
                assert!(close(r[1], d[1]) && close(r[2], d[2]), "{r:?} {d:?}");
                lit += usize::from(w[0] > 10.0 * d[0] + 1.0e-4);
            }
            assert!(lit > white.len() / 20, "the sun lights the frame: {lit}");
        }
    }

    #[test]
    fn lighting_and_tonemap_produce_a_blue_sky_and_lit_terrain() {
        let Some(mut h) = Harness::new(320, 180) else {
            eprintln!(
                "no GPU adapter available, skipping lighting_and_tonemap_produce_a_blue_sky_and_lit_terrain"
            );
            return;
        };
        let forward = Vec3::new(1.0, -0.05, 0.0);
        let noon = ground_view(h.width, h.height, 60.0, forward);
        h.render(&noon, Surface::Sphere);
        let hdr = h.read_hdr();
        assert!(
            hdr.iter()
                .all(|c| c.iter().all(|v| v.is_finite() && *v >= 0.0))
        );
        let display = h.read_display();
        let px = |x: u32, y: u32| {
            let i = ((y * h.width + x) * 4) as usize;
            [display[i], display[i + 1], display[i + 2]]
        };
        let sky = px(h.width / 2, 2);
        assert!(sky[2] > sky[1] && sky[1] > sky[0], "sky is blue: {sky:?}");
        let ground = px(h.width / 2, h.height - 2);
        assert!(
            ground[1] > ground[0] && ground[1] > ground[2],
            "grass is green: {ground:?}"
        );
        assert!(ground[1] > 40, "grass is lit: {ground:?}");

        // The night floor is the physical `night_radiance` (D41), so the night reads at the top
        // of the exposure range rather than at the noon exposure.
        let mut night = ground_view(h.width, h.height, -30.0, forward);
        night.exposure = crate::ExposureControl::Fixed { ev: 14.0 };
        h.render(&night, Surface::Sphere);
        let display = h.read_display();
        let sky = [display[8], display[9], display[10]];
        assert!(
            sky[2] > 0 && sky[2] >= sky[0],
            "night sky is dark blue, not black: {sky:?}"
        );
    }

    struct Measurement {
        /// Median of each pass over the frames it ran in.
        passes: Vec<(&'static str, f64)>,
        /// Median and largest per frame sky and lighting time.
        sky_median_ms: f64,
        sky_max_ms: f64,
    }

    fn measure(
        h: &mut Harness,
        frame: &FrameInput,
        surface: Surface,
        frames: usize,
        static_luts: bool,
    ) -> Measurement {
        let mut samples: Vec<(&'static str, Vec<f64>)> = Vec::new();
        let mut sky = Vec::new();
        for i in 0..frames + 5 {
            if static_luts && h.atmosphere.dirty == StaticLuts::Current {
                h.atmosphere.dirty = StaticLuts::Both;
            }
            let Some(timings) = h.render(frame, surface) else {
                continue;
            };
            if i < 5 {
                continue;
            }
            sky.push(timings.sky_and_lighting_ms());
            for (name, ms) in timings.passes {
                match samples.iter_mut().find(|(n, _)| *n == name) {
                    Some((_, v)) => v.push(ms),
                    None => samples.push((name, vec![ms])),
                }
            }
        }
        sky.sort_by(f64::total_cmp);
        Measurement {
            passes: samples
                .into_iter()
                .map(|(name, mut v)| {
                    v.sort_by(f64::total_cmp);
                    (name, v[v.len() / 2])
                })
                .collect(),
            sky_median_ms: sky.get(sky.len() / 2).copied().unwrap_or(f64::NAN),
            sky_max_ms: sky.last().copied().unwrap_or(f64::NAN),
        }
    }

    #[test]
    fn gpu_pass_times_at_1080p() {
        let Some(mut h) = Harness::new(1920, 1080) else {
            eprintln!("no GPU adapter available, skipping gpu_pass_times_at_1080p");
            return;
        };
        if !h.timer.supported() {
            eprintln!("no timestamp queries on this adapter, skipping gpu_pass_times_at_1080p");
            return;
        }
        let (w, hh) = (h.width, h.height);
        let level = Vec3::new(1.0, -0.05, 0.0);
        let mut twilight = ground_view(w, hh, -14.0, level);
        twilight.moon = Some(MoonLight {
            centre_m: twilight.planet.centre_m + Vec3::new(-0.3, 0.6, 0.7).normalize() * 3.8e8,
            radius_m: 1.7e6,
            albedo: 0.12,
            illuminance: Vec3::splat(2.2e-5),
            phase_angle_rad: 0.0,
            light_blend: 0.5,
        });
        // The night side from orbit under a full moon: the second light's froxels and its march
        // in the band at the silhouette (D43, D44).
        let mut moonlit_orbit = frame_input(
            600_000.0,
            1_500_000.0,
            Vec3::new(0.3, -1.0, 0.2),
            Vec3::NEG_Y,
            w,
            hh,
        );
        moonlit_orbit.moon = Some(MoonLight {
            centre_m: moonlit_orbit.planet.centre_m + Vec3::new(0.3, 1.0, 0.2).normalize() * 3.8e8,
            radius_m: 1.7e6,
            albedo: 0.12,
            illuminance: Vec3::splat(2.2e-5),
            phase_angle_rad: 0.0,
            light_blend: 1.0,
        });
        let scenes = [
            (
                "ground, half sky",
                ground_view(w, hh, 50.0, level),
                Surface::Sphere,
                false,
            ),
            (
                "ground, static LUTs alternating every frame",
                ground_view(w, hh, 50.0, level),
                Surface::Sphere,
                true,
            ),
            (
                "ground at twilight, the second light's LUT pair (D43)",
                twilight,
                Surface::Sphere,
                false,
            ),
            (
                "600 km planet from 1,500 km straight down",
                ring_tests::straight_down(600_000.0, 1_500_000.0, w, hh),
                Surface::PlainSphere,
                false,
            ),
            (
                "600 km planet from 1,500 km at night under the moon",
                moonlit_orbit,
                Surface::PlainSphere,
                false,
            ),
            (
                "600 km planet from 300 km straight down",
                ring_tests::straight_down(600_000.0, 300_000.0, w, hh),
                Surface::PlainSphere,
                false,
            ),
            (
                "all sky",
                ground_view(w, hh, 50.0, Vec3::new(1.0, 1.0, 0.0)),
                Surface::Sky,
                false,
            ),
            (
                "all terrain at 2 km (froxels)",
                ground_view(w, hh, 50.0, level),
                Surface::Distance(2_000.0),
                false,
            ),
            (
                "1.5 km, above the 1 km atmosphere, planet fills the view (march)",
                frame_input(
                    10_000.0,
                    1_500.0,
                    Vec3::new(0.6, 0.8, 0.0),
                    Vec3::new(0.3, -1.0, 0.0),
                    w,
                    hh,
                ),
                Surface::Sphere,
                false,
            ),
            (
                "30 km, froxels with a per pixel rim",
                frame_input(
                    10_000.0,
                    30_000.0,
                    Vec3::new(1.0, 1.0, 0.0),
                    Vec3::new(0.0, -1.0, 0.05),
                    w,
                    hh,
                ),
                Surface::Sphere,
                false,
            ),
            (
                "69 km, LUT to march crossfade (atmosphere radius 8 deg)",
                frame_input(
                    10_000.0,
                    69_000.0,
                    Vec3::new(1.0, 1.0, 0.0),
                    Vec3::new(0.0, -1.0, 0.05),
                    w,
                    hh,
                ),
                Surface::Sphere,
                false,
            ),
            (
                "100 km orbit, planet and limb",
                frame_input(
                    10_000.0,
                    100_000.0,
                    Vec3::new(1.0, 1.0, 0.0),
                    Vec3::new(0.0, -1.0, 0.05),
                    w,
                    hh,
                ),
                Surface::Sphere,
                false,
            ),
        ];
        let mut worst: f64 = 0.0;
        eprintln!(
            "GPU pass medians at {w}x{hh}, 10 km planet, default atmosphere \
             (render passes exclusive, compute passes raw):"
        );
        for (name, frame, surface, static_luts) in &scenes {
            let m = measure(&mut h, frame, *surface, 30, *static_luts);
            assert!(!m.passes.is_empty(), "timings for {name}");
            // Every per frame pass is timed and counts against the sky and lighting budget.
            assert!(
                [
                    "sky view lut",
                    "aerial perspective lut",
                    "sky sh",
                    "lighting"
                ]
                .iter()
                .all(|p| GpuTimings::SKY_AND_LIGHTING_PASSES.contains(p)
                    && m.passes.iter().any(|(n, _)| n == p)),
                "every per frame sky pass is timed: {:?}",
                m.passes
            );
            worst = worst.max(m.sky_median_ms);
            let list: Vec<String> = m
                .passes
                .iter()
                .map(|(n, ms)| format!("{n} {ms:.3}"))
                .collect();
            eprintln!(
                "  {name}: {}; sky and lighting per frame median {:.3} ms, max {:.3} ms",
                list.join(", "),
                m.sky_median_ms,
                m.sky_max_ms
            );
        }
        eprintln!(
            "worst median sky and lighting {worst:.3} ms against the {} ms budget{}",
            Budgets::SKY_AND_LIGHTING_MS,
            if worst > Budgets::SKY_AND_LIGHTING_MS {
                " (OVER)"
            } else {
                ""
            }
        );
    }

    #[test]
    fn broken_shaders_keep_the_previous_pipelines() {
        let Some(mut h) = Harness::new(64, 64) else {
            eprintln!(
                "no GPU adapter available, skipping broken_shaders_keep_the_previous_pipelines"
            );
            return;
        };
        assert!(h.atmosphere.reload_luts(&h.device, "fn broken(").is_err());
        let missing_entry = ATMOSPHERE_WGSL.replace("fn sky_view(", "fn sky_view_renamed(");
        assert!(h.atmosphere.reload_luts(&h.device, &missing_entry).is_err());
        let device = h.device.clone();
        let mut lighting = |file: &str, source: &str| h.lighting.reload(&device, file, source);
        assert!(lighting("lighting.wgsl", "@fragment fn fs_main() -> nope {}").is_err());
        let no_hook = crate::stars::NIGHT_WGSL.replace("fn moon_light(", "fn moon_light_gone(");
        assert!(lighting("night.wgsl", &no_hook).is_err());
        assert!(lighting("shadow_sample.wgsl", "fn broken(").is_err());
        assert!(lighting("lighting.wgsl", crate::lighting::LIGHTING_WGSL).is_ok());
        assert!(lighting("night.wgsl", crate::stars::NIGHT_WGSL).is_ok());
        assert!(h.post.reload(&h.device, "garbage").is_err());
        assert!(h.atmosphere.reload_luts(&h.device, ATMOSPHERE_WGSL).is_ok());
        assert!(h.post.reload(&h.device, crate::post::TONEMAP_WGSL).is_ok());
        let frame = ground_view(h.width, h.height, 40.0, Vec3::new(1.0, 0.3, 0.0));
        h.render(&frame, Surface::Sphere);
        let display = h.read_display();
        let sky = &display[..3];
        assert!(
            sky[2] > sky[0],
            "the frame after failed reloads still renders: {sky:?}"
        );
    }

    /// Writes preview images (binary PPM) of a few views to `VX_PREVIEW_DIR`, for judging the look
    /// against the reference images. `cargo test -p vx_render preview -- --ignored`.
    #[test]
    #[ignore]
    fn preview_images() {
        let Ok(dir) = std::env::var("VX_PREVIEW_DIR") else {
            eprintln!("set VX_PREVIEW_DIR to write preview images");
            return;
        };
        let Some(mut h) = Harness::new(1280, 720) else {
            return;
        };
        let (w, hh) = (h.width, h.height);
        let level = Vec3::new(1.0, -0.08, 0.3);
        let moon = MoonLight {
            centre_m: Vec3::new(3.0e8, 1.2e8, 1.0e8),
            radius_m: 1.7e6,
            albedo: 0.12,
            illuminance: Vec3::splat(2.2e-5),
            phase_angle_rad: 0.0,
            light_blend: 0.0,
        };
        let mut night = ground_view(w, hh, -25.0, Vec3::new(1.0, 0.25, 0.4));
        night.moon = Some(moon);
        let mut dusk_moon = ground_view(w, hh, 4.0, Vec3::new(1.0, 0.25, 0.4));
        dusk_moon.moon = Some(moon);
        let ground = |sun: f32, forward: Vec3| (ground_view(w, hh, sun, forward), Surface::Sphere);
        let at = |altitude: f32, sun: Vec3, forward: Vec3| {
            (
                frame_input(10_000.0, altitude, sun, forward, w, hh),
                Surface::PlainSphere,
            )
        };
        let sunset = frame_input(
            10_000.0,
            30.0,
            sun_at_elevation(3.0),
            Vec3::new(1.0, -0.02, 0.15),
            w,
            hh,
        );
        let views = [
            ("noon", ground(60.0, level)),
            ("afternoon", ground(25.0, level)),
            ("sunset", (sunset, Surface::Sphere)),
            ("dusk-moon", (dusk_moon, Surface::Sphere)),
            ("night", (night, Surface::Sphere)),
            (
                "high",
                at(600.0, Vec3::new(0.5, 0.8, 0.3), Vec3::new(1.0, -0.35, 0.0)),
            ),
            (
                "orbit-2km",
                at(2_000.0, Vec3::new(1.0, 0.6, 0.2), Vec3::new(1.0, -0.6, 0.0)),
            ),
            (
                "orbit-30km",
                at(
                    30_000.0,
                    Vec3::new(1.0, 0.6, 0.2),
                    Vec3::new(0.0, -1.0, 0.1),
                ),
            ),
            (
                "orbit-69km",
                at(
                    69_000.0,
                    Vec3::new(1.0, 0.6, 0.2),
                    Vec3::new(0.0, -1.0, 0.1),
                ),
            ),
            (
                "orbit-100km",
                at(
                    100_000.0,
                    Vec3::new(1.0, 0.3, 0.4),
                    Vec3::new(0.0, -1.0, 0.0),
                ),
            ),
            ("noon-hazy", ground(60.0, level)),
            ("afternoon-hazy", ground(25.0, level)),
        ];
        let hazy = AtmosphereParams {
            mie_scattering_optical_depth: 0.04,
            mie_absorption_optical_depth: 0.004,
            ..AtmosphereParams::default()
        };
        let only = std::env::var("VX_PREVIEW_ONLY").ok();
        for (name, (frame, surface)) in views {
            if only.as_deref().is_some_and(|o| !name.contains(o)) {
                continue;
            }
            if name.ends_with("hazy") {
                h.atmosphere.set_params(&hazy, 10_000.0);
            }
            // Two frames, so static LUTs pending after a parameter change are both done.
            h.render(&frame, surface);
            h.render(&frame, surface);
            let rgba = h.read_display();
            let mut ppm = format!("P6\n{w} {hh}\n255\n").into_bytes();
            for px in rgba.chunks_exact(4) {
                ppm.extend_from_slice(&px[..3]);
            }
            let path = std::path::Path::new(&dir).join(format!("{name}.ppm"));
            std::fs::write(&path, ppm).expect("write preview");
            eprintln!("wrote {}", path.display());
        }
    }
}
