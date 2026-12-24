// Hillaire 2020 atmosphere (D8, D25): "A Scalable and Production Ready Sky and Atmosphere
// Rendering Technique", https://sebh.github.io/publications/egsr2020.pdf. Ported from the
// reference implementation sebh/UnrealEngineSkyAtmosphere (MIT) with ideas from Bevy's
// `bevy_pbr` atmosphere (MIT or Apache-2.0).
//
// Compute entry points, each dispatched in its own pass: `transmittance` (256 x 64) and
// `multiple_scattering` (32 x 32, plus the sky irradiance LUT) when the parameters change,
// `sky_view` (192 x 108), `aerial_perspective` (32 x 32 x 32 froxels) and `project_sky_sh` (the
// sky's L2 SH, D39) every frame, and `sky_view_second` and `aerial_perspective_second` (the LUTs
// of the second light, D43) only while the second light's weight is above 0.
//
// Units are metres throughout (engineering rule 9). Positions inside the atmosphere functions are
// relative to the planet centre; the only such position is the camera's, the negated planet
// centre relative to the camera (D4). Every LUT is radiance or irradiance per unit of its light's
// illuminance above the atmosphere; the lookups at the end of the file apply the illuminance.
//
// The lighting module is this file followed by `shadow_sample.wgsl`, `air.wgsl`,
// `ao_sample.wgsl`, `night.wgsl`, `water.wgsl` and `lighting.wgsl` (`crates/vx_render/src/lighting.rs`), so the
// structs, bindings of group 0 and the LUT parameterisations below are shared by both modules and
// cannot drift apart. Layouts match `AtmosphereUniform`, `ViewUniform`, `SkySh` and
// `AtmosphereFrame` in `crates/vx_render/src/atmosphere.rs` and `Exposure` in
// `crates/vx_render/src/post.rs`.

struct Atmosphere {
    // x: ground (bottom) radius. y: top radius. z: Mie asymmetry g. w: aerial perspective range.
    radii: vec4<f32>,
    // rgb: Rayleigh scattering per metre at the ground. w: 1 / Rayleigh scale height.
    rayleigh: vec4<f32>,
    // rgb: Mie scattering per metre at the ground, the grey value times `mie_tint` (D44).
    // w: 1 / Mie scale height.
    mie: vec4<f32>,
    // rgb: Mie extinction (scattering plus absorption) per metre at the ground. w: unused.
    mie_extinction: vec4<f32>,
    // rgb: ozone absorption per metre at the tent's peak. w: altitude of the peak.
    ozone: vec4<f32>,
    // rgb: ground albedo. w: half width of the ozone tent.
    ground: vec4<f32>,
};

struct View {
    // Clip space to camera relative metres (the rotation only view projection, inverted).
    inv_view_proj: mat4x4<f32>,
    // xyz: camera position relative to the planet centre. w: radius the terrain never dips below,
    // 0 for the mean radius.
    camera: vec4<f32>,
    // xyz: unit direction towards the sun. w: angular radius of the disc.
    sun_direction: vec4<f32>,
    // rgb: sun illuminance above the atmosphere. w: unused.
    sun_illuminance: vec4<f32>,
    // xyz: moon centre relative to the camera. w: moon radius, 0 when there is no moon.
    moon: vec4<f32>,
    // rgb: zero, unused (the night sky's radiance is `AtmosphereFrame::night_radiance`). w: moon
    // albedo.
    night: vec4<f32>,
    // x, y: render target size in pixels. z: sky ambient scale. w: angular size of a froxel.
    params: vec4<f32>,
    // rgb: the moon's illuminance at the planet above the atmosphere by its phase, in the units
    // of `sun_illuminance` (D43). w: phase angle in radians, 0 at full moon.
    moon_light: vec4<f32>,
    // The rotation from celestial (system) axes to body fixed axes, as three columns: a star's
    // celestial direction `d` is `celestial * d` in body fixed axes, and a body fixed ray `r` is
    // `r * celestial` in celestial axes (D43).
    celestial: mat3x3<f32>,
};

// Automatic exposure (D41), written by the exposure pass and read by every pass that writes the
// HDR target: `pre` is the scale the lighting of this frame multiplies its radiance by (the
// exposure of the frame before), `ev` the adapted exposure in stops, `target_ev` the metered one,
// `histogram` the 256 bins of log luminance.
struct Exposure {
    pre: f32,
    ev: f32,
    target_ev: f32,
    histogram: array<u32, 256>,
};

// The sky's irradiance shape as nine L2 spherical harmonic coefficients (rgb; the w of 0 to 2 hold the irradiance on the camera's horizontal and the w of 3 is 1 once it is there), projected
// from the sky view LUT each frame (D39).
struct SkySh {
    coefficients: array<vec4<f32>, 9>,
    // rgb: radiance of the height fog from the light scattered around in it (D60, `light_fog`).
    // w: unused.
    fog_light: vec4<f32>,
    // rgb: factor of the fog's forward lobe about the light. w: 1 when that is the second light.
    fog_beam: vec4<f32>,
    // rgb: illuminance of that light at the cloud layer. w: the sine of its elevation there,
    // softened so that a light at the horizon still reaches the sides of the clouds.
    cloud_light: vec4<f32>,
    // rgb: irradiance of the sky over the cloud layer. w: unused.
    cloud_sky: vec4<f32>,
};

// Per frame terms of the atmosphere beyond `View` (D43, D44), mirrored by `AtmosphereFrame` in
// atmosphere.rs.
struct AtmosphereFrame {
    // xyz: unit direction towards the second light, the moon. w: the weight of the sky view and
    // aerial perspective LUTs built for it, the moon's share added to the sun's set, which always
    // counts in full (D43 as amended: additive, not a crossfade); 0 leaves every lookup as it is
    // with the sun alone.
    second_light: vec4<f32>,
    // rgb: the second light's illuminance above the atmosphere in the units of the sun's.
    // w: unused.
    second_illuminance: vec4<f32>,
    // rgb: the night sky's radiance per unit sun illuminance (`AtmosphereParams::night_radiance`,
    // D41, D44): the night floor of the sky, the terrain and the water. w: unused.
    night_radiance: vec4<f32>,
    // The height fog (D60). x: extinction per metre at its bottom, 0 without fog. y: inverse of the
    // height over which it thins by a factor e. z: height of the camera above its bottom. w:
    // distance up to which a ray through it counts as straight (`fog_depth` in air.wgsl).
    fog: vec4<f32>,
    // The cloud layer (D60). x: its radius. y: the noise value its clouds begin at. z: its opacity,
    // 0 without a layer. w: pattern periods per metre.
    cloud: vec4<f32>,
    // xyz: the camera in the pattern, in periods. w: share of the direct light a thick cloud blocks.
    cloud_origin: vec4<f32>,
    // x, y: cosine and sine of the pattern's turn about the planet's axis. z: how closed the deck
    // is, 0 to 1. w: share of the direct light blocked everywhere when no layer is drawn.
    cloud_wind: vec4<f32>,
};

const PI: f32 = 3.14159265358979;
const TRANSMITTANCE_SIZE: vec2<f32> = vec2<f32>(256.0, 64.0);
const MULTI_SCATTERING_SIZE: f32 = 32.0;
const SKY_VIEW_SIZE: vec2<f32> = vec2<f32>(192.0, 108.0);
const AERIAL_SIZE: f32 = 32.0;
// Midpoint quadrature in a quadratic parameter (dense near the start of the ray), so the thin Mie
// layer at the ground is resolved. Mirrored by `cpu::optical_depth_to_top` in atmosphere.rs.
const TRANSMITTANCE_STEPS: u32 = 128u;
const MULTI_SCATTERING_STEPS: f32 = 20.0;
// Sky view steps grow with the ray's length through the atmosphere (the reference's variable
// sample count): the fewest for a short zenith ray, the most for the longest chord.
const SKY_VIEW_MIN_STEPS: f32 = 12.0;
const SKY_VIEW_MAX_STEPS: f32 = 32.0;
// Steps per aerial perspective slice; each column is one march written slice by slice.
const AERIAL_SUBSTEPS: u32 = 4u;
// Where in each march segment the medium is sampled (the reference implementation's 0.3).
const SEGMENT_SAMPLE: f32 = 0.3;
// The same for the steps from outside the atmosphere (D44): the midpoint, where the density of a
// ray descending into the air is close to its mean over the segment. At 1,500 km over the 600 km
// planet the lighting's 24 step march read 1.4 % off a 256 step one at 0.3, 0.12 % at 0.5 and
// 0.03 % with the steps also crowding towards the ground (`integrate_scattering`).
const SEGMENT_SAMPLE_OUTSIDE: f32 = 0.5;

@group(0) @binding(0) var<uniform> atmosphere: Atmosphere;
@group(0) @binding(1) var<uniform> frame: View;
@group(0) @binding(2) var lut_sampler: sampler;
@group(0) @binding(3) var transmittance_lut: texture_2d<f32>;
@group(0) @binding(4) var multi_scattering_lut: texture_2d<f32>;
@group(0) @binding(5) var<storage, read> exposure: Exposure;
@group(0) @binding(6) var<uniform> atmosphere_frame: AtmosphereFrame;
// The sky view and aerial perspective LUTs of the second light (D43); the sun's are the
// lighting's group 2 bindings 1 and 2.
@group(0) @binding(7) var sky_view_lut_second: texture_2d<f32>;
@group(0) @binding(8) var aerial_lut_second: texture_3d<f32>;

@group(1) @binding(0) var transmittance_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(1) var multi_scattering_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(2) var irradiance_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(3) var sky_view_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(4) var aerial_out: texture_storage_3d<rgba16float, write>;

fn bottom_radius() -> f32 {
    return atmosphere.radii.x;
}

fn top_radius() -> f32 {
    return atmosphere.radii.y;
}

// Small lift above the ground sphere, relative to the atmosphere height (the reference uses 10 m
// on Earth's 100 km).
fn ground_offset() -> f32 {
    return 1.0e-4 * (top_radius() - bottom_radius());
}

// sqrt(a^2 - b^2) without the cancellation of the squares at planetary radii.
fn sqrt_diff_sq(a: f32, b: f32) -> f32 {
    return sqrt(max((a - b) * (a + b), 0.0));
}

// Both distances along the ray to the sphere, (-1, -1) on a miss. `ro` relative to the centre.
fn ray_sphere(ro: vec3<f32>, rd: vec3<f32>, radius: f32) -> vec2<f32> {
    let r = length(ro);
    let b = dot(ro, rd);
    let c = (r - radius) * (r + radius);
    let disc = b * b - c;
    if disc < 0.0 {
        return vec2<f32>(-1.0);
    }
    let s = sqrt(disc);
    return vec2<f32>(-b - s, -b + s);
}

// Distance to the first intersection in front of the origin, or -1.
fn ray_sphere_nearest(ro: vec3<f32>, rd: vec3<f32>, radius: f32) -> f32 {
    let t = ray_sphere(ro, rd, radius);
    if t.y < 0.0 {
        return -1.0;
    }
    if t.x > 0.0 {
        return t.x;
    }
    return t.y;
}

// Texel centres at the ends of the range map to exactly 0 and 1 (the reference's sub UV mapping).
fn unit_from_sub_uv(u: f32, size: f32) -> f32 {
    return (u - 0.5 / size) * (size / (size - 1.0));
}

fn sub_uv_from_unit(u: f32, size: f32) -> f32 {
    return (u + 0.5 / (size - 1.0)) * ((size - 1.0) / size);
}

struct Medium {
    scattering: vec3<f32>,
    extinction: vec3<f32>,
    rayleigh: vec3<f32>,
    mie: vec3<f32>,
};

fn sample_medium(r: f32) -> Medium {
    let h = max(r - bottom_radius(), 0.0);
    let rayleigh_density = exp(-h * atmosphere.rayleigh.w);
    let mie_density = exp(-h * atmosphere.mie.w);
    let ozone_density = max(0.0, 1.0 - abs(h - atmosphere.ozone.w) / atmosphere.ground.w);
    var m: Medium;
    m.rayleigh = atmosphere.rayleigh.rgb * rayleigh_density;
    m.mie = atmosphere.mie.rgb * mie_density;
    m.scattering = m.rayleigh + m.mie;
    m.extinction = m.rayleigh + atmosphere.mie_extinction.rgb * mie_density
        + atmosphere.ozone.rgb * ozone_density;
    return m;
}

fn rayleigh_phase(cos_theta: f32) -> f32 {
    return 3.0 / (16.0 * PI) * (1.0 + cos_theta * cos_theta);
}

// Cornette and Shanks 1992, as in the reference implementation.
fn mie_phase(cos_theta: f32) -> f32 {
    let g = atmosphere.radii.z;
    let k = 3.0 / (8.0 * PI) * (1.0 - g * g) / (2.0 + g * g);
    let denom = max(1.0 + g * g - 2.0 * g * cos_theta, 1.0e-6);
    return k * (1.0 + cos_theta * cos_theta) / (denom * sqrt(denom));
}

// Transmittance LUT parameterisation from Bruneton 2017 (x: view zenith, y: altitude).
fn transmittance_uv(r: f32, mu: f32) -> vec2<f32> {
    let bottom = bottom_radius();
    let top = top_radius();
    let h = sqrt_diff_sq(top, bottom);
    let rho = sqrt_diff_sq(r, bottom);
    let disc = (top - r) * (top + r) + r * r * mu * mu;
    let d = max(0.0, -r * mu + sqrt(max(disc, 0.0)));
    let d_min = top - r;
    let d_max = rho + h;
    let x_mu = (d - d_min) / max(d_max - d_min, 1.0e-6);
    let x_r = rho / h;
    return vec2<f32>(
        sub_uv_from_unit(clamp(x_mu, 0.0, 1.0), TRANSMITTANCE_SIZE.x),
        sub_uv_from_unit(clamp(x_r, 0.0, 1.0), TRANSMITTANCE_SIZE.y),
    );
}

// Inverse of `transmittance_uv`: (r, mu) of a texel.
fn transmittance_r_mu(uv: vec2<f32>) -> vec2<f32> {
    let bottom = bottom_radius();
    let top = top_radius();
    let x_mu = unit_from_sub_uv(uv.x, TRANSMITTANCE_SIZE.x);
    let x_r = unit_from_sub_uv(uv.y, TRANSMITTANCE_SIZE.y);
    let h = sqrt_diff_sq(top, bottom);
    let rho = h * x_r;
    let r = sqrt(rho * rho + bottom * bottom);
    let d_min = top - r;
    let d_max = rho + h;
    let d = d_min + x_mu * (d_max - d_min);
    var mu = 1.0;
    if d > 0.0 {
        mu = (h * h - rho * rho - d * d) / (2.0 * r * d);
    }
    return vec2<f32>(r, clamp(mu, -1.0, 1.0));
}

// Transmittance from radius `r` to the top of the atmosphere along a ray of zenith cosine `mu`.
// Only meaningful for rays that miss the ground; callers apply `planet_shadow`.
fn transmittance_to_top(r: f32, mu: f32) -> vec3<f32> {
    let rr = clamp(r, bottom_radius(), top_radius());
    return textureSampleLevel(transmittance_lut, lut_sampler, transmittance_uv(rr, mu), 0.0).rgb;
}

// Visibility of the sun's centre from radius `r`, soft across the disc so the terminator does not
// alias.
fn planet_shadow(r: f32, mu_sun: f32) -> f32 {
    let sin_horizon = bottom_radius() / max(r, bottom_radius());
    let mu_horizon = -sqrt(max(1.0 - sin_horizon * sin_horizon, 0.0));
    let width = max(frame.sun_direction.w, 1.0e-3);
    return smoothstep(mu_horizon - width, mu_horizon + width, mu_sun);
}

fn multi_scattering_uv(r: f32, mu_sun: f32) -> vec2<f32> {
    let h = (r - bottom_radius()) / (top_radius() - bottom_radius());
    return vec2<f32>(
        sub_uv_from_unit(clamp(mu_sun * 0.5 + 0.5, 0.0, 1.0), MULTI_SCATTERING_SIZE),
        sub_uv_from_unit(clamp(h, 0.0, 1.0), MULTI_SCATTERING_SIZE),
    );
}

fn multi_scattering(r: f32, mu_sun: f32) -> vec3<f32> {
    return textureSampleLevel(multi_scattering_lut, lut_sampler, multi_scattering_uv(r, mu_sun), 0.0).rgb;
}

// Whether the pipeline knows fog and closed decks. Air without either is drawn by pipelines that
// leave their code out: in every step of a march its size alone slows each pixel.
override WEATHER: bool = true;

// Half the depth of the cloud layer, over which the light turns from that above to that below it.
const DECK_HALF_M: f32 = 120.0;
// Share of the light falling on a closed deck that leaves it downwards.
const DECK_TRANSMISSION: f32 = 0.32;
// Mean radiance around a point in the air under a deck as a share of the deck's: about half the
// directions are ground.
const DECK_AIR: f32 = 0.5;

// How much of the sky over radius `r` a closed cloud deck hides, 0 to 1 (D60).
fn deck_over(r: f32) -> f32 {
    let overcast = atmosphere_frame.cloud_wind.z;
    if !WEATHER || overcast <= 0.0 {
        return 0.0;
    }
    return overcast * (1.0 - smoothstep(-DECK_HALF_M, DECK_HALF_M, r - atmosphere_frame.cloud.x));
}

// The sine of a light's elevation on clouds, whose sides catch a light at the horizon.
fn cloud_slope(mu: f32) -> f32 {
    return 0.5 * (mu + sqrt(mu * mu + 0.02));
}

// Irradiance of the sky over the cloud layer per unit illuminance of a light of zenith cosine `mu`.
fn sky_over_deck(mu: f32) -> vec3<f32> {
    return 2.0 * PI * multi_scattering(atmosphere_frame.cloud.x, mu);
}

// Irradiance on the ground under a closed deck per unit illuminance of a light of zenith cosine
// `mu` over it.
fn deck_irradiance(mu: f32) -> vec3<f32> {
    let r = atmosphere_frame.cloud.x;
    let direct = transmittance_to_top(r, mu) * planet_shadow(r, mu) * cloud_slope(mu);
    return DECK_TRANSMISSION * (direct + sky_over_deck(mu));
}

// Radiance of the underside of a deck that gives the ground the irradiance `e`, seen at zenith
// cosine `c`: three times as bright overhead as at the horizon (the CIE overcast sky, Moon and
// Spencer 1942).
fn deck_radiance(e: vec3<f32>, c: f32) -> vec3<f32> {
    return e * (3.0 / (7.0 * PI) * (1.0 + 2.0 * max(c, 0.0)));
}

struct ScatteringResult {
    // In-scattered radiance per unit sun illuminance.
    luminance: vec3<f32>,
    transmittance: vec3<f32>,
    // Scattering integrated as if the in-scattered radiance were 1 (f_ms, equation 7).
    multi_scat_as_1: vec3<f32>,
};

// One march segment of length `dt` sampled at `p` (relative to the planet centre): the
// in-scattered radiance integrated analytically over the segment (equation 11 of the reference
// code), the same for a unit source (f_ms), and the segment's transmittance.
fn scatter_segment(
    p: vec3<f32>,
    dt: f32,
    sun: vec3<f32>,
    phase_r: f32,
    phase_m: f32,
    uniform_phase: bool,
    with_multi_scattering: bool,
) -> ScatteringResult {
    let r = length(p);
    let medium = sample_medium(r);
    let sample_transmittance = exp(-medium.extinction * dt);
    let mu_sun = dot(sun, p / r);
    let sun_transmittance = transmittance_to_top(r, mu_sun) * planet_shadow(r, mu_sun);
    var phase_scattering = medium.scattering / (4.0 * PI);
    if !uniform_phase {
        phase_scattering = medium.rayleigh * phase_r + medium.mie * phase_m;
    }
    var ms = vec3<f32>(0.0);
    if with_multi_scattering {
        ms = multi_scattering(r, mu_sun) * medium.scattering;
    }
    var s = sun_transmittance * phase_scattering + ms;
    if with_multi_scattering {
        let deck = deck_over(r);
        if deck > 0.0 {
            s = mix(s, DECK_AIR / PI * deck_irradiance(mu_sun) * medium.scattering, deck);
        }
    }
    let ext = max(medium.extinction, vec3<f32>(1.0e-12));
    var segment: ScatteringResult;
    segment.luminance = (s - s * sample_transmittance) / ext;
    segment.multi_scat_as_1 = (medium.scattering - medium.scattering * sample_transmittance) / ext;
    segment.transmittance = sample_transmittance;
    return segment;
}

// Single scattering along a ray plus the multiple scattering term (equations 1 to 11). `origin`
// is relative to the planet centre and inside the atmosphere. The march ends at the ground, the
// top or `t_limit`. Quadratic steps are dense near the origin, where a ray starting at the
// ground meets the thin Mie layer.
fn integrate_scattering(
    origin: vec3<f32>,
    dir: vec3<f32>,
    sun: vec3<f32>,
    t_limit: f32,
    steps: f32,
    quadratic: bool,
    uniform_phase: bool,
    with_multi_scattering: bool,
    with_ground: bool,
    ground_radius: f32,
) -> ScatteringResult {
    var result: ScatteringResult;
    result.luminance = vec3<f32>(0.0);
    result.transmittance = vec3<f32>(1.0);
    result.multi_scat_as_1 = vec3<f32>(0.0);

    let t_bottom = ray_sphere_nearest(origin, dir, ground_radius);
    var t_top = ray_sphere_nearest(origin, dir, top_radius());
    // An origin moved onto the top sphere has a near intersection at zero up to rounding; the
    // march always runs to the far one, where the ray leaves the atmosphere.
    if length(origin) >= top_radius() - ground_offset() {
        t_top = ray_sphere(origin, dir, top_radius()).y;
    }
    var t_max = 0.0;
    if t_bottom < 0.0 {
        if t_top < 0.0 {
            return result;
        }
        t_max = t_top;
    } else if t_top > 0.0 {
        t_max = min(t_top, t_bottom);
    } else {
        t_max = t_bottom;
    }
    let hits_ground = t_bottom > 0.0 && t_bottom <= t_max && t_bottom <= t_limit;
    // A march from outside the atmosphere that ends on a surface (the ground sphere or the
    // caller's limit) meets the densest air at its end (D44).
    let dense_end = !quadratic && (hits_ground || t_limit < t_max);
    t_max = min(t_max, t_limit);
    if t_max <= 0.0 {
        return result;
    }

    let cos_theta = dot(sun, dir);
    let phase_r = rayleigh_phase(cos_theta);
    let phase_m = mie_phase(cos_theta);

    var throughput = vec3<f32>(1.0);
    let n = max(steps, 1.0);
    let count = u32(n);
    // Every caller steps without the quadratic only from outside the atmosphere.
    let sample = select(SEGMENT_SAMPLE_OUTSIDE, SEGMENT_SAMPLE, quadratic);
    for (var i = 0u; i < count; i++) {
        var t0 = f32(i) / n;
        var t1 = f32(i + 1u) / n;
        if quadratic {
            t0 = t0 * t0;
            t1 = t1 * t1;
        } else if dense_end {
            t0 = 1.0 - (1.0 - t0) * (1.0 - t0);
            t1 = 1.0 - (1.0 - t1) * (1.0 - t1);
        }
        t0 *= t_max;
        t1 *= t_max;
        let dt = t1 - t0;
        let p = origin + (t0 + dt * sample) * dir;
        let segment = scatter_segment(p, dt, sun, phase_r, phase_m, uniform_phase, with_multi_scattering);
        result.luminance += throughput * segment.luminance;
        result.multi_scat_as_1 += throughput * segment.multi_scat_as_1;
        throughput *= segment.transmittance;
    }

    if with_ground && hits_ground {
        let p = origin + t_bottom * dir;
        let r = length(p);
        let up = p / r;
        let mu_sun = dot(sun, up);
        let sun_transmittance = transmittance_to_top(r, mu_sun) * planet_shadow(r, mu_sun);
        result.luminance += throughput * sun_transmittance * max(mu_sun, 0.0)
            * atmosphere.ground.rgb / PI;
    }
    result.transmittance = throughput;
    return result;
}

// Moves an origin outside the atmosphere to where the ray enters it. Returns the distance moved,
// or -1 when the ray misses the atmosphere.
fn distance_to_atmosphere(origin: vec3<f32>, dir: vec3<f32>) -> f32 {
    if length(origin) <= top_radius() {
        return 0.0;
    }
    let t = ray_sphere(origin, dir, top_radius());
    if t.y < 0.0 {
        return -1.0;
    }
    return max(t.x, 0.0);
}

// The sphere view rays end on: the radius the terrain never dips below (the cull pass's occluder,
// `View::camera.w`), so valleys under the mean radius keep their haze; the mean radius when
// none is given. The LUTs keep the mean radius as their ground.
fn view_ground_radius() -> f32 {
    let r = frame.camera.w;
    return select(bottom_radius(), r, r > 0.0 && r < bottom_radius());
}

// Origin on or above the view ground sphere, for view rays (the froxels and the per pixel march).
fn lift_above_view_ground(p: vec3<f32>) -> vec3<f32> {
    let r = length(p);
    let floor_r = view_ground_radius() + ground_offset();
    if r < floor_r {
        return p * (floor_r / max(r, 1.0e-6));
    }
    return p;
}

// Origin on or above the mean radius sphere, for the LUT parameterisations (sky view and
// transmittance), whose ground is the mean radius.
fn lift_above_ground(p: vec3<f32>) -> vec3<f32> {
    let r = length(p);
    let floor_r = bottom_radius() + ground_offset();
    if r < floor_r {
        return p * (floor_r / max(r, 1.0e-6));
    }
    return p;
}

// Sky view LUT parameterisation (section 5.3): longitude relative to the sun on x, latitude on y
// with resolution concentrated at the horizon.
fn sky_view_uv(intersects_ground: bool, view_zenith_cos: f32, light_view_cos: f32, view_height: f32) -> vec2<f32> {
    let v_horizon = sqrt_diff_sq(view_height, bottom_radius());
    let beta = acos(clamp(v_horizon / view_height, -1.0, 1.0));
    let zenith_horizon_angle = PI - beta;
    let view_zenith = acos(clamp(view_zenith_cos, -1.0, 1.0));
    var v = 0.0;
    if !intersects_ground {
        var coord = view_zenith / zenith_horizon_angle;
        coord = 1.0 - sqrt(max(1.0 - coord, 0.0));
        v = coord * 0.5;
    } else {
        let coord = (view_zenith - zenith_horizon_angle) / max(beta, 1.0e-6);
        v = sqrt(clamp(coord, 0.0, 1.0)) * 0.5 + 0.5;
    }
    let u = sqrt(clamp(-light_view_cos * 0.5 + 0.5, 0.0, 1.0));
    return vec2<f32>(
        sub_uv_from_unit(u, SKY_VIEW_SIZE.x),
        sub_uv_from_unit(clamp(v, 0.0, 1.0), SKY_VIEW_SIZE.y),
    );
}

// View direction (z up, sun in the xz plane at positive x) of a sky view texel.
fn sky_view_direction(uv: vec2<f32>, view_height: f32) -> vec3<f32> {
    let u = unit_from_sub_uv(uv.x, SKY_VIEW_SIZE.x);
    let v = unit_from_sub_uv(uv.y, SKY_VIEW_SIZE.y);
    let v_horizon = sqrt_diff_sq(view_height, bottom_radius());
    let beta = acos(clamp(v_horizon / view_height, -1.0, 1.0));
    let zenith_horizon_angle = PI - beta;
    var view_zenith = 0.0;
    if v < 0.5 {
        var coord = 1.0 - 2.0 * v;
        coord = 1.0 - coord * coord;
        view_zenith = zenith_horizon_angle * coord;
    } else {
        var coord = v * 2.0 - 1.0;
        coord = coord * coord;
        view_zenith = zenith_horizon_angle + beta * coord;
    }
    let light_view_cos = 1.0 - 2.0 * u * u;
    let sin_zenith = sin(view_zenith);
    return vec3<f32>(
        sin_zenith * light_view_cos,
        sin_zenith * sqrt(max(1.0 - light_view_cos * light_view_cos, 0.0)),
        cos(view_zenith),
    );
}

// Camera relative point on the view ray through a normalised device coordinate.
fn unproject(ndc: vec2<f32>, depth: f32) -> vec3<f32> {
    let p = frame.inv_view_proj * vec4<f32>(ndc, depth, 1.0);
    return p.xyz / p.w;
}

// Aerial perspective slices are quadratic in distance: slice coordinate w maps to w^2 * range.
fn aerial_slice_distance(w: f32) -> f32 {
    return w * w * atmosphere.radii.w;
}

@compute @workgroup_size(8, 8, 1)
fn transmittance(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u32(TRANSMITTANCE_SIZE.x) || id.y >= u32(TRANSMITTANCE_SIZE.y) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) / TRANSMITTANCE_SIZE;
    let r_mu = transmittance_r_mu(uv);
    let r = r_mu.x;
    let mu = r_mu.y;
    let t_max = max(0.0, -r * mu + sqrt(max((top_radius() - r) * (top_radius() + r) + r * r * mu * mu, 0.0)));
    let dir = vec3<f32>(sqrt(max(1.0 - mu * mu, 0.0)), 0.0, mu);
    let origin = vec3<f32>(0.0, 0.0, r);
    var depth = vec3<f32>(0.0);
    let n = f32(TRANSMITTANCE_STEPS);
    for (var i = 0u; i < TRANSMITTANCE_STEPS; i++) {
        let s = (f32(i) + 0.5) / n;
        let t = s * s * t_max;
        let dt = 2.0 * s * t_max / n;
        let p = origin + t * dir;
        depth += sample_medium(length(p)).extinction * dt;
    }
    textureStore(transmittance_out, id.xy, vec4<f32>(exp(-depth), 1.0));
}

const MS_DIRECTIONS: u32 = 64u;
var<workgroup> shared_luminance: array<vec3<f32>, 64>;
var<workgroup> shared_multi_scat: array<vec3<f32>, 64>;
var<workgroup> shared_irradiance: array<vec3<f32>, 64>;

// One workgroup per texel and one invocation per direction of an 8 x 8 uniform sphere grid
// (section 5.5). Also writes the sky irradiance on a horizontal surface per unit sun illuminance,
// the cosine weighted single scattering over the upper hemisphere scaled by the same geometric
// series as the multiple scattering (an approximation used for the sky ambient).
@compute @workgroup_size(1, 1, 64)
fn multiple_scattering(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) index: u32) {
    let uv = (vec2<f32>(id.xy) + 0.5) / MULTI_SCATTERING_SIZE;
    let x = unit_from_sub_uv(uv.x, MULTI_SCATTERING_SIZE);
    let y = unit_from_sub_uv(uv.y, MULTI_SCATTERING_SIZE);
    let mu_sun = clamp(x * 2.0 - 1.0, -1.0, 1.0);
    let offset = ground_offset();
    let r = bottom_radius() + offset + clamp(y, 0.0, 1.0) * (top_radius() - bottom_radius() - 2.0 * offset);
    let origin = vec3<f32>(0.0, 0.0, r);
    let sun = vec3<f32>(0.0, sqrt(max(1.0 - mu_sun * mu_sun, 0.0)), mu_sun);

    let i = f32(index / 8u) + 0.5;
    let j = f32(index % 8u) + 0.5;
    let theta = 2.0 * PI * i / 8.0;
    let cos_phi = 1.0 - 2.0 * j / 8.0;
    let sin_phi = sqrt(max(1.0 - cos_phi * cos_phi, 0.0));
    let dir = vec3<f32>(cos(theta) * sin_phi, sin(theta) * sin_phi, cos_phi);

    let result = integrate_scattering(origin, dir, sun, 1.0e30, MULTI_SCATTERING_STEPS, true, true, false, true, bottom_radius());
    let weight = 4.0 * PI / f32(MS_DIRECTIONS);
    shared_luminance[index] = result.luminance * weight;
    shared_multi_scat[index] = result.multi_scat_as_1 * weight;
    shared_irradiance[index] = result.luminance * max(cos_phi, 0.0) * weight;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if index < stride {
            shared_luminance[index] += shared_luminance[index + stride];
            shared_multi_scat[index] += shared_multi_scat[index + stride];
            shared_irradiance[index] += shared_irradiance[index + stride];
        }
        workgroupBarrier();
    }
    if index == 0u {
        let isotropic = 1.0 / (4.0 * PI);
        let f_ms = shared_multi_scat[0] * isotropic;
        let series = 1.0 / (vec3<f32>(1.0) - min(f_ms, vec3<f32>(0.99)));
        let psi_ms = shared_luminance[0] * isotropic * series;
        textureStore(multi_scattering_out, id.xy, vec4<f32>(psi_ms, 1.0));
        textureStore(irradiance_out, id.xy, vec4<f32>(shared_irradiance[0] * series, 1.0));
    }
}

// One sky view texel for the light towards `light` (the sun, or the second light of D43).
fn sky_view_texel(id: vec2<u32>, light: vec3<f32>) {
    if id.x >= u32(SKY_VIEW_SIZE.x) || id.y >= u32(SKY_VIEW_SIZE.y) {
        return;
    }
    let camera = lift_above_ground(frame.camera.xyz);
    let view_height = length(camera);
    let up = camera / view_height;
    let mu_sun = dot(up, light);
    let sun = vec3<f32>(sqrt(max(1.0 - mu_sun * mu_sun, 0.0)), 0.0, mu_sun);
    let uv = (vec2<f32>(id) + 0.5) / SKY_VIEW_SIZE;
    let dir = sky_view_direction(uv, view_height);
    var origin = vec3<f32>(0.0, 0.0, view_height);
    let entry = distance_to_atmosphere(origin, dir);
    if entry < 0.0 {
        textureStore(sky_view_out, id, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    origin += entry * dir;
    var length_m = ray_sphere(origin, dir, top_radius()).y;
    let t_ground = ray_sphere_nearest(origin, dir, bottom_radius());
    if t_ground > 0.0 {
        length_m = min(length_m, t_ground);
    }
    let steps = mix(SKY_VIEW_MIN_STEPS, SKY_VIEW_MAX_STEPS, clamp(length_m / atmosphere.radii.w, 0.0, 1.0));
    // From outside the atmosphere the densest air is mid ray, so the steps are uniform.
    let result = integrate_scattering(origin, dir, sun, 1.0e30, floor(steps), entry == 0.0, false, true, false, bottom_radius());
    var luminance = result.luminance;
    let deck = deck_over(view_height);
    if deck > 0.0 && t_ground <= 0.0 {
        luminance = mix(luminance, deck_radiance(deck_irradiance(mu_sun), dir.z), deck);
    }
    textureStore(sky_view_out, id, vec4<f32>(luminance, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn sky_view(@builtin(global_invocation_id) id: vec3<u32>) {
    sky_view_texel(id.xy, frame.sun_direction.xyz);
}

// The sky view LUT of the second light (D43), written into its own texture by the same code.
@compute @workgroup_size(8, 8, 1)
fn sky_view_second(@builtin(global_invocation_id) id: vec3<u32>) {
    sky_view_texel(id.xy, atmosphere_frame.second_light.xyz);
}

// Whether the froxels are seen from outside the atmosphere, where each column covers its own
// segment (D44). `camera` is lifted above the view ground.
fn froxels_from_outside(camera: vec3<f32>) -> bool {
    return length(camera) >= top_radius();
}

// From outside the atmosphere a froxel column covers its own segment (D44): from where its ray
// enters the atmosphere to where it meets the mean radius sphere (the sea, and the ground the
// slices crowd towards) or, missing it, to its closest point to the planet centre. The hit and
// the closest point meet at the silhouette, so the segment is continuous across it and
// neighbouring columns agree. x: distance from the camera to the entry. y: the segment's length,
// 0 for a ray that misses the atmosphere.
fn froxel_segment(camera: vec3<f32>, dir: vec3<f32>) -> vec2<f32> {
    let shell = ray_sphere(camera, dir, top_radius());
    if shell.y <= 0.0 {
        return vec2<f32>(0.0);
    }
    let entry = max(shell.x, 0.0);
    let ground = ray_sphere(camera, dir, bottom_radius());
    var end = min(-dot(camera, dir), shell.y);
    if ground.x > 0.0 {
        end = ground.x;
    }
    return vec2<f32>(entry, max(end - entry, 0.0));
}

// Fraction of the segment at slice coordinate `w` in [0, 1] from outside the atmosphere,
// quadratic towards the segment's end, where a ray from above meets the dense air and the
// terrain lies: with 32 slices on a 60 km segment the last is 60 m long and the first 3.9 km, so
// the slices resolve the 0.7 km Mie scale height under a mountain as well as at the sea, which
// reads the last slice exactly.
fn froxel_outside_fraction(w: f32) -> f32 {
    let from_end = 1.0 - w;
    return 1.0 - from_end * from_end;
}

// The inverse of `froxel_outside_fraction`.
fn froxel_outside_w(fraction: f32) -> f32 {
    return 1.0 - sqrt(max(1.0 - fraction, 0.0));
}

// A column seen from outside the atmosphere: slice z holds the in-scattering up to
// `froxel_outside_fraction(z / (AERIAL_SIZE - 1))` of the column's segment divided by the
// opacity `1 - transmittance` of that path per channel, and the mean opacity; the first slice is
// the entry and the last the segment's end (`froxel_segment`). The lookup multiplies the ratio
// back by the opacity of the pixel's own path: near the silhouette the in-scattering climbs
// steeply with the path's length, which the opacity carries and the bilinear lookup between
// columns did not follow, while the ratio (about the mean source radiance) stays smooth.
fn aerial_column_outside(id: vec2<u32>, camera: vec3<f32>, dir: vec3<f32>, light: vec3<f32>) {
    let size = u32(AERIAL_SIZE);
    let segment = froxel_segment(camera, dir);
    let origin = camera + segment.x * dir;
    let cos_theta = dot(light, dir);
    let phase_r = rayleigh_phase(cos_theta);
    let phase_m = mie_phase(cos_theta);
    var luminance = vec3<f32>(0.0);
    var throughput = vec3<f32>(1.0);
    var t = 0.0;
    textureStore(aerial_out, vec3<u32>(id, 0u), vec4<f32>(0.0));
    for (var z = 1u; z < size; z++) {
        let t_slice = segment.y * froxel_outside_fraction(f32(z) / (AERIAL_SIZE - 1.0));
        let dt = (t_slice - t) / f32(AERIAL_SUBSTEPS);
        if dt > 0.0 {
            for (var k = 0u; k < AERIAL_SUBSTEPS; k++) {
                let p = origin + (t + (f32(k) + SEGMENT_SAMPLE_OUTSIDE) * dt) * dir;
                let s = scatter_segment(p, dt, light, phase_r, phase_m, false, true);
                luminance += throughput * s.luminance;
                throughput *= s.transmittance;
            }
        }
        t = t_slice;
        let opacity = vec3<f32>(1.0) - throughput;
        let mean_opacity = dot(opacity, vec3<f32>(1.0 / 3.0));
        textureStore(aerial_out, vec3<u32>(id, z), vec4<f32>(luminance / max(opacity, vec3<f32>(1.0e-6)), mean_opacity));
    }
}

// One froxel column for the light towards `light`. From inside the atmosphere slice w covers
// distance w^2 * range from the camera; from outside, `aerial_column_outside`.
fn aerial_column(id: vec2<u32>, light: vec3<f32>) {
    let size = u32(AERIAL_SIZE);
    if id.x >= size || id.y >= size {
        return;
    }
    let camera = lift_above_view_ground(frame.camera.xyz);
    let uv = (vec2<f32>(id) + 0.5) / AERIAL_SIZE;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let dir = normalize(unproject(ndc, 1.0));
    if froxels_from_outside(camera) {
        aerial_column_outside(id, camera, dir, light);
        return;
    }
    let entry = distance_to_atmosphere(camera, dir);
    if entry < 0.0 {
        for (var z = 0u; z < size; z++) {
            textureStore(aerial_out, vec3<u32>(id, z), vec4<f32>(0.0));
        }
        return;
    }
    let origin = camera + entry * dir;
    let sun = light;
    var t_end = ray_sphere(origin, dir, top_radius()).y;
    let t_ground = ray_sphere_nearest(origin, dir, view_ground_radius());
    if t_ground > 0.0 {
        t_end = min(t_end, t_ground);
    }
    t_end = max(t_end, 0.0);
    let cos_theta = dot(sun, dir);
    let phase_r = rayleigh_phase(cos_theta);
    let phase_m = mie_phase(cos_theta);
    var luminance = vec3<f32>(0.0);
    var throughput = vec3<f32>(1.0);
    var t = 0.0;
    for (var z = 0u; z < size; z++) {
        let t_slice = min(aerial_slice_distance((f32(z) + 0.5) / AERIAL_SIZE), t_end);
        let dt = (t_slice - t) / f32(AERIAL_SUBSTEPS);
        if dt > 0.0 {
            for (var k = 0u; k < AERIAL_SUBSTEPS; k++) {
                let p = origin + (t + (f32(k) + SEGMENT_SAMPLE) * dt) * dir;
                let segment = scatter_segment(p, dt, sun, phase_r, phase_m, false, true);
                luminance += throughput * segment.luminance;
                throughput *= segment.transmittance;
            }
            t = t_slice;
        }
        let mean_transmittance = dot(throughput, vec3<f32>(1.0 / 3.0));
        textureStore(aerial_out, vec3<u32>(id, z), vec4<f32>(luminance, 1.0 - mean_transmittance));
    }
}

// Froxels over the view frustum (section 5.4): x and y follow the screen (y down), slices along
// each pixel's ray (`aerial_column`). rgb: in-scattered radiance per unit sun illuminance. a:
// 1 - mean transmittance. One invocation marches a whole column and writes each slice as it
// passes it (as Bevy's aerial view LUT does), so the column costs 32 slices of steps rather than
// the sum of 32 separate marches. From inside, slices beyond the ground keep the value at the
// ground, as the reference moves such froxels onto it.
@compute @workgroup_size(8, 8, 1)
fn aerial_perspective(@builtin(global_invocation_id) id: vec3<u32>) {
    aerial_column(id.xy, frame.sun_direction.xyz);
}

// The froxels of the second light (D43), written into its own texture by the same code.
@compute @workgroup_size(8, 8, 1)
fn aerial_perspective_second(@builtin(global_invocation_id) id: vec3<u32>) {
    aerial_column(id.xy, atmosphere_frame.second_light.xyz);
}

// ---------------------------------------------------------------------------------------------
// Lookups for the lighting module (lighting.wgsl, water.wgsl). The LUTs of the sun's set are
// bound in the lighting's group 2 and passed in; the second light's set is group 0 bindings 7
// and 8. With `AtmosphereFrame::second_light.w` at 0 every lookup is the sun's alone, computed as
// before the pair existed.
// ---------------------------------------------------------------------------------------------

// The weight of the second light's LUT set (D43).
fn second_light_weight() -> f32 {
    return atmosphere_frame.second_light.w;
}

// Sky radiance per unit illuminance of the light towards `light` along `dir`, from the sky view
// LUT `lut` built for that light; `camera` is inside the atmosphere (lifted to the mean radius).
fn sky_view_lookup(lut: texture_2d<f32>, camera: vec3<f32>, dir: vec3<f32>, light: vec3<f32>, hits_ground: bool) -> vec3<f32> {
    let view_height = length(camera);
    let up = camera / view_height;
    let view_zenith_cos = dot(dir, up);
    let sun_zenith_cos = dot(light, up);
    let side_sun = light - up * sun_zenith_cos;
    let side_view = dir - up * view_zenith_cos;
    let ls = length(side_sun);
    let lv = length(side_view);
    // With the light or the view at the zenith every azimuth is the same texel row.
    var light_view_cos = 1.0;
    if ls > 1.0e-5 && lv > 1.0e-5 {
        light_view_cos = dot(side_sun, side_view) / (ls * lv);
    }
    let uv = sky_view_uv(hits_ground, view_zenith_cos, light_view_cos, view_height);
    return textureSampleLevel(lut, lut_sampler, uv, 0.0).rgb;
}

// Sky radiance along `dir` with the lights' illuminance applied: the sun's sky view LUT `lut`
// plus the second light's times `second_light_weight` (D43, additive). The lighting's sharp sky
// reflection.
fn sky_view_lights(lut: texture_2d<f32>, camera: vec3<f32>, dir: vec3<f32>, hits_ground: bool) -> vec3<f32> {
    let sun = sky_view_lookup(lut, camera, dir, frame.sun_direction.xyz, hits_ground) * frame.sun_illuminance.rgb;
    let blend = second_light_weight();
    if blend <= 0.0 {
        return sun;
    }
    let second = sky_view_lookup(sky_view_lut_second, camera, dir, atmosphere_frame.second_light.xyz, hits_ground);
    return sun + second * atmosphere_frame.second_illuminance.rgb * blend;
}

// In-scattering and transmittance along a view ray from `origin` (inside the atmosphere) for
// `t_limit` metres, the lights' illuminance applied to the luminance: the sun's march plus the
// second light's times `second_light_weight` (D43, additive). The arguments are those of
// `integrate_scattering`. The lighting's march of the air path (`march_view_lights`) and of the
// sky (`sky_air`). With the weight at 0 this is the sun's `integrate_scattering` alone, bit for
// bit; above 0 both lights share one march (`integrate_scattering_pair`), so the second light
// costs its lookups and not a second march of the medium.
fn integrate_scattering_lights(origin: vec3<f32>, dir: vec3<f32>, t_limit: f32, steps: f32, quadratic: bool, ground_radius: f32) -> ScatteringResult {
    let blend = second_light_weight();
    if blend <= 0.0 {
        var result = integrate_scattering(origin, dir, frame.sun_direction.xyz, t_limit, steps, quadratic, false, true, false, ground_radius);
        result.luminance *= frame.sun_illuminance.rgb;
        return result;
    }
    let pair = integrate_scattering_pair(origin, dir, atmosphere_frame.second_light.xyz, t_limit, steps, quadratic, ground_radius);
    var result: ScatteringResult;
    result.luminance = pair.sun * frame.sun_illuminance.rgb + pair.second * atmosphere_frame.second_illuminance.rgb * blend;
    result.transmittance = pair.transmittance;
    result.multi_scat_as_1 = vec3<f32>(0.0);
    return result;
}

// The in-scattering per unit illuminance of the sun and of `second` along one march.
struct ScatteringPair {
    sun: vec3<f32>,
    second: vec3<f32>,
    transmittance: vec3<f32>,
};

// `integrate_scattering` for the sun and the light towards `second` at once (non uniform phase,
// multiple scattering, no ground term): the steps, the medium and its transmittance depend only
// on the ray, so they are sampled once and each light adds its phase, its transmittance to the
// top and its multiple scattering (M4.7: the second march of the moonlit night measured 1.1 ms
// at 1,500 km in M4). Each light's sum is the expression `integrate_scattering` accumulates.
fn integrate_scattering_pair(
    origin: vec3<f32>,
    dir: vec3<f32>,
    second: vec3<f32>,
    t_limit: f32,
    steps: f32,
    quadratic: bool,
    ground_radius: f32,
) -> ScatteringPair {
    var result: ScatteringPair;
    result.sun = vec3<f32>(0.0);
    result.second = vec3<f32>(0.0);
    result.transmittance = vec3<f32>(1.0);

    let t_bottom = ray_sphere_nearest(origin, dir, ground_radius);
    var t_top = ray_sphere_nearest(origin, dir, top_radius());
    if length(origin) >= top_radius() - ground_offset() {
        t_top = ray_sphere(origin, dir, top_radius()).y;
    }
    var t_max = 0.0;
    if t_bottom < 0.0 {
        if t_top < 0.0 {
            return result;
        }
        t_max = t_top;
    } else if t_top > 0.0 {
        t_max = min(t_top, t_bottom);
    } else {
        t_max = t_bottom;
    }
    let hits_ground = t_bottom > 0.0 && t_bottom <= t_max && t_bottom <= t_limit;
    let dense_end = !quadratic && (hits_ground || t_limit < t_max);
    t_max = min(t_max, t_limit);
    if t_max <= 0.0 {
        return result;
    }

    let sun = frame.sun_direction.xyz;
    let cos_sun = dot(sun, dir);
    let phase_r_sun = rayleigh_phase(cos_sun);
    let phase_m_sun = mie_phase(cos_sun);
    let cos_second = dot(second, dir);
    let phase_r_second = rayleigh_phase(cos_second);
    let phase_m_second = mie_phase(cos_second);

    var throughput = vec3<f32>(1.0);
    let n = max(steps, 1.0);
    let count = u32(n);
    let sample = select(SEGMENT_SAMPLE_OUTSIDE, SEGMENT_SAMPLE, quadratic);
    for (var i = 0u; i < count; i++) {
        var t0 = f32(i) / n;
        var t1 = f32(i + 1u) / n;
        if quadratic {
            t0 = t0 * t0;
            t1 = t1 * t1;
        } else if dense_end {
            t0 = 1.0 - (1.0 - t0) * (1.0 - t0);
            t1 = 1.0 - (1.0 - t1) * (1.0 - t1);
        }
        t0 *= t_max;
        t1 *= t_max;
        let dt = t1 - t0;
        let p = origin + (t0 + dt * sample) * dir;
        let r = length(p);
        let up = p / r;
        let medium = sample_medium(r);
        let sample_transmittance = exp(-medium.extinction * dt);
        let ext = max(medium.extinction, vec3<f32>(1.0e-12));
        let mu_sun = dot(sun, up);
        var s_sun = transmittance_to_top(r, mu_sun) * planet_shadow(r, mu_sun)
            * (medium.rayleigh * phase_r_sun + medium.mie * phase_m_sun)
            + multi_scattering(r, mu_sun) * medium.scattering;
        let mu_second = dot(second, up);
        var s_second = transmittance_to_top(r, mu_second) * planet_shadow(r, mu_second)
            * (medium.rayleigh * phase_r_second + medium.mie * phase_m_second)
            + multi_scattering(r, mu_second) * medium.scattering;
        let deck = deck_over(r);
        if deck > 0.0 {
            s_sun = mix(s_sun, DECK_AIR / PI * deck_irradiance(mu_sun) * medium.scattering, deck);
            s_second = mix(s_second, DECK_AIR / PI * deck_irradiance(mu_second) * medium.scattering, deck);
        }
        result.sun += throughput * ((s_sun - s_sun * sample_transmittance) / ext);
        result.second += throughput * ((s_second - s_second * sample_transmittance) / ext);
        throughput *= sample_transmittance;
    }
    result.transmittance = throughput;
    return result;
}

// The band, in froxels inside the silhouette of the mean radius sphere, over which the froxels
// seen from outside the atmosphere hand over to the per pixel march (D44): from START to END
// froxels while the planet's angular radius is under SMALL_DISC_RAD, narrowing to START_WIDE to
// END_WIDE by WIDE_DISC_RAD. Against a 256 step march the froxels err, by distance from the
// silhouette in froxels (0 to 0.5, 0.5 to 1, 1 to 1.5, 1.5 to 2, beyond): at 1,500 km over the
// 600 km planet (a 16.6 degree disc) by up to 42, 6.7, 1.3, 0.4 and 0.2 %, at 300 km (41.8
// degrees) by 17, 0.7, 0.4, 0.4 and 0.3 %. The grazing path's in-scattering climbs faster than
// the lookup between columns follows, more so on a small disc. The march costs about 4 ns a pixel
// at 1080p on the M1, and on a large disc a froxel inside the silhouette is a wide strip of the
// screen, so the band narrows there: from 300 km straight down the wide band would march 360,000
// pixels (1.45 ms), the narrow one 140,000 (0.6 ms).
const FROXEL_BAND_START: f32 = 1.0;
const FROXEL_BAND_END: f32 = 2.0;
const FROXEL_BAND_START_WIDE: f32 = 0.25;
const FROXEL_BAND_END_WIDE: f32 = 0.75;
const FROXEL_BAND_SMALL_DISC_RAD: f32 = 0.349;
const FROXEL_BAND_WIDE_DISC_RAD: f32 = 0.698;

// The quintic smoother step, flat to the second derivative at both ends.
fn smootherstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

struct AerialFroxel {
    // rgb: in-scattered radiance between the camera and the surface with the lights' illuminance
    // applied (the sun's froxels plus the second light's by its weight, D43). a: 1 - the mean
    // transmittance stored in the froxels.
    value: vec4<f32>,
    // The transmittance between the camera and the surface per channel: the froxels' grey
    // `1 - value.a` from inside the atmosphere; from outside the transmittance LUT's value from
    // the surface up to the top along the view ray, which is the whole path (the froxels' grey
    // mean left green 1.2 % dark through the full column).
    transmittance: vec3<f32>,
    // The share of the per pixel march, 1 - the froxels' share.
    march_weight: f32,
};

// The froxels' aerial perspective for a surface `distance` metres from the camera along `dir`,
// through screen coordinate `uv`, and the share the per pixel march takes instead. `lut` is the
// sun's froxel volume; `lut_weight` the caller's share for the LUTs as a whole (the crossfade
// to the march for a small planet on screen). From inside the atmosphere the slices are quadratic
// from the camera over the range and the march takes over beyond it; from outside they crowd
// towards the end of each column's segment (`froxel_segment`) and the march takes the band at the
// silhouette (D44). The caller composes `colour * transmittance + value.rgb` with the march by
// `march_weight`.
fn aerial_froxel(lut: texture_3d<f32>, uv: vec2<f32>, dir: vec3<f32>, distance: f32, lut_weight: f32) -> AerialFroxel {
    let camera = lift_above_view_ground(frame.camera.xyz);
    var out: AerialFroxel;
    out.value = vec4<f32>(0.0);
    var froxel_weight = lut_weight;
    var w_lookup = 0.0;
    var fade = 1.0;
    let outside = froxels_from_outside(camera);
    if !outside {
        let range = atmosphere.radii.w;
        let along = distance - max(distance_to_atmosphere(camera, dir), 0.0);
        froxel_weight *= 1.0 - smoothstep(0.9 * range, range, along);
        let w = sqrt(max(along, 0.0) / range);
        let slice = w * AERIAL_SIZE;
        w_lookup = w;
        // The first half slice fades in from its start, as in the reference implementation.
        if slice < 0.5 {
            fade = clamp(slice * 2.0, 0.0, 1.0);
            w_lookup = 0.5 / AERIAL_SIZE;
        }
    } else {
        let camera_r = length(camera);
        let segment = froxel_segment(camera, dir);
        let along = distance - segment.x;
        let ground_rad = asin(min(bottom_radius() / camera_r, 1.0));
        let from_centre = acos(clamp(-dot(dir, camera / camera_r), -1.0, 1.0));
        let margin = (ground_rad - from_centre) / max(frame.params.w, 1.0e-4);
        let wide = smoothstep(FROXEL_BAND_SMALL_DISC_RAD, FROXEL_BAND_WIDE_DISC_RAD, ground_rad);
        let band_start = mix(FROXEL_BAND_START, FROXEL_BAND_START_WIDE, wide);
        let band_end = mix(FROXEL_BAND_END, FROXEL_BAND_END_WIDE, wide);
        froxel_weight *= smootherstep(band_start, band_end, margin);
        // Ground below the mean radius reads the segment's end.
        let fraction = clamp(along / max(segment.y, 1.0e-6), 0.0, 1.0);
        w_lookup = (froxel_outside_w(fraction) * (AERIAL_SIZE - 1.0) + 0.5) / AERIAL_SIZE;
    }
    out.march_weight = 1.0 - froxel_weight;
    // The sample and the illuminance stay in the order the lighting multiplied them before the
    // pair existed, so the sun's lookup alone is unchanged.
    var sun = vec4<f32>(0.0);
    var second = vec4<f32>(0.0);
    let blend = second_light_weight();
    if froxel_weight > 0.0 {
        sun = textureSampleLevel(lut, lut_sampler, vec3<f32>(uv, w_lookup), 0.0) * fade;
        if blend > 0.0 {
            second = textureSampleLevel(aerial_lut_second, lut_sampler, vec3<f32>(uv, w_lookup), 0.0) * fade;
        }
    }
    out.transmittance = vec3<f32>(1.0 - sun.a);
    if outside && froxel_weight > 0.0 {
        let p = camera + distance * dir;
        let r = length(p);
        out.transmittance = transmittance_to_top(r, -dot(dir, p) / r);
        // From outside the froxels hold in-scattering over opacity (`aerial_column_outside`).
        let opacity = vec3<f32>(1.0) - out.transmittance;
        sun = vec4<f32>(sun.rgb * opacity, sun.a);
        second = vec4<f32>(second.rgb * opacity, second.a);
    }
    var rgb = sun.rgb * frame.sun_illuminance.rgb;
    if blend > 0.0 {
        rgb += second.rgb * atmosphere_frame.second_illuminance.rgb * blend;
    }
    out.value = vec4<f32>(rgb, sun.a);
    return out;
}


// ---------------------------------------------------------------------------------------------
// The sky SH (D39). Nine real L2 spherical harmonic coefficients of the sky's irradiance, in
// body fixed axes, in the order (l, m) = (0, 0), (1, -1), (1, 0), (1, 1), (2, -2), (2, -1),
// (2, 0), (2, 1), (2, 2) with the basis of `sh_basis` (Sloan's "Stupid Spherical Harmonics
// Tricks" constants). The coefficients already carry the clamped cosine convolution
// (Ramamoorthi and Hanrahan 2001: pi, 2 pi / 3, pi / 4 per band), so `sh_irradiance(c, n)` is the
// irradiance from the sky on a surface facing `n`, in the renderer's units (the sun's
// illuminance above the atmosphere is 1) with the lights' illuminance applied (the sun's set
// plus the second light's by its weight, D43). The sky is the sky view LUT at the camera over the
// whole sphere: below the horizon it holds the air between the camera and the ground, not the
// ground's reflection, which the lighting adds as its bounce term. The lighting reads the shape
// `sh_irradiance(c, n) / sh_irradiance(c, up)` against the irradiance LUT at the pixel. The
// camera's sky stands for the sky over the terrain only while the camera is low, so the lighting
// blends the shape into the hemisphere weighting a few kilometres up (`sky_shapes`, D39); the
// coefficients here are the camera's sky at every height.
// ---------------------------------------------------------------------------------------------

// The SH pass's group 1, clear of every other group 1 binding of the module: the sun's sky view
// LUT, the result, and one row of partial sums per LUT row.
@group(1) @binding(20) var sky_view_in: texture_2d<f32>;
@group(1) @binding(21) var<storage, read_write> sky_sh_out: SkySh;
@group(1) @binding(22) var<storage, read_write> sky_sh_rows: array<vec4<f32>>;

// Threads per LUT row in `project_sky_sh_rows`; each sums every 64th texel of its row.
const SH_ROW_THREADS: u32 = 64u;

// Nine RGB coefficients, as named members so every access is static.
struct ShRgb {
    c0: vec3<f32>,
    c1: vec3<f32>,
    c2: vec3<f32>,
    c3: vec3<f32>,
    c4: vec3<f32>,
    c5: vec3<f32>,
    c6: vec3<f32>,
    c7: vec3<f32>,
    c8: vec3<f32>,
};

// The row's reduction. Its pipeline skips wgpu's zero initialisation of workgroup memory: every
// thread writes its slot before any reads, and the initialisation of these 9 KB cost about 20
// times the projection itself on the M1.
var<workgroup> sh_row: array<ShRgb, 64>;

// The nine basis functions at unit direction `d`.
fn sh_basis(d: vec3<f32>) -> array<f32, 9> {
    return array<f32, 9>(
        0.282095,
        0.488603 * d.y,
        0.488603 * d.z,
        0.488603 * d.x,
        1.092548 * d.x * d.y,
        1.092548 * d.y * d.z,
        0.315392 * (3.0 * d.z * d.z - 1.0),
        1.092548 * d.x * d.z,
        0.546274 * (d.x * d.x - d.y * d.y),
    );
}

// Irradiance on a surface facing unit `n` from the SH coefficients `c` (see above).
fn sh_irradiance(c: array<vec4<f32>, 9>, n: vec3<f32>) -> vec3<f32> {
    let y = sh_basis(n);
    return c[0].rgb * y[0] + c[1].rgb * y[1] + c[2].rgb * y[2] + c[3].rgb * y[3] + c[4].rgb * y[4]
        + c[5].rgb * y[5] + c[6].rgb * y[6] + c[7].rgb * y[7] + c[8].rgb * y[8];
}

// The view zenith angle at sky view coordinate `v` in [0, 1] (`sky_view_direction`'s mapping),
// with the zenith angle of the horizon and the angle `beta` below it to the nadir.
fn sky_view_zenith(v: f32, zenith_horizon_angle: f32, beta: f32) -> f32 {
    if v < 0.5 {
        let coord = 1.0 - 2.0 * v;
        return zenith_horizon_angle * (1.0 - coord * coord);
    }
    let coord = v * 2.0 - 1.0;
    return zenith_horizon_angle + beta * coord * coord;
}

// The LUT's local frame in body fixed axes: z up at the camera, x towards the light's azimuth.
fn sky_view_frame(up: vec3<f32>, light: vec3<f32>) -> mat3x3<f32> {
    var side = light - up * dot(light, up);
    if length(side) < 1.0e-5 {
        // The light at the zenith or the nadir: every azimuth is the same.
        side = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(up.x) > 0.9);
        side -= up * dot(side, up);
    }
    let x = normalize(side);
    return mat3x3<f32>(x, cross(up, x), up);
}

// `acc` plus `weighted` times the basis at the cell's direction (`local` in the LUT's frame,
// carried to body fixed axes by `axes`) and at its mirror image across the light's vertical
// plane: the LUT covers azimuths 0 to pi and the sky is symmetric about that plane.
fn sh_add(acc: ShRgb, weighted: vec3<f32>, local: vec3<f32>, axes: mat3x3<f32>) -> ShRgb {
    let a = sh_basis(axes * local);
    let b = sh_basis(axes * vec3<f32>(local.x, -local.y, local.z));
    var r = acc;
    r.c0 += weighted * (a[0] + b[0]);
    r.c1 += weighted * (a[1] + b[1]);
    r.c2 += weighted * (a[2] + b[2]);
    r.c3 += weighted * (a[3] + b[3]);
    r.c4 += weighted * (a[4] + b[4]);
    r.c5 += weighted * (a[5] + b[5]);
    r.c6 += weighted * (a[6] + b[6]);
    r.c7 += weighted * (a[7] + b[7]);
    r.c8 += weighted * (a[8] + b[8]);
    return r;
}

fn sh_sum(x: ShRgb, y: ShRgb) -> ShRgb {
    return ShRgb(x.c0 + y.c0, x.c1 + y.c1, x.c2 + y.c2, x.c3 + y.c3, x.c4 + y.c4, x.c5 + y.c5, x.c6 + y.c6, x.c7 + y.c7, x.c8 + y.c8);
}

// First dispatch: one workgroup per sky view row sums its texels' contributions into
// `sky_sh_rows`. Each texel stands for its cell of the LUT's mapping, whose solid angle is exact
// (the azimuth from `1 - 2 u^2`, the zenith from `sky_view_zenith`), with the LUT's radiance at
// the cell's centre.
@compute @workgroup_size(64, 1, 1)
fn project_sky_sh_rows(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) index: u32) {
    let j = group.x;
    let camera = lift_above_ground(frame.camera.xyz);
    let view_height = length(camera);
    let up = camera / view_height;
    let blend = second_light_weight();
    let sun_axes = sky_view_frame(up, frame.sun_direction.xyz);
    let second_axes = sky_view_frame(up, atmosphere_frame.second_light.xyz);
    let sun_scale = frame.sun_illuminance.rgb;
    let second_scale = atmosphere_frame.second_illuminance.rgb * blend;
    let beta = acos(clamp(sqrt_diff_sq(view_height, bottom_radius()) / view_height, -1.0, 1.0));
    let zenith_horizon_angle = PI - beta;
    let w = SKY_VIEW_SIZE.x - 1.0;
    let h = SKY_VIEW_SIZE.y - 1.0;
    let v = f32(j) / h;
    let zenith = sky_view_zenith(v, zenith_horizon_angle, beta);
    let d_cos = cos(sky_view_zenith(max(v - 0.5 / h, 0.0), zenith_horizon_angle, beta))
        - cos(sky_view_zenith(min(v + 0.5 / h, 1.0), zenith_horizon_angle, beta));
    let sin_zenith = sin(zenith);
    let cos_zenith = cos(zenith);
    var acc: ShRgb;
    for (var i = index; i < u32(SKY_VIEW_SIZE.x); i += SH_ROW_THREADS) {
        let u = f32(i) / w;
        let u_lo = max(u - 0.5 / w, 0.0);
        let u_hi = min(u + 0.5 / w, 1.0);
        let d_phi = acos(clamp(1.0 - 2.0 * u_hi * u_hi, -1.0, 1.0)) - acos(clamp(1.0 - 2.0 * u_lo * u_lo, -1.0, 1.0));
        let cos_phi = 1.0 - 2.0 * u * u;
        let sin_phi = sqrt(max(1.0 - cos_phi * cos_phi, 0.0));
        let local = vec3<f32>(sin_zenith * cos_phi, sin_zenith * sin_phi, cos_zenith);
        let solid_angle = d_phi * d_cos;
        let sun = textureLoad(sky_view_in, vec2<u32>(i, j), 0).rgb * sun_scale;
        acc = sh_add(acc, sun * solid_angle, local, sun_axes);
        if blend > 0.0 {
            let second = textureLoad(sky_view_lut_second, vec2<u32>(i, j), 0).rgb * second_scale;
            acc = sh_add(acc, second * solid_angle, local, second_axes);
        }
    }
    sh_row[index] = acc;
    workgroupBarrier();
    for (var stride = SH_ROW_THREADS / 2u; stride > 0u; stride >>= 1u) {
        if index < stride {
            sh_row[index] = sh_sum(sh_row[index], sh_row[index + stride]);
        }
        workgroupBarrier();
    }
    if index == 0u {
        let s = sh_row[0];
        let o = j * 9u;
        sky_sh_rows[o] = vec4<f32>(s.c0, 0.0);
        sky_sh_rows[o + 1u] = vec4<f32>(s.c1, 0.0);
        sky_sh_rows[o + 2u] = vec4<f32>(s.c2, 0.0);
        sky_sh_rows[o + 3u] = vec4<f32>(s.c3, 0.0);
        sky_sh_rows[o + 4u] = vec4<f32>(s.c4, 0.0);
        sky_sh_rows[o + 5u] = vec4<f32>(s.c5, 0.0);
        sky_sh_rows[o + 6u] = vec4<f32>(s.c6, 0.0);
        sky_sh_rows[o + 7u] = vec4<f32>(s.c7, 0.0);
        sky_sh_rows[o + 8u] = vec4<f32>(s.c8, 0.0);
    }
}

// Light on the height fog at the camera, the same for every pixel of the frame (D60).
struct FogLight {
    light: vec4<f32>,
    beam: vec4<f32>,
};

// Share of the light the fog scatters into its forward lobe; the rest leaves evenly.
const FOG_FORWARD: f32 = 0.5;
// Share of the fog's extinction that weakens the light on its way down: the forward lobe carries
// most of the rest along (the delta scaling of Joseph et al. 1976, `1 - g^2` at g 0.75).
const FOG_BEAM_LOSS: f32 = 0.44;
// Share of the light around the fog in its even radiance: over the half of a single scattering, for
// the light goes on between its droplets, which absorb next to none.
const FOG_AROUND: f32 = 0.8;
// The lowest sine of the light's elevation the way down through the fog is measured at.
const FOG_MIN_SLOPE: f32 = 0.1;

fn luminance_of(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// The fog's light for a camera at radius `r` under unit `up`, `sky` the irradiance of the sky on
// the horizontal: the sky and the ground it lights surround the fog, and the light's beam scatters evenly and into the forward lobe.
fn light_fog(up: vec3<f32>, r: f32, sky: vec3<f32>) -> FogLight {
    let mu_sun = dot(up, frame.sun_direction.xyz);
    let mu_second = dot(up, atmosphere_frame.second_light.xyz);
    let sun = frame.sun_illuminance.rgb * transmittance_to_top(r, mu_sun) * planet_shadow(r, mu_sun);
    let second = atmosphere_frame.second_illuminance.rgb * second_light_weight() * transmittance_to_top(r, mu_second) * planet_shadow(r, mu_second);
    let by_second = luminance_of(second) > luminance_of(sun);
    let mu = max(select(mu_sun, mu_second, by_second), 0.0);
    let fog = atmosphere_frame.fog;
    let above = fog.x * exp(-max(fog.z, 0.0) * fog.y) / max(fog.y, 1.0e-6);
    let beam = select(sun, second, by_second) * (1.0 - deck_over(r)) * exp(-FOG_BEAM_LOSS * above / max(mu, FOG_MIN_SLOPE));
    var out: FogLight;
    let around = FOG_AROUND / PI * (sky + atmosphere.ground.rgb * (sky + beam * mu));
    out.light = vec4<f32>(around + beam * ((1.0 - FOG_FORWARD) / (4.0 * PI)) + atmosphere_frame.night_radiance.rgb, 0.0);
    out.beam = vec4<f32>(beam * FOG_FORWARD, select(0.0, 1.0, by_second));
    return out;
}

// Writes the light on the cloud layer over a camera under unit `up`.
fn light_clouds(up: vec3<f32>, by_second: bool) {
    let r = atmosphere_frame.cloud.x;
    let sun = frame.sun_illuminance.rgb;
    let second = atmosphere_frame.second_illuminance.rgb * second_light_weight();
    let mu_sun = dot(up, frame.sun_direction.xyz);
    let mu_second = dot(up, atmosphere_frame.second_light.xyz);
    let mu = select(mu_sun, mu_second, by_second);
    let light = select(sun, second, by_second) * transmittance_to_top(r, mu) * planet_shadow(r, mu);
    let sky = sun * sky_over_deck(mu_sun) + second * sky_over_deck(mu_second) + PI * atmosphere_frame.night_radiance.rgb;
    sky_sh_out.cloud_light = vec4<f32>(light, cloud_slope(mu));
    sky_sh_out.cloud_sky = vec4<f32>(sky, 0.0);
}

// Second dispatch: one thread per coefficient sums the rows and applies the clamped cosine's
// band factors.
@compute @workgroup_size(16, 1, 1)
fn project_sky_sh(@builtin(local_invocation_index) index: u32) {
    if index < 9u {
        var sum = vec3<f32>(0.0);
        for (var j = 0u; j < u32(SKY_VIEW_SIZE.y); j++) {
            sum += sky_sh_rows[j * 9u + index].xyz;
        }
        var band = PI;
        if index >= 4u {
            band = 0.25 * PI;
        } else if index >= 1u {
            band = 2.0 / 3.0 * PI;
        }
        sky_sh_out.coefficients[index] = vec4<f32>(sum * band, 0.0);
    }
    storageBarrier();
    workgroupBarrier();
    if index == 0u {
        // The irradiance on the camera's horizontal, the same for every pixel of the frame, goes
        // in the unused w of coefficients 0 to 2 with 1 in the w of coefficient 3 as the mark
        // that it is there, so the lighting evaluates the SH for two directions per pixel, not
        // three (`sky_frame` in lighting.wgsl).
        let camera = lift_above_ground(frame.camera.xyz);
        let horizontal = sh_irradiance(sky_sh_out.coefficients, camera / length(camera));
        sky_sh_out.coefficients[0].w = horizontal.x;
        sky_sh_out.coefficients[1].w = horizontal.y;
        sky_sh_out.coefficients[2].w = horizontal.z;
        sky_sh_out.coefficients[3].w = 1.0;
        let r = length(camera);
        let fog = light_fog(camera / r, r, horizontal);
        sky_sh_out.fog_light = fog.light;
        sky_sh_out.fog_beam = fog.beam;
        light_clouds(camera / r, fog.beam.w > 0.5);
    }
}
