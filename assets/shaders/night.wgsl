// Stars and moonlight for the lighting pass (D43). Part of the lighting module, which is
// `atmosphere.wgsl`, `shadow_sample.wgsl`, `ao_sample.wgsl`, this file, `water.wgsl` and
// `lighting.wgsl` in that order (`crates/vx_render/src/lighting.rs`). Owns group 3 binding 10.
//
// The star catalogue arrives in celestial (system) axes, bucketed by the renderer on six face
// grids (`crates/vx_render/src/stars.rs`, whose module documentation gives the buffer layout); a
// body fixed ray `r` is `r * frame.celestial` in celestial axes. The moon's disc (`moon_disc`,
// called by the sky branch where its ray meets the moon) is shaded here from the rails'
// geometry; its light on the terrain comes in `frame.moon_light` (rgb illuminance by phase, w the
// phase angle) and reaches the surface through `moon_light`.
//
// The hooks run in non uniform control flow, so nothing here takes a derivative: the pixel's
// angular size arrives as `pixel_rad`.

// The star buckets as quads of 32 bit words; the layout is the one `stars.rs` documents.
@group(3) @binding(10) var<storage, read> star_buckets: array<vec4<u32>>;

const STAR_HEADER_QUADS: u32 = 2u;
// Gaussian footprint with a full width at half maximum of 1.5 pixels (sigma = 1.5 / 2.355 =
// 0.637 pixels): `pixel_rad` is the length of the ray's screen derivative, about sqrt(2) times
// the pixel's angle at the centre of the view, hence 0.637 / sqrt(2).
const STAR_SIGMA_PER_PIXEL: f32 = 0.45;
const STAR_CUT_SIGMAS_SQ: f32 = 9.0;
// 1 / (1 - exp(-4.5)): the energy the cut at three sigma removes, given back.
const STAR_CUT_NORMALISATION: f32 = 1.0112;

// Below this share of the atmosphere's height a camera with the sun above the horizon sees no star:
// the brightest (magnitude -1.5) peaks near 6e-6 at 1080p against a zenith sky over 1e-4 there,
// so the per pixel lookup is skipped by a branch on uniforms alone.
const STAR_DAY_GATE_HEIGHT: f32 = 0.7;

// The bucket of unit `d` on a grid of `cells` along a face edge, as `bucket(face_uv(d))` in
// `stars.rs`: the face of the major axis (ties to the earlier axis), the gnomonic coordinates on
// it, the cell. Free of branches, since neighbouring rays often fall on different faces.
fn star_bucket(d: vec3<f32>, cells: u32) -> u32 {
    let a = abs(d);
    let is_x = a.x >= a.y && a.x >= a.z;
    let is_y = !is_x && a.y >= a.z;
    let major = select(select(d.z, d.y, is_y), d.x, is_x);
    let uv = select(select(d.xy, d.zx, is_y), d.yz, is_x) / abs(major);
    let face = select(select(4u, 2u, is_y), 0u, is_x) + select(0u, 1u, major < 0.0);
    let n = f32(cells);
    let c = vec2<u32>(clamp((uv + 1.0) * (0.5 * n), vec2<f32>(0.0), vec2<f32>(n - 1.0)));
    return (face * cells + c.y) * cells + c.x;
}

// The colour of a shared exponent RGB9E5 word (9 bit mantissas, red lowest, exponent bias 15).
fn star_light(word: u32) -> vec3<f32> {
    let scale = bitcast<f32>((u32(i32(word >> 27u) - 24 + 127)) << 23u);
    return vec3<f32>(f32(word & 511u), f32((word >> 9u) & 511u), f32((word >> 18u) & 511u)) * scale;
}

// Radiance of the stars along unit body fixed `dir` above the atmosphere for a pixel of angular
// size `pixel_rad`, in the renderer's units (an illuminance of 1 is the Sun at 1 AU). Each star
// is a Gaussian normalised to its illuminance, so the sum over the pixels it covers keeps its
// light at any resolution; the ray's own cell holds every star within the margin.
fn star_radiance(dir: vec3<f32>, pixel_rad: f32) -> vec3<f32> {
    let header = star_buckets[0];
    if header.x == 0u || arrayLength(&star_buckets) <= STAR_HEADER_QUADS {
        return vec3<f32>(0.0);
    }
    let camera_r = length(frame.camera.xyz);
    let low = camera_r - bottom_radius() < STAR_DAY_GATE_HEIGHT * (top_radius() - bottom_radius());
    if low && dot(frame.sun_direction.xyz, frame.camera.xyz) > 0.0 {
        return vec3<f32>(0.0);
    }
    let cells = header.z;
    // `dir` is a unit ray and the rotation orthonormal, so `d` is unit to rounding.
    let d = dir * frame.celestial;
    let bucket = star_bucket(d, cells);
    let word = star_buckets[STAR_HEADER_QUADS + bucket / 4u][bucket % 4u];
    let count = word & 255u;
    if count == 0u {
        return vec3<f32>(0.0);
    }
    let sigma = min(STAR_SIGMA_PER_PIXEL * max(pixel_rad, 1.0e-7), bitcast<f32>(header.w) / 3.0);
    let inv_two_sigma_sq = 0.5 / (sigma * sigma);
    let cut = STAR_CUT_SIGMAS_SQ * sigma * sigma;
    let base = STAR_HEADER_QUADS + (6u * cells * cells + 3u) / 4u + (word >> 8u);
    var sum = vec3<f32>(0.0);
    for (var s = 0u; s < count; s++) {
        let entry = star_buckets[base + s];
        let star = bitcast<vec3<f32>>(entry.xyz);
        // The squared sine of the angle, the squared angle to well under a percent here.
        let across = cross(d, star);
        let t2 = dot(across, across);
        if t2 < cut && dot(d, star) > 0.0 {
            sum += star_light(entry.w) * exp(-t2 * inv_two_sigma_sq);
        }
    }
    let unscale = bitcast<f32>(star_buckets[1].x);
    return sum * (unscale * inv_two_sigma_sq / PI * STAR_CUT_NORMALISATION);
}

// Basins of the moon's albedo pattern, all on the side facing the planet.
const MOON_MARIA: u32 = 9u;
// Albedo factors of the highlands and the maria (about 0.12 against 0.07 on the Moon), with a
// mean near 1 over the near side so the disc keeps the CPU's geometric albedo (D43).
const MOON_HIGHLANDS: f32 = 1.02;
const MOON_MARE: f32 = 0.56;
// Mottling of the surface by smaller craters, as a share of the albedo.
const MOON_MOTTLE: f32 = 0.08;

// PCG hash (Jarzynski and Olano, "Hash Functions for GPU Rendering", JCGT 2020).
fn moon_hash(x: u32) -> u32 {
    let state = x * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn moon_unit(seed: u32, i: u32) -> f32 {
    return f32(moon_hash(seed ^ moon_hash(i)) >> 8u) / 16777216.0;
}

// Value noise in [0, 1] on the integer lattice, smooth between the corners.
fn moon_noise(p: vec3<f32>, seed: u32) -> f32 {
    let cell = vec3<i32>(floor(p));
    let f = p - floor(p);
    let w = f * f * (3.0 - 2.0 * f);
    var corners: array<f32, 8>;
    for (var k = 0u; k < 8u; k++) {
        let c = vec3<u32>(cell + vec3<i32>(i32(k & 1u), i32((k >> 1u) & 1u), i32(k >> 2u)));
        corners[k] = moon_unit(seed, moon_hash(c.x ^ moon_hash(c.y ^ moon_hash(c.z))));
    }
    let x0 = mix(mix(corners[0], corners[1], w.x), mix(corners[2], corners[3], w.x), w.y);
    let x1 = mix(mix(corners[4], corners[5], w.x), mix(corners[6], corners[7], w.x), w.y);
    return mix(x0, x1, w.z);
}

// Albedo factor of the moon's surface at unit `local` in the moon's own frame (z towards the
// planet), seeded: maria as soft basins and a mottle of two noise octaves.
fn moon_albedo(local: vec3<f32>, seed: u32) -> f32 {
    var mare = 0.0;
    for (var i = 0u; i < MOON_MARIA; i++) {
        let x = (moon_unit(seed, 4u * i) * 2.0 - 1.0) * 0.8;
        let y = (moon_unit(seed, 4u * i + 1u) * 2.0 - 1.0) * 0.65;
        let centre = vec3<f32>(x, y, sqrt(max(1.0 - x * x - y * y, 0.0)));
        let radius = mix(0.12, 0.34, moon_unit(seed, 4u * i + 2u));
        let depth = mix(0.7, 1.0, moon_unit(seed, 4u * i + 3u));
        let edge = 1.0 - smoothstep(0.55 * radius, radius, distance(local, centre));
        mare = max(mare, edge * depth);
    }
    let mottle = 0.65 * moon_noise(local * 9.0, seed) + 0.35 * moon_noise(local * 23.0, seed ^ 0x9e3779b9u);
    return mix(MOON_HIGHLANDS, MOON_MARE, mare) * (1.0 + MOON_MOTTLE * (2.0 * mottle - 1.0));
}

// Lommel-Seeliger reflection (the lunar regolith's law, without the opposition surge): the
// radiance of a surface of geometric albedo `p` under illuminance `e` from a light at cosine `mu0`
// seen at cosine `mu`, `(2 p / pi) e mu0 / (mu0 + mu)`, which is `p e / pi` across a full disc so
// a full moon reflects `p (R / d)^2` of the light, as `moon_illuminance` on the CPU.
fn moon_lommel_seeliger(e: vec3<f32>, p: f32, mu0: f32, mu: f32) -> vec3<f32> {
    if mu0 <= 0.0 || mu <= 0.0 {
        return vec3<f32>(0.0);
    }
    return e * (2.0 * p / PI * mu0 / (mu0 + mu));
}

// Radiance of the moon's disc along unit `ray` where it meets the moon at unit normal `n` (body
// fixed), for a pixel of angular size `pixel_rad` (D43, D24): the sun's light and the planetshine
// through Lommel-Seeliger with the seeded albedo pattern, fixed in a frame facing the planet (a
// tidally locked moon), faded over the last pixel inside the limb. The phase follows from the
// geometry of the rails.
fn moon_disc(n: vec3<f32>, ray: vec3<f32>, pixel_rad: f32) -> vec3<f32> {
    let radius = frame.moon.w;
    if radius <= 0.0 {
        return vec3<f32>(0.0);
    }
    let centre = frame.moon.xyz;
    let moon_from_planet = centre + frame.camera.xyz;
    let d = length(moon_from_planet);
    let to_planet = -moon_from_planet / d;
    // The frame of the pattern: z towards the planet, y towards the ecliptic north.
    let north = frame.celestial * vec3<f32>(0.0, 1.0, 0.0);
    var y_axis = north - to_planet * dot(north, to_planet);
    y_axis = select(normalize(y_axis), vec3<f32>(1.0, 0.0, 0.0), dot(y_axis, y_axis) < 1.0e-8);
    let x_axis = cross(y_axis, to_planet);
    let local = vec3<f32>(dot(n, x_axis), dot(n, y_axis), dot(n, to_planet));
    let seed = star_buckets[0].y;
    let p = 2.0 / 3.0 * frame.night.w * moon_albedo(local, seed);
    let mu = dot(n, -ray);
    let sun = frame.sun_direction.xyz;
    var radiance = moon_lommel_seeliger(frame.sun_illuminance.rgb, p, dot(n, sun), mu);
    // Planetshine: the planet's day side, a Lambert sphere of geometric albedo two thirds of the
    // ground albedo, at its phase seen from the moon.
    let planet_r = bottom_radius();
    let planet_phase = acos(clamp(dot(sun, -to_planet), -1.0, 1.0));
    let phase_law = (sin(planet_phase) + (PI - planet_phase) * cos(planet_phase)) / PI;
    let size = planet_r / d;
    let e_planet = frame.sun_illuminance.rgb * (2.0 / 3.0) * atmosphere.ground.rgb * (size * size * max(phase_law, 0.0));
    radiance += moon_lommel_seeliger(e_planet, p, dot(n, to_planet), mu);
    // Inside the limb the disc fades over a pixel, so its edge does not stair step.
    let to_centre = normalize(centre);
    let sin_off = length(cross(ray, to_centre));
    let sin_radius = min(radius / length(centre), 1.0);
    let coverage = clamp((sin_radius - sin_off) / max(pixel_rad, 1.0e-6) + 0.5, 0.0, 1.0);
    return radiance * coverage;
}

// Irradiance the moon adds through the atmosphere at `p` (relative to the planet centre) on a
// surface of unit normal `n`, in the renderer's units, without shadowing (D43): the moonlight of
// `frame.moon_light` (by its phase, from `moon_illuminance` on the CPU) through the transmittance
// towards the moon, fading out as the moon's disc sets behind the planet's limb.
fn moon_light(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let e = frame.moon_light.rgb;
    if frame.moon.w <= 0.0 || all(e <= vec3<f32>(0.0)) {
        return vec3<f32>(0.0);
    }
    let to_moon = frame.moon.xyz + frame.camera.xyz - p;
    let distance = length(to_moon);
    let l = to_moon / distance;
    let r = max(length(p), bottom_radius() + ground_offset());
    let mu = dot(p, l) / max(length(p), 1.0);
    let sin_horizon = bottom_radius() / r;
    let mu_horizon = -sqrt(max(1.0 - sin_horizon * sin_horizon, 0.0));
    let width = max(frame.moon.w / distance, 1.0e-3);
    let visible = smoothstep(mu_horizon - width, mu_horizon + width, mu);
    return e * transmittance_to_top(r, mu) * (visible * max(dot(n, l), 0.0));
}
