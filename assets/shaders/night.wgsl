// Stars and moonlight for the lighting pass (D43). Part of the lighting module, which is
// `atmosphere.wgsl`, `shadow_sample.wgsl`, `ao_sample.wgsl`, this file, `water.wgsl` and
// `lighting.wgsl` in that order (`crates/vx_render/src/lighting.rs`). Owns group 3 binding 10.
//
// The star catalogue arrives in celestial (system) axes, bucketed by the renderer on six face
// grids (`crates/vx_render/src/stars.rs`, whose module documentation gives the buffer layout); a
// body fixed ray `r` is `r * frame.celestial` in celestial axes.
// The moon's illuminance and phase come in `frame.moon_light`.
//
// The hooks run in non uniform control flow, so nothing here takes a derivative: the pixel's
// angular size arrives as `pixel_rad`.

// The star buckets as quads of 32 bit words; the layout is the one `stars.rs` documents.
@group(3) @binding(10) var<storage, read> star_buckets: array<vec4<u32>>;

const STAR_HEADER_QUADS: u32 = 2u;
// Gaussian footprint with a full width at half maximum of 1.5 pixels (sigma = 1.5 / 2.355).
const STAR_SIGMA_PER_PIXEL: f32 = 0.637;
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

// Irradiance the moon adds through the atmosphere at `p` (relative to the planet centre) on a
// surface of unit normal `n`, in the renderer's units, without shadowing.
fn moon_light(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(0.0);
}
