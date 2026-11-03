// Stars and moonlight for the lighting pass (D43). Part of the lighting module, which is
// `atmosphere.wgsl`, `shadow_sample.wgsl`, `ao_sample.wgsl`, this file, `water.wgsl` and
// `lighting.wgsl` in that order (`crates/vx_render/src/lighting.rs`). Owns group 3 binding 10.
//
// The star catalogue arrives in celestial (system) axes, bucketed by the renderer on six 32 x 32
// face grids (`crates/vx_render/src/stars.rs`); a body fixed ray `r` is `r * frame.celestial` in
// celestial axes. The moon's illuminance and phase come in `frame.moon_light`.
//
// Interface commit: `star_radiance` and `moon_light` are stubs that return zero, so the image is
// the M3 image until workstream N fills them.

// The star buckets as 32 bit words; the layout is the one `stars.rs` writes.
@group(3) @binding(10) var<storage, read> star_buckets: array<u32>;

// Radiance of the stars along unit body fixed `dir` above the atmosphere for a pixel of angular
// size `pixel_rad`, in the renderer's units (an illuminance of 1 is the Sun at 1 AU).
fn star_radiance(dir: vec3<f32>, pixel_rad: f32) -> vec3<f32> {
    return vec3<f32>(0.0);
}

// Irradiance the moon adds through the atmosphere at `p` (relative to the planet centre) on a
// surface of unit normal `n`, in the renderer's units, without shadowing.
fn moon_light(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(0.0);
}
