// Ambient occlusion lookup for the lighting pass (D40). Part of the lighting module, which is
// `atmosphere.wgsl`, `shadow_sample.wgsl`, this file, `night.wgsl`, `water.wgsl` and
// `lighting.wgsl` in that order (`crates/vx_render/src/lighting.rs`). Owns group 3 binding 3,
// the half resolution AO target of `ao.wgsl`.
//
// Interface commit: `ao_at` is a stub that returns 1 (unoccluded), so the image is the M3 image
// until workstream A fills it.

@group(3) @binding(3) var ao_tex: texture_2d<f32>;

// Ambient occlusion at full resolution pixel `coord` of a surface `distance` metres from the
// camera with unit normal `n`, upsampled from the half resolution target: 1 unoccluded, 0 fully
// occluded. Applied to the sky ambient, the bounce and the specular ambient, never to the sun.
fn ao_at(coord: vec2<i32>, distance: f32, n: vec3<f32>) -> f32 {
    return 1.0;
}
