// Shadow lookups for the lighting pass (D37, D38). Part of the lighting module, which is
// `atmosphere.wgsl`, this file, `ao_sample.wgsl`, `night.wgsl`, `water.wgsl` and `lighting.wgsl`
// in that order (`crates/vx_render/src/lighting.rs`). Owns group 3 bindings 0, 1, 2 and 11.
// `Shadow` matches `ShadowUniform` in `crates/vx_render/src/shadow.rs` (engineering rule 9).
//
// Light space: right handed, w towards the light; orthographic depth 0 on the light's side of a
// cascade's bounding sphere to 1 on the far side, stored in `Depth16Unorm` and compared with
// LessEqual (not reverse-Z). Each cascade is read with the matrix its front layer was rendered
// with, so a layer filling over two frames never changes what the lighting reads.
//
// Interface commit: `sun_visibility` is a stub that returns 1 (no shadow), so the image is the
// M3 image until workstream S fills it.

struct Shadow {
    // Per cascade: camera relative metres to the cascade's light clip space.
    view_proj: array<mat4x4<f32>, 4>,
    // Per cascade, x: texel size in metres. y: far end of the split, metres from the camera.
    // z: depth bias. w: normal offset in texels.
    cascades: array<vec4<f32>, 4>,
    // xyz: unit direction towards the shadow light (the sun, or the moon at night, D43). w: 0.
    light_direction: vec4<f32>,
    // rgb: illuminance of the shadow light above the atmosphere. w: 0.
    light_illuminance: vec4<f32>,
    // Cascades in use, 0 with shadows off.
    count: u32,
    // Shadow strength, 1 near the ground fading to 0 above the fade heights.
    fade: f32,
    // Array layer of each cascade's front, four bits per cascade from bit 0.
    layers: u32,
    pad0: u32,
};

@group(3) @binding(0) var shadow_maps: texture_depth_2d_array;
@group(3) @binding(1) var shadow_sampler: sampler_comparison;
// Height above which the light is visible per atlas node, six faces (D38, stretch).
@group(3) @binding(2) var far_shadow_map: texture_2d_array<f32>;
@group(3) @binding(11) var<uniform> shadow: Shadow;

// Visibility of the shadow light at camera relative `p` on a surface of unit normal `n`,
// `distance` metres from the camera: 1 lit, 0 in shadow.
fn sun_visibility(p: vec3<f32>, n: vec3<f32>, distance: f32) -> f32 {
    return 1.0;
}
