// Ambient occlusion lookup for the lighting pass (D40). Part of the lighting module, which is
// `atmosphere.wgsl`, `shadow_sample.wgsl`, this file, `night.wgsl`, `water.wgsl` and
// `lighting.wgsl` in that order (`crates/vx_render/src/lighting.rs`). Owns group 3 binding 3,
// the half resolution AO target of `ao.wgsl`: r the visibility, g the distance from the camera
// of the full resolution pixel each texel stands for (the top left of its 2 x 2 quad). With the
// AO off the binding is a 1 x 1 target of visibility 1.
//
// Uses only `textureLoad`, because the hook runs in non uniform control flow.

@group(3) @binding(3) var ao_tex: texture_2d<f32>;

// Beyond the largest supported `LightingParams::ao_fade_m` the AO target holds 1, so the lookup
// is skipped; pinned to `LightingParams::AO_FADE_RANGE_M` by a test in `ao.rs`.
const AO_FADE_LIMIT_M: f32 = 2000.0;
// Relative distance difference at which a half resolution texel's weight falls to 1 / e: wide
// enough for a grazing plane (about 6 % per texel at 50 m from a 1.7 m eye at 1080p), narrow
// enough that a background pixel ignores a foreground texel.
const AO_UPSAMPLE_SIGMA: f32 = 0.1;

// Ambient occlusion at full resolution pixel `coord` of a surface `distance` metres from the
// camera with unit normal `n`, upsampled from the half resolution target: 1 unoccluded, 0 fully
// occluded. Applied to the sky ambient, the bounce and the specular ambient, never to the sun.
//
// Bilateral: the bilinear weights of the four texels around the pixel times a Gaussian of their
// relative distance difference, so occlusion does not bleed across depth edges. An even pixel is
// its own texel's pixel and reads it alone. When no texel matches the surface (a thin feature),
// the closest in distance of the four answers. The normal is unused: the texels' normals are not
// stored, and the distance alone separates surfaces at the half resolution.
fn ao_at(coord: vec2<i32>, distance: f32, n: vec3<f32>) -> f32 {
    if distance >= AO_FADE_LIMIT_M {
        return 1.0;
    }
    let size = vec2<i32>(textureDimensions(ao_tex));
    let base = coord >> vec2<u32>(1u);
    let f = vec2<f32>(coord & vec2<i32>(1)) * 0.5;
    var sum = 0.0;
    var weight = 0.0;
    var nearest = 1.0;
    var nearest_error = 3.0e38;
    for (var i = 0; i < 4; i++) {
        let o = vec2<i32>(i & 1, i >> 1u);
        let tap = textureLoad(ao_tex, clamp(base + o, vec2<i32>(0), size - 1), 0).xy;
        let bilinear = mix(1.0 - f.x, f.x, f32(o.x)) * mix(1.0 - f.y, f.y, f32(o.y));
        let error = abs(tap.y - distance) / (AO_UPSAMPLE_SIGMA * distance);
        let w = bilinear * exp(-error * error);
        sum += w * tap.x;
        weight += w;
        if error < nearest_error {
            nearest_error = error;
            nearest = tap.x;
        }
    }
    if weight < 1.0e-4 {
        return saturate(nearest);
    }
    return saturate(sum / weight);
}
