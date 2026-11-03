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
const AO_UPSAMPLE_FLOOR: f32 = 1.0e-4;

// Ambient occlusion at full resolution pixel `coord` of a surface `distance` metres from the
// camera with unit normal `n`, upsampled from the half resolution target: 1 unoccluded, 0 fully
// occluded. Applied to the sky ambient, the bounce and the specular ambient, never to the sun.
//
// Bilateral: the bilinear weights of the four texels around the pixel times a Gaussian of their
// relative distance difference, so occlusion does not bleed across depth edges. An even pixel is
// its own texel's pixel and reads it alone. A floor of `AO_UPSAMPLE_FLOOR` on the depth weight
// makes a pixel no texel matches (a thin feature, or the 1 x 1 target with AO off) take the
// plain bilinear blend. The normal is unused: the texels' normals are not stored, and the
// distance alone separates surfaces at the half resolution.
//
// The four loads are issued together and weighed as vectors, with no branch: a loop over the
// taps with a nearest tap fallback cost the lighting pass about 0.5 ms at 1080p, this form about
// 0.2 ms (measured against `ao_at` returning 1).
fn ao_at(coord: vec2<i32>, distance: f32, n: vec3<f32>) -> f32 {
    if distance >= AO_FADE_LIMIT_M {
        return 1.0;
    }
    let last = vec2<i32>(textureDimensions(ao_tex)) - 1;
    let base = coord >> vec2<u32>(1u);
    let far = min(base + 1, last);
    let t00 = textureLoad(ao_tex, min(base, last), 0).xy;
    let t10 = textureLoad(ao_tex, vec2<i32>(far.x, min(base.y, last.y)), 0).xy;
    let t01 = textureLoad(ao_tex, vec2<i32>(min(base.x, last.x), far.y), 0).xy;
    let t11 = textureLoad(ao_tex, far, 0).xy;
    let visibility = vec4<f32>(t00.x, t10.x, t01.x, t11.x);
    let error = (vec4<f32>(t00.y, t10.y, t01.y, t11.y) - distance) / (AO_UPSAMPLE_SIGMA * distance);
    let f = vec2<f32>(coord & vec2<i32>(1)) * 0.5;
    let g = 1.0 - f;
    let w = vec4<f32>(g.x * g.y, f.x * g.y, g.x * f.y, f.x * f.y)
        * (exp(-error * error) + AO_UPSAMPLE_FLOOR);
    return saturate(dot(w, visibility) / (w.x + w.y + w.z + w.w));
}
