// Shadow lookups for the lighting pass (D37, D38). Part of the lighting module, which is
// `atmosphere.wgsl`, this file, `ao_sample.wgsl`, `night.wgsl`, `water.wgsl` and `lighting.wgsl`
// in that order (`crates/vx_render/src/lighting.rs`). Owns group 3 bindings 0, 1, 2, 11, 16 and
// 17. `Shadow` matches `ShadowUniform` in `crates/vx_render/src/shadow.rs`, `ShipShadow`
// `ShipShadowUniform` in `crates/vx_render/src/ship/shadow.rs` (engineering rule 9).
// Uses nothing from the files before it, so tests compile it on its own.
//
// Light space: right handed, w towards the light; orthographic depth 0 on the light's side of a
// cascade's bounding sphere to 1 on the far side, stored in `Depth16Unorm` and compared with
// LessEqual (not reverse-Z). Each cascade is read with the matrix its front layer was rendered
// with, so a layer filling over several frames never changes what the lighting reads. The maps
// hold the depth where light leaves the terrain (front faces culled), so a lit surface never
// compares against itself; the biases only keep the PCF taps and the 16 bit rounding of faces
// turned from the light off their own depth.
//
// The far shadow map (binding 2, D38) is a stub no lookup reads yet.

struct Shadow {
    // Per cascade: camera relative metres to the cascade's light clip space.
    view_proj: array<mat4x4<f32>, 4>,
    // Per cascade, x: texel size in metres, 0 for a layer not rendered yet. y: far end of the
    // split, metres from the camera. z: depth bias in depth units. w: normal offset in texels.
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

// The maps of the nearest ships (D85), one per ship with only that ship in it.
struct ShipShadow {
    // Per map: camera relative metres to its light clip space, whose depth spans the diameter of
    // the ship's sphere.
    view_proj: array<mat4x4<f32>, 2>,
    // xyz: unit direction towards the light. w: maps in use.
    light: vec4<f32>,
    // Width of a texel per map, metres.
    texel_m: vec2<f32>,
    // Per map: 1, or less while the shadow of a ship far away comes in.
    strength: vec2<f32>,
    // Per ship, nearest first: the rows that take a camera relative position into the box about
    // its rooms, -1 to 1 along each axis.
    rooms: array<RoomsBox, 8>,
    // x: ships in `rooms`. y: the one the camera is in. z: share of the camera that is, 0 outside.
    aboard: vec4<f32>,
};

struct RoomsBox {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
};

@group(3) @binding(16) var ship_shadow_maps: texture_depth_2d_array;
@group(3) @binding(17) var<uniform> ship_shadow: ShipShadow;

// Whether the frame has ships, set per pipeline: without them the lighting holds none of their
// code, and its image and cost are those from before the ships.
override SHIPS: bool = false;

// Share of each split over which a cascade blends into the next, and the last one into full
// light (vx_core::shadow::BLEND_BAND).
const SHADOW_BLEND_BAND: f32 = 0.1;
// Slope scaled bias in texels of depth change: the 3 x 3 tent reaches 1.5 texels from the
// lookup, so a surface tilted from the light by `t` differs in depth by up to 1.5 tan(t)
// texels across the taps.
const SHADOW_SLOPE_BIAS_TEXELS: f32 = 1.5;
// Cap on the slope term's tangent, about 84 degrees: grazing surfaces get the bias of this
// angle rather than an unbounded one.
const SHADOW_MAX_SLOPE: f32 = 10.0;

// One comparison tap at `uv` in texels of `layer` of `maps`.
fn shadow_tap(maps: texture_depth_2d_array, uv: vec2<f32>, inv_size: vec2<f32>, layer: u32, depth: f32) -> f32 {
    return textureSampleCompareLevel(maps, shadow_sampler, uv * inv_size, layer, depth);
}

// A 3 x 3 tent filter from four bilinear comparison taps (the optimised PCF of The Witness, as
// in MJP's `SampleShadowMapOptimizedPCF` with a filter size of 3,
// https://github.com/TheRealMJP/Shadows), `st` in texels.
fn shadow_tent(maps: texture_depth_2d_array, st: vec2<f32>, size: vec2<f32>, layer: u32, depth: f32) -> f32 {
    let inv_size = 1.0 / size;
    let base = floor(st + 0.5);
    let s = st.x + 0.5 - base.x;
    let t = st.y + 0.5 - base.y;
    let corner = base - 0.5;
    let uw0 = 3.0 - 2.0 * s;
    let uw1 = 1.0 + 2.0 * s;
    let u0 = (2.0 - s) / uw0 - 1.0;
    let u1 = s / uw1 + 1.0;
    let vw0 = 3.0 - 2.0 * t;
    let vw1 = 1.0 + 2.0 * t;
    let v0 = (2.0 - t) / vw0 - 1.0;
    let v1 = t / vw1 + 1.0;
    var sum = uw0 * vw0 * shadow_tap(maps, corner + vec2<f32>(u0, v0), inv_size, layer, depth);
    sum += uw1 * vw0 * shadow_tap(maps, corner + vec2<f32>(u1, v0), inv_size, layer, depth);
    sum += uw0 * vw1 * shadow_tap(maps, corner + vec2<f32>(u0, v1), inv_size, layer, depth);
    sum += uw1 * vw1 * shadow_tap(maps, corner + vec2<f32>(u1, v1), inv_size, layer, depth);
    return sum / 16.0;
}

// Visibility of the light through cascade `i` at camera relative `p` with unit normal `n`,
// `ndl` their cosine with the light: 1 lit, 0 in shadow, -1 where the cascade does not hold `p`.
fn cascade_visibility(i: u32, p: vec3<f32>, n: vec3<f32>, ndl: f32) -> f32 {
    let c = shadow.cascades[i];
    let texel = c.x;
    if texel <= 0.0 {
        return -1.0;
    }
    // Normal offset (Holbert 2011, "Normal Offset Shadows"), growing as the surface turns from
    // the light.
    let offset = n * (c.w * texel * (1.0 - clamp(ndl, 0.0, 1.0)));
    let q = shadow.view_proj[i] * vec4<f32>(p + offset, 1.0);
    let uv = vec2<f32>(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || q.z > 1.0 {
        return -1.0;
    }
    let size = vec2<f32>(textureDimensions(shadow_maps));
    let cos_t = clamp(abs(ndl), 1.0e-3, 1.0);
    let tan_t = min(sqrt(1.0 - cos_t * cos_t) / cos_t, SHADOW_MAX_SLOPE);
    // One texel across the map is 1 / size of the sphere's diameter, the depth range.
    let bias = c.z + SHADOW_SLOPE_BIAS_TEXELS * tan_t / size.x;
    let layer = (shadow.layers >> (4u * i)) & 0xfu;
    // The far cascade covers most of the screen with texels about the size of its pixels: one
    // bilinear comparison is soft enough there and a quarter of the tent's taps.
    if i > 0u && i + 1u >= shadow.count {
        return textureSampleCompareLevel(shadow_maps, shadow_sampler, uv, layer, q.z - bias);
    }
    return shadow_tent(shadow_maps, uv * size, size, layer, q.z - bias);
}

// Visibility of the shadow light at camera relative `p` on a surface of unit normal `n`,
// `distance` metres from the camera: 1 lit, 0 in shadow. The first cascade whose split holds
// `distance` and whose map holds `p` answers; over the last tenth of its split it blends into
// the next cascade that holds `p`, or into full light after the last. Outside every cascade,
// and with shadows faded out above the ground, the light is not shadowed. The lighting calls it through
// `sun_visibility` (air.wgsl), which adds the fog and the clouds. One lookup site in a
// loop, so the four taps are compiled once: the loop runs once off the blend bands and twice
// in them.
fn cascade_sun_visibility(p: vec3<f32>, n: vec3<f32>, distance: f32) -> f32 {
    let count = min(shadow.count, 4u);
    if count == 0u || shadow.fade <= 0.0 {
        return 1.0;
    }
    let ndl = dot(n, shadow.light_direction.xyz);
    // No direct light reaches a surface turned from the light, so its lookup is skipped.
    if ndl <= 0.0 {
        return 1.0;
    }
    var i = 0u;
    while i < count && distance > shadow.cascades[i].y {
        i += 1u;
    }
    // The weighted visibility so far and the weight still to give.
    var total = 0.0;
    var weight = 1.0;
    while i < count && weight > 0.0 {
        let v = cascade_visibility(i, p, n, ndl);
        if v >= 0.0 {
            let far = shadow.cascades[i].y;
            let band_start = far * (1.0 - SHADOW_BLEND_BAND);
            let w = weight * (1.0 - clamp((distance - band_start) / (far - band_start), 0.0, 1.0));
            total += w * v;
            weight -= w;
        }
        i += 1u;
    }
    return mix(1.0, total + weight, shadow.fade);
}

// Offset along the normal in texels for a surface seen edge on by the light. The tent reaches 1.5
// texels to each side, 2.1 across the corner; the offset lifts the receiver over its own plane by
// as much at every slope, and moves it nowhere near the thickness of a hull wall.
const SHIP_SHADOW_OFFSET_TEXELS: f32 = 2.2;
// Two steps of the 16 bit depth.
const SHIP_SHADOW_BIAS: f32 = 2.0 / 65535.0;
// Diameters of the ship behind it over which its shadow fades out: the sun's disc, 1 / 107 rad
// wide, is no longer covered beyond.
const SHIP_SHADOW_REACH: f32 = 107.0;

// Visibility of the shadow light at camera relative `p` on a surface of unit normal `n` behind
// the ships: 1 lit, 0 in shadow. A receiver behind a ship's sphere still reads its map, so a low
// sun throws the shadow far over the ground. One lookup site in a loop, as in
// `cascade_sun_visibility`.
fn ship_sun_visibility(p: vec3<f32>, n: vec3<f32>) -> f32 {
    let ndl = dot(n, ship_shadow.light.xyz);
    // No direct light reaches a surface turned from it, so its lookup is skipped.
    if ndl <= 0.0 {
        return 1.0;
    }
    let count = min(u32(ship_shadow.light.w), 2u);
    var visibility = 1.0;
    for (var i = 0u; i < count; i++) {
        let offset = SHIP_SHADOW_OFFSET_TEXELS * ship_shadow.texel_m[i] * sqrt(max(1.0 - ndl * ndl, 0.0));
        let q = ship_shadow.view_proj[i] * vec4<f32>(p + offset * n, 1.0);
        if max(abs(q.x), abs(q.y)) < 1.0 {
            let size = vec2<f32>(textureDimensions(ship_shadow_maps));
            let st = vec2<f32>(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5) * size;
            let lit = shadow_tent(ship_shadow_maps, st, size, i, clamp(q.z - SHIP_SHADOW_BIAS, 0.0, 1.0));
            let behind = clamp((q.z - 1.0) / SHIP_SHADOW_REACH, 0.0, 1.0);
            visibility *= mix(1.0, mix(lit, 1.0, behind), ship_shadow.strength[i]);
        }
    }
    return visibility;
}
