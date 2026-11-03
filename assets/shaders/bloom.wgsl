// Bloom (D41) after Jimenez, "Next Generation Post Processing in Call of Duty: Advanced Warfare"
// (SIGGRAPH 2014, https://www.iryoku.com/next-generation-post-processing-in-call-of-duty-advanced-warfare/):
// six levels from half resolution down, each a 13 tap downsample of the level above (the first
// from the HDR target, with a Karis average of its five boxes against glint fireflies), then a
// 3 x 3 tent upsample back up the chain. The upsample keeps a running mean, so the half resolution
// result is the mean of the six levels: a flat field stays flat, the energy of a spot is kept
// (without the Karis average), and no value exceeds the largest input, so a saturated frame never
// overflows f16. The upsample into the first level is the tonemap's, at full resolution with
// bilinear taps (writing it here would cost a 4 MB write and read back at 1080p), mixed into the
// frame at `LightingParams::bloom_intensity`, with no threshold. Values are those of the HDR
// target (radiance times the pre-exposure).
//
// `crates/vx_render/src/post.rs` owns the chain and dispatches both entry points; `BloomLevel`
// matches `BloomLevelUniform` there (engineering rule 9).

struct BloomLevel {
    // Upsample: weight of the coarser level in the running mean, the number of levels below this
    // one over the number from this one down.
    coarse_weight: f32,
    // Downsample: 1 for the Karis average (the first level), 0 for the plain average.
    karis: f32,
    pad0: f32,
    pad1: f32,
};

@group(0) @binding(0) var<uniform> level: BloomLevel;
// Downsample: the finer level (the HDR target for the first). Upsample: the coarser result.
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var bloom_sampler: sampler;
@group(0) @binding(3) var destination: texture_storage_2d<rgba16float, write>;
// Upsample only: the downsampled level of the destination's size.
@group(0) @binding(4) var detail: texture_2d<f32>;

const HALF_MAX: f32 = 65504.0;
const LUMA: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

// A bilinear tap of the first level's source. The lighting clamps what it writes (D41), so a non
// finite value is a fault; it is dropped rather than spread, tested on the bits so that no float
// optimisation can fold the test away.
fn source_tap(uv: vec2<f32>) -> vec3<f32> {
    let c = textureSampleLevel(source, bloom_sampler, uv, 0.0).rgb;
    let finite = (bitcast<vec3<u32>>(c) & vec3<u32>(0x7f800000u)) != vec3<u32>(0x7f800000u);
    return select(vec3<f32>(0.0), clamp(c, vec3<f32>(0.0), vec3<f32>(HALF_MAX)), finite);
}

// Karis's weight for a box of the first level, 1 / (1 + luma), so a box holding a firefly counts
// for little next to its neighbours.
fn box_weight(c: vec3<f32>, base: f32) -> f32 {
    return base * mix(1.0, 1.0 / (1.0 + dot(c, LUMA)), level.karis);
}

@compute @workgroup_size(8, 8)
fn downsample(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(destination);
    if any(id.xy >= size) {
        return;
    }
    let texel = 1.0 / vec2<f32>(textureDimensions(source));
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    // The 13 taps in source texels around the destination texel's centre, each on a texel corner
    // so one bilinear tap averages four texels:
    //   a . b . c
    //   . d . e .
    //   f . g . h
    //   . i . j .
    //   k . l . m
    let a = source_tap(uv + texel * vec2<f32>(-2.0, -2.0));
    let b = source_tap(uv + texel * vec2<f32>(0.0, -2.0));
    let c = source_tap(uv + texel * vec2<f32>(2.0, -2.0));
    let d = source_tap(uv + texel * vec2<f32>(-1.0, -1.0));
    let e = source_tap(uv + texel * vec2<f32>(1.0, -1.0));
    let f = source_tap(uv + texel * vec2<f32>(-2.0, 0.0));
    let g = source_tap(uv);
    let h = source_tap(uv + texel * vec2<f32>(2.0, 0.0));
    let i = source_tap(uv + texel * vec2<f32>(-1.0, 1.0));
    let j = source_tap(uv + texel * vec2<f32>(1.0, 1.0));
    let k = source_tap(uv + texel * vec2<f32>(-2.0, 2.0));
    let l = source_tap(uv + texel * vec2<f32>(0.0, 2.0));
    let m = source_tap(uv + texel * vec2<f32>(2.0, 2.0));
    // Five boxes of four taps: the centre box weighs a half, each corner box an eighth.
    let centre = (d + e + i + j) * 0.25;
    let top_left = (a + b + f + g) * 0.25;
    let top_right = (b + c + g + h) * 0.25;
    let bottom_left = (f + g + k + l) * 0.25;
    let bottom_right = (g + h + l + m) * 0.25;
    let w0 = box_weight(centre, 0.5);
    let w1 = box_weight(top_left, 0.125);
    let w2 = box_weight(top_right, 0.125);
    let w3 = box_weight(bottom_left, 0.125);
    let w4 = box_weight(bottom_right, 0.125);
    let sum = centre * w0 + top_left * w1 + top_right * w2 + bottom_left * w3 + bottom_right * w4;
    let out = sum / (w0 + w1 + w2 + w3 + w4);
    textureStore(destination, id.xy, vec4<f32>(out, 1.0));
}

// The 3 x 3 tent (1 2 1, 2 4 2, 1 2 1 over 16) of the coarser level: four bilinear taps half a
// texel off each axis sum exactly to it, centred on a texel, at four taps instead of nine.
fn tent(uv: vec2<f32>) -> vec3<f32> {
    let h = 0.5 / vec2<f32>(textureDimensions(source));
    let s = textureSampleLevel(source, bloom_sampler, uv + vec2<f32>(-h.x, -h.y), 0.0).rgb
        + textureSampleLevel(source, bloom_sampler, uv + vec2<f32>(h.x, -h.y), 0.0).rgb
        + textureSampleLevel(source, bloom_sampler, uv + vec2<f32>(-h.x, h.y), 0.0).rgb
        + textureSampleLevel(source, bloom_sampler, uv + vec2<f32>(h.x, h.y), 0.0).rgb;
    return s * 0.25;
}

@compute @workgroup_size(8, 8)
fn upsample(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(destination);
    if any(id.xy >= size) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    let fine = textureLoad(detail, id.xy, 0).rgb;
    let out = mix(fine, tent(uv), level.coarse_weight);
    textureStore(destination, id.xy, vec4<f32>(out, 1.0));
}
