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
// The first level's downsample (`downsample_first`) also bins the auto exposure's histogram
// (`exposure.wgsl`, D41) from the values it stores, so the half resolution level is not read back
// by a separate pass (M4.7: the histogram pass cost 0.07 to 0.13 ms at 1080p on the Radeon 860M).
//
// `crates/vx_render/src/post.rs` owns the chain and dispatches the entry points; `BloomLevel`
// matches `BloomLevelUniform` there (engineering rule 9), `Exposure` and `PreviousExposure` the
// structs of the same names in `exposure.wgsl`.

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
// The alpha is passed on.
fn source_tap(uv: vec2<f32>) -> vec4<f32> {
    let texel = textureSampleLevel(source, bloom_sampler, uv, 0.0);
    let c = texel.rgb;
    let finite = (bitcast<vec3<u32>>(c) & vec3<u32>(0x7f800000u)) != vec3<u32>(0x7f800000u);
    return vec4<f32>(select(vec3<f32>(0.0), clamp(c, vec3<f32>(0.0), vec3<f32>(HALF_MAX)), finite), texel.a);
}

// Karis's weight for a box of the first level, 1 / (1 + luma), so a box holding a firefly counts
// for little next to its neighbours.
fn box_weight(c: vec3<f32>, base: f32) -> f32 {
    return base * mix(1.0, 1.0 / (1.0 + dot(c, LUMA)), level.karis);
}

// The 13 tap downsample of destination texel `id`, and in w the sum of the taps' alpha, under 0
// where one of them holds a screen of a ship (`SCREEN_MARK` of `ship.wgsl`).
fn downsample_value(id: vec2<u32>, size: vec2<u32>) -> vec4<f32> {
    let texel = 1.0 / vec2<f32>(textureDimensions(source));
    let uv = (vec2<f32>(id) + 0.5) / vec2<f32>(size);
    // The 13 taps in source texels around the destination texel's centre, each on a texel corner
    // so one bilinear tap averages four texels:
    //   a . b . c
    //   . d . e .
    //   f . g . h
    //   . i . j .
    //   k . l . m
    let a4 = source_tap(uv + texel * vec2<f32>(-2.0, -2.0));
    let b4 = source_tap(uv + texel * vec2<f32>(0.0, -2.0));
    let c4 = source_tap(uv + texel * vec2<f32>(2.0, -2.0));
    let d4 = source_tap(uv + texel * vec2<f32>(-1.0, -1.0));
    let e4 = source_tap(uv + texel * vec2<f32>(1.0, -1.0));
    let f4 = source_tap(uv + texel * vec2<f32>(-2.0, 0.0));
    let g4 = source_tap(uv);
    let h4 = source_tap(uv + texel * vec2<f32>(2.0, 0.0));
    let i4 = source_tap(uv + texel * vec2<f32>(-1.0, 1.0));
    let j4 = source_tap(uv + texel * vec2<f32>(1.0, 1.0));
    let k4 = source_tap(uv + texel * vec2<f32>(-2.0, 2.0));
    let l4 = source_tap(uv + texel * vec2<f32>(0.0, 2.0));
    let m4 = source_tap(uv + texel * vec2<f32>(2.0, 2.0));
    let marks = a4.w + b4.w + c4.w + d4.w + e4.w + f4.w + g4.w + h4.w + i4.w + j4.w + k4.w + l4.w + m4.w;
    let a = a4.rgb;
    let b = b4.rgb;
    let c = c4.rgb;
    let d = d4.rgb;
    let e = e4.rgb;
    let f = f4.rgb;
    let g = g4.rgb;
    let h = h4.rgb;
    let i = i4.rgb;
    let j = j4.rgb;
    let k = k4.rgb;
    let l = l4.rgb;
    let m = m4.rgb;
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
    return vec4<f32>(sum / (w0 + w1 + w2 + w3 + w4), marks);
}

@compute @workgroup_size(8, 8)
fn downsample(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(destination);
    if any(id.xy >= size) {
        return;
    }
    textureStore(destination, id.xy, vec4<f32>(downsample_value(id.xy, size).rgb, 1.0));
}

struct Exposure {
    pre: f32,
    ev: f32,
    target_ev: f32,
    histogram: array<atomic<u32>, 256>,
};

struct PreviousExposure {
    pre: f32,
    ev: f32,
    target_ev: f32,
    histogram: array<u32, 256>,
};

// The frame's exposure buffer, whose histogram was cleared before the pass, and the previous
// frame's, whose `pre` the frame was lit with.
@group(1) @binding(0) var<storage, read_write> exposure: Exposure;
@group(1) @binding(1) var<storage, read> previous: PreviousExposure;

// The binning of `exposure.wgsl`, which the tests of post.rs hold equal.
const BINS: u32 = 256u;
const LOG2_MIN: f32 = -24.0;
const LOG2_MAX: f32 = 16.0;
const NO_BIN: u32 = 0xffffffffu;

fn finite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn bin_of(luminance: f32) -> u32 {
    if !finite(luminance) || !(luminance >= exp2(LOG2_MIN)) {
        return 0u;
    }
    let t = (log2(luminance) - LOG2_MIN) / (LOG2_MAX - LOG2_MIN);
    return 1u + u32(clamp(t * f32(BINS - 1u), 0.0, f32(BINS - 2u)));
}

var<workgroup> first_bins: array<atomic<u32>, 256>;
var<workgroup> first_keys: array<u32, 64>;

// `downsample` of the first level, binning each stored texel's luminance (the pre-exposure
// divided out) into the frame's histogram: the histogram `exposure.wgsl` builds from the stored
// level, bin for bin, but for the screens of a ship. Each row of eight texels adds its runs of equal bins to a shared histogram,
// merged into the frame's once per bin.
@compute @workgroup_size(8, 8)
fn downsample_first(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
) {
    for (var b = index; b < BINS; b += 64u) {
        atomicStore(&first_bins[b], 0u);
    }
    let size = textureDimensions(destination);
    var key = NO_BIN;
    if all(id.xy < size) {
        let value = downsample_value(id.xy, size);
        let out = value.rgb;
        textureStore(destination, id.xy, vec4<f32>(out, 1.0));
        // The value as the rgba16float level stores it.
        let rg = unpack2x16float(pack2x16float(out.rg));
        let stored = vec3<f32>(rg, unpack2x16float(pack2x16float(vec2<f32>(out.b, 0.0))).x);
        let pre = select(1.0, previous.pre, finite(previous.pre) && previous.pre > 0.0);
        // A texel with light from a screen counts as black, which the metering leaves out.
        key = select(bin_of(dot(stored, LUMA) / pre), 0u, value.w < 0.0);
    }
    first_keys[index] = key;
    workgroupBarrier();
    if local.x == 0u {
        var bin = NO_BIN;
        var count = 0u;
        for (var x = 0u; x < 8u; x++) {
            let b = first_keys[local.y * 8u + x];
            if b != bin {
                if count > 0u {
                    atomicAdd(&first_bins[bin], count);
                }
                bin = b;
                count = 0u;
            }
            if b != NO_BIN {
                count += 1u;
            }
        }
        if count > 0u {
            atomicAdd(&first_bins[bin], count);
        }
    }
    workgroupBarrier();
    for (var b = index; b < BINS; b += 64u) {
        let n = atomicLoad(&first_bins[b]);
        if n > 0u {
            atomicAdd(&exposure.histogram[b], n);
        }
    }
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
