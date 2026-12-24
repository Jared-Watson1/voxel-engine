// HDR to display (D25, D41): the bloom mixed in, the exposure, then Khronos PBR Neutral
// (https://github.com/KhronosGroup/ToneMapping, Apache-2.0), chosen in `crates/vx_render/src/post.rs`.
// The target is an sRGB view, so the output is linear. `Tonemap` matches `TonemapUniform` in
// `crates/vx_render/src/post.rs`, whose tests mirror `pbr_neutral` on the CPU; `Exposure` matches
// the struct of the same name in `atmosphere.wgsl` and `exposure.wgsl`.
//
// The HDR target holds radiance times the pre-exposure the frame was lit with, `previous.pre`;
// `current.pre` is this frame's exposure, written by the exposure pass. Scaling by their ratio
// applies this frame's exposure exactly once, however the exposure changed since the lighting
// read its buffer (D41). Pi maps a white Lambert surface under a sun of illuminance 1 to 1.0, the
// white of the curve, at 0 EV.

struct Tonemap {
    // x: share of the bloom pyramid in the frame (`LightingParams::bloom_intensity`). yzw:
    // gains of the local air's white balance, 1 in clear air (D60).
    params: vec4<f32>,
};

// Matches the struct of the same name in `bloom.wgsl`.
struct BloomLevel {
    coarse_weight: f32,
    karis: f32,
    pad0: f32,
    pad1: f32,
};

struct Exposure {
    pre: f32,
    ev: f32,
    target_ev: f32,
    histogram: array<u32, 256>,
};

@group(0) @binding(0) var<uniform> tonemap: Tonemap;
@group(0) @binding(1) var hdr: texture_2d<f32>;
// Level 0's upsample of the bloom chain (`bloom.wgsl`), done here at full resolution with
// bilinear taps: the first bloom level, upsample level 1 and its running mean weight.
@group(0) @binding(2) var bloom_fine: texture_2d<f32>;
@group(0) @binding(3) var bloom_sampler: sampler;
@group(0) @binding(4) var bloom_coarse: texture_2d<f32>;
@group(0) @binding(5) var<uniform> bloom_level: BloomLevel;
@group(1) @binding(0) var<storage, read> current: Exposure;
@group(1) @binding(1) var<storage, read> previous: Exposure;

const PI: f32 = 3.14159265358979;
const HALF_MAX: f32 = 65504.0;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

const START_COMPRESSION: f32 = 0.76;
const DESATURATION: f32 = 0.15;

fn pbr_neutral(colour: vec3<f32>) -> vec3<f32> {
    let x = min(colour.r, min(colour.g, colour.b));
    var offset = 0.04;
    if x < 0.08 {
        offset = x - 6.25 * x * x;
    }
    var c = colour - offset;
    let peak = max(c.r, max(c.g, c.b));
    if peak < START_COMPRESSION {
        return c;
    }
    let d = 1.0 - START_COMPRESSION;
    let new_peak = 1.0 - d * d / (peak + d - START_COMPRESSION);
    c *= new_peak / peak;
    let g = 1.0 - 1.0 / (DESATURATION * (peak - new_peak) + 1.0);
    return mix(c, vec3<f32>(new_peak), g);
}

// NaN as 0 and the rest within the representable range, tested on the bits so that no float
// optimisation can fold the test away; an infinity saturates to white.
fn sanitise(c: vec3<f32>) -> vec3<f32> {
    let nan = (bitcast<vec3<u32>>(c) & vec3<u32>(0x7fffffffu)) > vec3<u32>(0x7f800000u);
    return select(clamp(c, vec3<f32>(0.0), vec3<f32>(HALF_MAX)), vec3<f32>(0.0), nan);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let lit = sanitise(textureLoad(hdr, vec2<i32>(pos.xy), 0).rgb);
    let uv = pos.xy / vec2<f32>(textureDimensions(hdr));
    // Bilinear magnification is itself a tent two texels wide; the 3 x 3 tent of the chain's
    // own upsamples would cost nine taps per pixel at full resolution.
    let glow = mix(textureSampleLevel(bloom_fine, bloom_sampler, uv, 0.0).rgb,
        textureSampleLevel(bloom_coarse, bloom_sampler, uv, 0.0).rgb, bloom_level.coarse_weight);
    let frame = mix(lit, glow, tonemap.params.x);
    var scale = PI * current.pre / previous.pre;
    if (bitcast<u32>(scale) & 0x7f800000u) == 0x7f800000u || !(scale > 0.0) {
        scale = PI;
    }
    return vec4<f32>(pbr_neutral(sanitise(frame * scale * tonemap.params.yzw)), 1.0);
}
