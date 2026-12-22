// Histogram auto exposure (D41) after Opsenica, "Automatic Exposure Using a Luminance Histogram"
// (2019-04-19, https://bruop.github.io/exposure/): 256 bins of log luminance over the half
// resolution bloom level, the mean of the 50 to 95 % window of the sorted pixels, partial
// adaptation below the mesopic threshold (`LightingParams::night_adaptation`), clamped to
// `exposure_range_ev`, adapting with the time constants of `adaptation_s`.
//
// Frame parity (D41): on a frame of parity N this pass writes `exposure` (buffer N) having read
// `previous` (buffer N - 1), whose `pre` the frame was lit with; the stored HDR is radiance times
// that `pre`, so the histogram divides it out. `pre = 2^(ev + bias)` is what the next frame's
// lighting multiplies by; the tonemap applies `pi * pre / previous.pre` (`tonemap.wgsl`).
// Luminance is in the units of the lighting (the sun's illuminance above the atmosphere is 1, a
// white Lambert surface under it has radiance 1 / pi).
//
// `Exposure` matches the struct of the same name in `atmosphere.wgsl` and `Exposure` in
// `crates/vx_render/src/post.rs` (engineering rule 9), with atomic bins for the histogram;
// `PreviousExposure` is the same layout read only. `ExposureParams` matches
// `ExposureParamsUniform` in post.rs.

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

struct ExposureParams {
    // Seconds since the previous frame.
    dt_s: f32,
    // 1 for the automatic exposure, 0 for a fixed one.
    auto_mode: f32,
    // Automatic: stops added to the metered exposure. Fixed: the exposure in stops.
    ev: f32,
    // Share of a drop below the mesopic threshold that the target follows.
    night_adaptation: f32,
    // Lowest and highest metered exposure in stops.
    range_ev: vec2<f32>,
    // Time constants in seconds: the scene brightening (the exposure falling), then darkening.
    adaptation_s: vec2<f32>,
};

@group(0) @binding(0) var<storage, read_write> exposure: Exposure;
@group(0) @binding(1) var<storage, read> previous: PreviousExposure;
@group(0) @binding(2) var<uniform> params: ExposureParams;
@group(0) @binding(3) var level: texture_2d<f32>;

const PI: f32 = 3.14159265358979;
const LUMA: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);
const BINS: u32 = 256u;
// Log2 luminance at the bottom of bin 1 and the top of bin 255: 6e-8 (below the terrain of a
// moonless night) to 6.6e4 (above the sun's disc, about 1.8e4). Bin 0 holds everything darker,
// black space included, and is left out of the mean.
const LOG2_MIN: f32 = -24.0;
const LOG2_MAX: f32 = 16.0;
// The metered window: the darkest half and the brightest 5 % of the counted pixels are left out.
const WINDOW_LOW: f32 = 0.5;
const WINDOW_HIGH: f32 = 0.95;
// Fewer counted pixels than this share of the level (a planet a few pixels wide, the frames
// before the world loads) keep the previous target.
const MIN_COUNTED_SHARE: f32 = 0.001;
// Exposed luminance the metered mean maps to, the tonemap's input: the photographic 18 % grey.
// The headless noon stand of `post.rs` (a sunlit plane under the sky) meters +0.33 EV against
// the art directed fixed exposure of +0.5 EV; to be checked on the noon valley screenshot.
const KEY: f32 = 0.18;
// Log2 luminance of the mesopic threshold: CIE 191:2010's upper limit of mesopic vision,
// 5 cd/m^2, over the luminance unit of the lighting, which is the sun's illuminance above the
// atmosphere (about 1.28e5 lux) in cd/m^2: log2(5 / 1.28e5).
const LOG2_MESOPIC: f32 = -14.64;

// Neither infinite nor NaN, tested on the bits so that no float optimisation can fold it away.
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

fn bin_log2(bin: u32) -> f32 {
    return LOG2_MIN + (f32(bin) - 0.5) / f32(BINS - 1u) * (LOG2_MAX - LOG2_MIN);
}

// The exposure that maps a mean log2 luminance to the key; below the mesopic threshold only
// `night_adaptation` of the further drop is followed, so the night stays darker than the day.
fn metered_ev(mean_log2: f32) -> f32 {
    let full = log2(KEY / PI) - mean_log2;
    let threshold = log2(KEY / PI) - LOG2_MESOPIC;
    return select(full, threshold + params.night_adaptation * (full - threshold),
        mean_log2 < LOG2_MESOPIC);
}

var<workgroup> bins: array<atomic<u32>, 256>;

// Texels of a row each invocation bins: neighbours mostly share a bin, so a run of equal bins
// costs one shared atomic instead of one per texel (a uniform sky would otherwise serialise all
// 256 invocations on one bin).
const RUN: u32 = 8u;

// One workgroup per 128 x 16 texels of the half resolution level into a shared histogram, merged
// into the frame's buffer once per bin (the frame's bins were cleared before the pass). A frame
// bins in `downsample_first` of bloom.wgsl as it stores the level, with the same mapping; this
// entry bins a level already stored (the metering tests), and the tests hold the two equal.
@compute @workgroup_size(16, 16)
fn histogram(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
) {
    atomicStore(&bins[index], 0u);
    workgroupBarrier();
    let size = textureDimensions(level);
    let pre = select(1.0, previous.pre, finite(previous.pre) && previous.pre > 0.0);
    let x0 = id.x * RUN;
    if id.y < size.y && x0 < size.x {
        var bin = 0xffffffffu;
        var count = 0u;
        for (var x = x0; x < min(x0 + RUN, size.x); x++) {
            let c = textureLoad(level, vec2<u32>(x, id.y), 0).rgb;
            let b = bin_of(dot(c, LUMA) / pre);
            if b != bin {
                if count > 0u {
                    atomicAdd(&bins[bin], count);
                }
                bin = b;
                count = 0u;
            }
            count += 1u;
        }
        atomicAdd(&bins[bin], count);
    }
    workgroupBarrier();
    let count = atomicLoad(&bins[index]);
    if count > 0u {
        atomicAdd(&exposure.histogram[index], count);
    }
}

// Inclusive prefix sums of the metered bins (bin 0 left out), then the window's weighted log2
// luminance and weight per bin, reduced to their sums.
var<workgroup> prefix: array<f32, 256>;
var<workgroup> windowed: array<vec2<f32>, 256>;

// The window mean, the metered target and the adaptation, once per frame: one invocation per bin,
// a scan and a reduction in workgroup memory (a single invocation walking the bins cost 0.09 ms).
@compute @workgroup_size(256)
fn adapt(@builtin(local_invocation_index) index: u32) {
    let n = select(f32(atomicLoad(&exposure.histogram[index])), 0.0, index == 0u);
    prefix[index] = n;
    workgroupBarrier();
    for (var offset = 1u; offset < BINS; offset <<= 1u) {
        // Hillis and Steele's scan; the index never underflows, the select drops the read.
        let add = select(0.0, prefix[max(index, offset) - offset], index >= offset);
        workgroupBarrier();
        prefix[index] += add;
        workgroupBarrier();
    }
    let counted = prefix[BINS - 1u];
    let low = WINDOW_LOW * counted;
    let high = WINDOW_HIGH * counted;
    let w = max(0.0, min(prefix[index], high) - max(prefix[index] - n, low));
    windowed[index] = vec2<f32>(w * bin_log2(index), w);
    workgroupBarrier();
    for (var stride = BINS / 2u; stride > 0u; stride >>= 1u) {
        if index < stride {
            windowed[index] += windowed[index + stride];
        }
        workgroupBarrier();
    }
    if index != 0u {
        return;
    }
    let pixels = counted + f32(atomicLoad(&exposure.histogram[0]));
    // A non finite state (never written by this pass) restarts from 0 EV rather than poisoning
    // every later frame.
    var target_ev = select(0.0, previous.target_ev, finite(previous.target_ev));
    if counted > 0.0 && counted >= MIN_COUNTED_SHARE * pixels {
        let sums = windowed[0];
        target_ev = clamp(metered_ev(sums.x / max(sums.y, 1.0e-6)), params.range_ev.x,
            params.range_ev.y);
    }
    var ev = params.ev;
    var applied = params.ev;
    if params.auto_mode > 0.5 {
        let last = select(target_ev, previous.ev, finite(previous.ev));
        // Light adaptation is faster than dark adaptation: a scene getting brighter (the
        // exposure falling) follows the first time constant, a darkening one the second.
        let tau = select(params.adaptation_s.y, params.adaptation_s.x, target_ev < last);
        ev = last + (target_ev - last) * (1.0 - exp(-max(params.dt_s, 0.0) / tau));
        applied = ev + params.ev;
    }
    exposure.pre = exp2(applied);
    exposure.ev = ev;
    exposure.target_ev = target_ev;
}
