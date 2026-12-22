// The render scale's upscale (M4.7): the tonemapped scene, rendered at `render_scale` times the
// window, written to the window with bilinear taps and an optional contrast adaptive sharpen
// after AMD FidelityFX CAS (https://github.com/GPUOpen-Effects/FidelityFX-CAS, MIT). The source
// is an sRGB texture and the target an sRGB view, so the filter runs on linear values. `Upscale`
// matches `UpscaleUniform` in `crates/vx_render/src/upscale.rs`.

struct Upscale {
    // xy: one source texel in uv. z: sharpness, 0 for plain bilinear, to 1. w: reserved.
    params: vec4<f32>,
    // xy: the target size in pixels. zw: reserved.
    output: vec4<f32>,
};

@group(0) @binding(0) var<uniform> upscale: Upscale;
@group(0) @binding(1) var scene: texture_2d<f32>;
@group(0) @binding(2) var scene_sampler: sampler;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

fn tap(uv: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(scene, scene_sampler, uv, 0.0).rgb;
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = frag.xy / upscale.output.xy;
    let c = tap(uv);
    let sharpness = upscale.params.z;
    if sharpness <= 0.0 {
        return vec4<f32>(c, 1.0);
    }
    let t = upscale.params.xy;
    let n = tap(uv + vec2<f32>(0.0, -t.y));
    let s = tap(uv + vec2<f32>(0.0, t.y));
    let w = tap(uv + vec2<f32>(-t.x, 0.0));
    let e = tap(uv + vec2<f32>(t.x, 0.0));
    let lo = min(c, min(min(n, s), min(w, e)));
    let hi = max(c, max(max(n, s), max(w, e)));
    // CAS: the sharpening weight shrinks where the neighbourhood already spans the range, so
    // edges do not ring.
    let amp = sqrt(clamp(min(lo, 1.0 - hi) / max(hi, vec3<f32>(1.0e-4)), vec3<f32>(0.0), vec3<f32>(1.0)));
    let peak = -1.0 / mix(8.0, 5.0, sharpness);
    let wt = amp * peak;
    let sharpened = (c + (n + s + w + e) * wt) / (1.0 + 4.0 * wt);
    return vec4<f32>(clamp(sharpened, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
