// Histogram auto exposure (D41) after Opsenica, "Automatic Exposure Using a Luminance Histogram"
// (2019): 256 bins of log luminance over the half resolution bloom level, the mean of the 50 to
// 95 % window, partial adaptation below the mesopic threshold (`LightingParams::night_adaptation`),
// clamped to `exposure_range_ev`, adapting with the time constants of `adaptation_s`. Writes the
// `Exposure` buffer every HDR pass reads its pre-exposure from.
//
// `Exposure` matches the struct of the same name in `atmosphere.wgsl` and `Exposure` in
// `crates/vx_render/src/post.rs` (engineering rule 9), with atomic bins for the histogram.
//
// Interface commit: a stub compiled on load and on hot reload by `crates/vx_render/src/post.rs`
// but dispatched by no pipeline yet (workstream P).

struct Exposure {
    pre: f32,
    ev: f32,
    target_ev: f32,
    histogram: array<atomic<u32>, 256>,
};

@group(0) @binding(0) var<storage, read_write> exposure: Exposure;

@compute @workgroup_size(16, 16)
fn histogram(@builtin(global_invocation_id) id: vec3<u32>) {
}

@compute @workgroup_size(256)
fn adapt(@builtin(local_invocation_index) index: u32) {
}
