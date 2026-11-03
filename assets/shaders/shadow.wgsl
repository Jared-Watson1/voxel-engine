// The shadow cascade depth pass (D37): the visible resident chunks of each cascade, culled per
// cascade into the compacted index buffer and drawn depth only into one `Depth16Unorm` layer of
// the shadow array. The vertex stage will be the BEGIN to END section of `terrain.wgsl` (vertex
// decoding and Lengyel's secondary positions, D22), so casters match receivers at every level.
// Light space as in `shadow_sample.wgsl`.
//
// Interface commit: a stub compiled on load and on hot reload by `crates/vx_render/src/shadow.rs`
// but drawn by no pipeline yet (workstream S).

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(0.0, 0.0, 0.5, 1.0);
}
