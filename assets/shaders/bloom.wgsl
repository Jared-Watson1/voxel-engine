// Bloom (D41) after Jimenez, "Next Generation Post Processing in Call of Duty: Advanced Warfare"
// (SIGGRAPH 2014): six levels of 13 tap downsample with a Karis average on the first level, a
// 3 x 3 tent upsample, added to the frame at `LightingParams::bloom_intensity` with no threshold,
// in `Rgba16Float`.
//
// Interface commit: a stub compiled on load and on hot reload by `crates/vx_render/src/post.rs`
// but dispatched by no pipeline yet (workstream P).

@compute @workgroup_size(8, 8)
fn downsample(@builtin(global_invocation_id) id: vec3<u32>) {
}

@compute @workgroup_size(8, 8)
fn upsample(@builtin(global_invocation_id) id: vec3<u32>) {
}
