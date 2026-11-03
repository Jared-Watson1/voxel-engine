// Half resolution ground truth ambient occlusion (D40), to be ported from XeGTAO (MIT,
// https://github.com/GameTechDev/XeGTAO) after Jimenez et al. 2016: the view depth with four
// mips, two slices of two steps per side within `LightingParams::ao_radius_m`, a 5 x 5 depth
// aware denoise, read by `ao_sample.wgsl` with a bilateral upsample.
//
// Interface commit: a stub compiled on load and on hot reload by `crates/vx_render/src/ao.rs`
// but dispatched by no pipeline yet (workstream A).

@compute @workgroup_size(8, 8)
fn ao_main(@builtin(global_invocation_id) id: vec3<u32>) {
}
