// River strips (D33): flat quads along the river splines at the river level, drawn depth only
// into the river depth target, one draw per visible mesh with the placement slot as the first
// instance. Positions are `(local + offset) - camera_offset` as in `terrain.wgsl`, all relative
// to the floating render origin or the camera (D4, D23). No fragment stage: the water pass reads
// the depth and shades the surface.
//
// Layouts match `RiverFrameUniform` and `PlacementEntry` in `crates/vx_render/src/river.rs`
// (engineering rule 9).

struct RiverFrame {
    // Projection times the rotation only view matrix (reverse-Z, infinite far plane).
    view_proj: mat4x4<f32>,
    // xyz: camera position relative to the render origin. w: unused.
    camera_offset_m: vec4<f32>,
};

struct Placement {
    // Mesh origin relative to the render origin.
    offset_m: vec3<f32>,
    // Bounding radius around the origin, for the caller's culling.
    radius_m: f32,
};

@group(0) @binding(0) var<uniform> river: RiverFrame;
@group(0) @binding(1) var<storage, read> placements: array<Placement>;

@vertex
fn vs_main(
    @location(0) position_m: vec3<f32>,
    @builtin(instance_index) slot: u32,
) -> @builtin(position) vec4<f32> {
    let p = (position_m + placements[slot].offset_m) - river.camera_offset_m.xyz;
    return river.view_proj * vec4<f32>(p, 1.0);
}
