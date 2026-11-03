// The shadow cascade depth pass (D37): the visible resident chunks of each cascade, culled per
// cascade into the compacted index buffer (`terrain_cull.wgsl`) and drawn depth only into one
// `Depth16Unorm` layer of the shadow array. The vertex stage is the terrain's: the BEGIN to END
// section below is a byte for byte copy of the one in `terrain.wgsl` (vertex decoding and
// Lengyel's secondary positions, D22), checked by a test in `crates/vx_render/src/shadow.rs`, and
// `vs_main` places vertices exactly as the terrain's `vs_main` does (D23), so casters match
// receivers at every level and on every transition face.
//
// Light space as in `shadow_sample.wgsl`: right handed, w towards the light, orthographic depth 0
// on the light's side of the cascade's bounding sphere to 1 on the far side, `LessEqual`. Casters
// between the light and the near plane keep their occlusion: with `Features::DEPTH_CLIP_CONTROL`
// the pipeline leaves depth unclipped and the rasteriser clamps it to 0; without the feature
// `PANCAKE` is set and the vertex stage clamps depth at 0 itself (pancaking). A long triangle
// crossing the near plane then drags its depth towards 0; the renderer moves the near plane a
// margin in front of the sphere in that path (`crates/vx_render/src/shadow.rs`), so the dragged
// depths stay off receivers.
//
// `Frame`, `PackedVertex` and `ChunkEntry` repeat the definitions in `terrain.wgsl`; `PassView`
// matches `PassView` in `crates/vx_render/src/shadow.rs` (engineering rule 9).

struct Frame {
    view_proj: mat4x4<f32>,
    planes: array<vec4<f32>, 6>,
    // xyz: camera position relative to the render origin. w: material tile length.
    camera_offset_m: vec4<f32>,
    // xyz: planet centre relative to the camera. w: occluder radius.
    planet: vec4<f32>,
    slot_count: u32,
    // Always 0; see `rounded`.
    zero: u32,
    pad0: u32,
    pad1: u32,
};

struct PackedVertex {
    words: vec4<u32>,
};

struct ChunkEntry {
    offset_m: vec3<f32>,
    vertex_base: u32,
    texture_phase_m: vec3<f32>,
    index_base: u32,
    regular_count: u32,
    transition_counts: array<u32, 3>,
    voxel_size_m: f32,
    // Bit 0: visible. Bits 8 to 13: transition mask, bit `8 + face`.
    flags: u32,
    pad0: u32,
    pad1: u32,
};

// One cascade render, bound at a dynamic offset per pass.
struct PassView {
    // Camera relative metres to the layer's light clip space.
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> vertices: array<PackedVertex>;
@group(0) @binding(2) var<storage, read> chunks: array<ChunkEntry>;
@group(1) @binding(0) var<uniform> pass_view: PassView;

const CHUNK_MASK_SHIFT: u32 = 8u;
// Set where the device has no unclipped depth: depth is clamped at 0 per vertex instead.
override PANCAKE: bool = false;
// The M4 measurement gate's vertex only variant (`VX_SHADOW_GATE=vertex`): every vertex is
// computed in full, then moved to the centre by a uniform zero the compiler cannot fold, so
// every triangle has no area and nothing is rasterised.
override GATE_VERTEX_ONLY: bool = false;

// BEGIN vertex decoding and secondary position
// Everything between the BEGIN and END markers is also compiled on its own by the parity test in
// `crates/vx_render/src/terrain.rs`, which checks it bit for bit against
// `vx_core::mesh::secondary_position_voxels`.

const POSITION_UNITS_PER_VOXEL: f32 = 1024.0;
// vx_core::mesh::FLAG_TRANSITION_FULL_RES, in the high half of word 3.
const FLAG_TRANSITION_FULL_RES: u32 = 1u;
// vx_core::mesh::TRANSITION_WIDTH_CELLS.
const TRANSITION_WIDTH_CELLS: f32 = 0.5;
// CHUNK_SIZE in voxels.
const CHUNK_VOXELS: f32 = 32.0;

// Chunk local position in voxels. Exact: a u16 divided by a power of two.
fn unpack_position_voxels(v: vec4<u32>) -> vec3<f32> {
    let units = vec3<f32>(f32(v.x & 0xffffu), f32(v.x >> 16u), f32(v.y & 0xffffu));
    return units / POSITION_UNITS_PER_VOXEL;
}

// Byte `shift` to `shift + 7` of `word` as a two's complement value in -127 to 127, scaled to
// -1 to 1. The arithmetic right shift sign extends, which is what `i8 as f32` does on the CPU.
fn snorm8(word: u32, shift: u32) -> f32 {
    return f32(bitcast<i32>(word << (24u - shift)) >> 24u) / 127.0;
}

// Mirrors vx_core::mesh::decode_octahedral, including the wrap of the lower hemisphere.
fn octahedral_wrap(v: vec2<f32>) -> vec2<f32> {
    let sign = vec2<f32>(select(-1.0, 1.0, v.x >= 0.0), select(-1.0, 1.0, v.y >= 0.0));
    return (1.0 - abs(v.yx)) * sign;
}

fn unpack_normal(v: vec4<u32>) -> vec3<f32> {
    let e = vec2<f32>(snorm8(v.y, 16u), snorm8(v.y, 24u));
    let z = 1.0 - abs(e.x) - abs(e.y);
    var xy = e;
    if z < 0.0 {
        xy = octahedral_wrap(e);
    }
    return normalize(vec3<f32>(xy, z));
}

fn vertex_flags(v: vec4<u32>) -> u32 {
    return v.w >> 16u;
}

// Rounds `x` to f32 where it stands. Metal compiles with fast math, which fuses a multiply and
// an add into one rounding and reorders sums; OR-ing in `zero`, a uniform that is always 0 and
// that the compiler cannot fold, turns the value opaque so neither happens across it.
fn rounded(x: f32, zero: u32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) | zero);
}

// Mirror of vx_core::mesh::secondary_position_voxels: the same operations in the same order, f32
// throughout, exact comparisons against 0 and 32 (D22). `mask` holds bit `face` for each face
// whose neighbour is drawn one level finer; `zero` must be 0 (see `rounded`). The dot product is
// spelled out in glam's order and every rounding of the reference happens here too, so the result
// matches the reference bit for bit.
fn secondary_position_voxels(
    p: vec3<f32>,
    n: vec3<f32>,
    flags: u32,
    mask: u32,
    zero: u32,
) -> vec3<f32> {
    if mask == 0u || (flags & FLAG_TRANSITION_FULL_RES) != 0u {
        return p;
    }
    var delta = vec3<f32>(0.0);
    for (var axis = 0u; axis < 3u; axis++) {
        let low = (mask & (1u << (2u * axis))) != 0u;
        let high = (mask & (1u << (2u * axis + 1u))) != 0u;
        let c = p[axis];
        if (c == 0.0 && !low) || (c == CHUNK_VOXELS && !high) {
            return p;
        }
        if low && c < 1.0 {
            delta[axis] = (1.0 - c) * TRANSITION_WIDTH_CELLS;
        } else if high && c > CHUNK_VOXELS - 1.0 {
            delta[axis] = (CHUNK_VOXELS - 1.0 - c) * TRANSITION_WIDTH_CELLS;
        }
    }
    if all(delta == vec3<f32>(0.0)) {
        return p;
    }
    let xy = rounded(rounded(n.x * delta.x, zero) + rounded(n.y * delta.y, zero), zero);
    let along = rounded(xy + rounded(n.z * delta.z, zero), zero);
    var shift = vec3<f32>(0.0);
    for (var axis = 0u; axis < 3u; axis++) {
        shift[axis] = rounded(delta[axis] - rounded(n[axis] * along, zero), zero);
    }
    return p + shift;
}
// END vertex decoding and secondary position

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let v = vertices[vi].words;
    let chunk = chunks[v.w & 0xffffu];
    let normal = unpack_normal(v);
    let mask = (chunk.flags >> CHUNK_MASK_SHIFT) & 0x3fu;
    let local_voxels =
        secondary_position_voxels(unpack_position_voxels(v), normal, vertex_flags(v), mask, frame.zero);
    let local_m = local_voxels * chunk.voxel_size_m;
    // As in `terrain.wgsl`: rounded where it stands, so a vertex shared by two chunks gets the
    // same bits from both (D23).
    let z = frame.zero;
    let world_m = local_m + chunk.offset_m;
    let anchored_m = vec3<f32>(rounded(world_m.x, z), rounded(world_m.y, z), rounded(world_m.z, z));
    let relative_m = anchored_m - frame.camera_offset_m.xyz;
    var clip = pass_view.view_proj * vec4<f32>(relative_m, 1.0);
    if PANCAKE {
        // Orthographic, so w is 1 and the clamp is in depth units.
        clip.z = max(clip.z, 0.0);
    }
    if GATE_VERTEX_ONLY {
        clip = vec4<f32>(clip.xy * f32(frame.zero), clip.zw);
    }
    return clip;
}
