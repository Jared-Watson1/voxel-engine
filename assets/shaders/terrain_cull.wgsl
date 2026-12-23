// Culling and index compaction for the pooled terrain (D10, D19, D22, D23). Pass `cull` tests one
// chunk per thread against the frustum and the planet's horizon and appends the visible ones to
// a list; pass `compact` copies each visible chunk's regular indices and the transition ranges of
// its masked faces, rebased by its vertex base, into one contiguous index buffer that a single
// indexed indirect draw consumes. Units are metres; positions are relative to the camera.
//
// `Frame` and `ChunkEntry` repeat the definitions in `terrain.wgsl`; `Counters` and `CullView`
// match `Counters` and `CullView` in `crates/vx_render/src/cull.rs` (engineering rule 9).
//
// The view culled against is a `CullView` bound at a dynamic offset: the main view at the first
// slot, each shadow cascade at its own (D37), so one pipeline serves every view. The planes in
// `Frame` are the main view's and are not read here. A cascade's view turns the horizon test
// off (casters behind the horizon still shadow what the camera sees), may keep only the even or
// odd chunk slots, and may add planes that keep only the casters of the receivers it serves.

struct Frame {
    view_proj: mat4x4<f32>,
    planes: array<vec4<f32>, 6>,
    // xyz: camera position relative to the render origin. w: material tile length.
    camera_offset_m: vec4<f32>,
    // xyz: planet centre relative to the camera. w: occluder radius (0 disables the horizon test).
    planet: vec4<f32>,
    slot_count: u32,
    zero: u32,
    pad0: u32,
    pad1: u32,
};

struct ChunkEntry {
    offset_m: vec3<f32>,
    vertex_base: u32,
    texture_phase_m: vec3<f32>,
    index_base: u32,
    regular_count: u32,
    // Face 2k in the low 16 bits of element k, face 2k + 1 in the high 16 bits.
    transition_counts: array<u32, 3>,
    voxel_size_m: f32,
    // Bit 0: visible. Bits 8 to 13: transition mask, bit `8 + face`.
    flags: u32,
    pad0: u32,
    pad1: u32,
};

// Indexed indirect draw arguments followed by the indirect dispatch arguments of the compact
// pass, so one buffer feeds both and one copy reads both back.
struct Counters {
    index_count: atomic<u32>,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
    group_count_x: atomic<u32>,
    group_count_y: u32,
    group_count_z: u32,
};

struct Visible {
    slot: u32,
    // First index of the chunk in the compacted buffer.
    dst: u32,
};

// One view the cull pass tests the chunks against.
struct CullView {
    // Planes as (normal, distance), inside positive: the frustum or light box, then for a shadow
    // cascade the planes that bound its casters to its receivers; unused planes always pass.
    planes: array<vec4<f32>, VIEW_PLANES>,
    // x: 1 when the horizon test applies (the main view), 0 for a shadow cascade. y and z: with
    // y above 1 only the slots s with s % y == z, a part of the far cascade's back layer (D37).
    // w: for the main view the slot of the crossfade's list (M4.8 S), else 0.
    flags: vec4<u32>,
    // x: the view's slot, which picks its counters and visible list. y: first index of its
    // region of the compacted buffer. z: indices the region holds. w: for the main view the
    // indices of the crossfade's list after its region (M4.8 S), else 0.
    region: vec4<u32>,
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> chunks: array<ChunkEntry>;
@group(0) @binding(2) var<storage, read_write> visible: array<Visible>;
// One per view slot, the main view's first.
@group(1) @binding(0) var<storage, read_write> counters: array<Counters>;
@group(1) @binding(1) var<uniform> cull_view: CullView;
@group(2) @binding(0) var<storage, read> index_pool: array<u32>;
@group(2) @binding(1) var<storage, read_write> compacted: array<u32>;

// Entries of one view's visible list (crates/vx_render/src/cull.rs MAX_SLOTS); the lists of the
// view slots follow each other in `visible`.
const VISIBLE_PER_VIEW: u32 = 65535u;

// crates/vx_render/src/cull.rs VIEW_PLANES.
const VIEW_PLANES: u32 = 12u;
const CULL_WORKGROUP_SIZE: u32 = 64u;
const COMPACT_WORKGROUP_SIZE: u32 = 256u;
const FLAG_VISIBLE: u32 = 1u;
// BEGIN S (M4.8)
// crates/vx_render/src/terrain.rs FLAG_FADING and FLAG_FADE_OUT.
const FLAG_FADING: u32 = 2u;
const FLAG_FADE_OUT: u32 = 4u;
// END S
const CHUNK_MASK_SHIFT: u32 = 8u;
const CHUNK_VOXELS: f32 = 32.0;
// Relative slack on both horizon inequalities so f32 rounding never culls a chunk on the limb.
const HORIZON_MARGIN: f32 = 1.0e-4;

fn transition_count(chunk: ChunkEntry, face: u32) -> u32 {
    return (chunk.transition_counts[face >> 1u] >> (16u * (face & 1u))) & 0xffffu;
}

fn chunk_mask(chunk: ChunkEntry) -> u32 {
    return (chunk.flags >> CHUNK_MASK_SHIFT) & 0x3fu;
}

// Positive vertex test: the corner furthest along the plane normal is outside only when the
// whole box is. A box straddling a plane passes.
fn aabb_inside(min_m: vec3<f32>, max_m: vec3<f32>) -> bool {
    for (var i = 0u; i < VIEW_PLANES; i++) {
        let plane = cull_view.planes[i];
        let corner = select(min_m, max_m, plane.xyz > vec3<f32>(0.0));
        if dot(plane.xyz, corner) + plane.w < 0.0 {
            return false;
        }
    }
    return true;
}

// Horizon culling against the occluder sphere (centre c, radius r) seen from the camera at the
// origin (Cozzi, "Horizon culling", cesium.com 2013). With h^2 = |c|^2 - r^2 a point p is behind
// the sphere when it lies past the horizon plane, p.c > h^2, and inside the tangent cone,
// (p.c)^2 > h^2 |p|^2. The hidden region is the intersection of a convex cone and a half space,
// so a box is hidden when all eight corners are. Vectors are scaled by 1/|c| so the squares stay
// near 1 at any distance.
fn horizon_hidden(min_m: vec3<f32>, max_m: vec3<f32>) -> bool {
    let r = frame.planet.w;
    let d = length(frame.planet.xyz);
    if r <= 0.0 || d <= r {
        return false;
    }
    let inv_d = 1.0 / d;
    let c = frame.planet.xyz * inv_d;
    let rs = r * inv_d;
    let h2 = (1.0 - rs) * (1.0 + rs);
    let plane = h2 * (1.0 + HORIZON_MARGIN);
    for (var i = 0u; i < 8u; i++) {
        let pick = vec3<bool>((i & 1u) != 0u, (i & 2u) != 0u, (i & 4u) != 0u);
        let p = select(min_m, max_m, pick) * inv_d;
        let pc = dot(p, c);
        if pc <= plane || pc * pc <= plane * dot(p, p) {
            return false;
        }
    }
    return true;
}

// `Counters::RESET` in `crates/vx_render/src/cull.rs` for the view's counters, with the first
// index at the view's region: no indices, one instance, one workgroup row. Dispatched before
// each view's cull, so views culled in one encoder each start from an empty list (D37).
@compute @workgroup_size(1)
fn reset() {
    let v = cull_view.region.x;
    atomicStore(&counters[v].index_count, 0u);
    counters[v].instance_count = 1u;
    counters[v].first_index = cull_view.region.y;
    counters[v].base_vertex = 0;
    counters[v].first_instance = 0u;
    atomicStore(&counters[v].group_count_x, 0u);
    counters[v].group_count_y = 1u;
    counters[v].group_count_z = 1u;
}

@compute @workgroup_size(CULL_WORKGROUP_SIZE)
fn cull(@builtin(global_invocation_id) id: vec3<u32>) {
    let slot = id.x;
    if slot >= frame.slot_count {
        return;
    }
    let parts = cull_view.flags.y;
    if parts > 1u && slot % parts != cull_view.flags.z {
        return;
    }
    let chunk = chunks[slot];
    if (chunk.flags & FLAG_VISIBLE) == 0u {
        return;
    }
    let mask = chunk_mask(chunk);
    var count = chunk.regular_count;
    for (var face = 0u; face < 6u; face++) {
        if (mask & (1u << face)) != 0u {
            count += transition_count(chunk, face);
        }
    }
    if count == 0u {
        return;
    }
    let min_m = chunk.offset_m - frame.camera_offset_m.xyz;
    let max_m = min_m + vec3<f32>(CHUNK_VOXELS * chunk.voxel_size_m);
    if !aabb_inside(min_m, max_m) {
        return;
    }
    if cull_view.flags.x != 0u && horizon_hidden(min_m, max_m) {
        return;
    }
    // BEGIN S (M4.8)
    // The main view sends the chunks of a level change crossfade to their own list (slot
    // `flags.w`, `region.w` indices after the main region), drawn with the discarding pipeline.
    // A full list clamps like a cascade's region and the chunk falls back to the main list.
    // In a shadow cascade only the incoming side casts, so no surface is shadowed by the
    // other level's copy of itself.
    let split = cull_view.flags.w;
    if split == 0u && (chunk.flags & FLAG_FADE_OUT) != 0u {
        return;
    }
    if split != 0u && (chunk.flags & FLAG_FADING) != 0u {
        let fade_dst = atomicAdd(&counters[split].index_count, count);
        let fade_end = cull_view.region.w;
        if fade_dst + count <= fade_end {
            let f = atomicAdd(&counters[split].group_count_x, 1u);
            visible[split * VISIBLE_PER_VIEW + f] =
                Visible(slot, cull_view.region.y + cull_view.region.z + fade_dst);
            return;
        }
        if fade_dst <= fade_end {
            atomicMin(&counters[split].index_count, fade_dst);
        }
    }
    // END S
    let view = cull_view.region.x;
    let dst = atomicAdd(&counters[view].index_count, count);
    // A cascade's region holds a quarter of the index pool and casters past its end are dropped
    // (D37). Reserved ranges are never handed back, so in the order of the adds they tile the
    // counter from 0. The one range that crosses the end (starting at or before it, ending past
    // it) clamps the count back to its own start, the last end that fit. While the count is past
    // the end every add starts past it too and drops without clamping, so no range is reserved
    // twice; after the clamp the adds tile on from that start. The drawn count is therefore
    // always the end of a run of written ranges from the region's start, with no unwritten gap
    // (D19), which handing an overflowing range back with a subtraction could leave when a later
    // range had already been reserved past it. The main view's region is the whole pool, which
    // the visible chunks never exceed.
    let end = cull_view.region.z;
    if dst + count > end {
        if dst <= end {
            atomicMin(&counters[view].index_count, dst);
        }
        return;
    }
    let v = atomicAdd(&counters[view].group_count_x, 1u);
    visible[view * VISIBLE_PER_VIEW + v] = Visible(slot, cull_view.region.y + dst);
}

fn copy_range(src: u32, dst: u32, count: u32, vertex_base: u32, lane: u32) {
    for (var i = lane; i < count; i += COMPACT_WORKGROUP_SIZE) {
        compacted[dst + i] = index_pool[src + i] + vertex_base;
    }
}

// One workgroup per visible chunk; the threads stride over the regular range, then over each
// masked face's transition range. In the pool the ranges follow each other in face order.
@compute @workgroup_size(COMPACT_WORKGROUP_SIZE)
fn compact(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let entry = visible[cull_view.region.x * VISIBLE_PER_VIEW + group.x];
    let chunk = chunks[entry.slot];
    let mask = chunk_mask(chunk);
    copy_range(chunk.index_base, entry.dst, chunk.regular_count, chunk.vertex_base, lane);
    var src = chunk.index_base + chunk.regular_count;
    var dst = entry.dst + chunk.regular_count;
    for (var face = 0u; face < 6u; face++) {
        let count = transition_count(chunk, face);
        if (mask & (1u << face)) != 0u {
            copy_range(src, dst, count, chunk.vertex_base, lane);
            dst += count;
        }
        src += count;
    }
}
