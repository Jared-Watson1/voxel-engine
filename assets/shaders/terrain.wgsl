// Pooled terrain with vertex pulling and triplanar materials (D10, D14, D19) into the G-buffer
// (D25), with per chunk scale, placements relative to the render origin (D23) and Lengyel's
// secondary positions on faces next to a finer level (D22). Vertices arrive packed (vx_core::mesh)
// and chunk local; the chunk table supplies each chunk's offset from the render origin and the
// frame uniform the camera's, so no world position ever reaches this shader (D4). Units are
// metres unless a name says voxels. Lighting happens in lighting.wgsl; the fragment stage writes
// the material model of D39 into the G-buffer: albedo with the GGX roughness in alpha, the normal
// with the cavity in w.
//
// The struct layouts match `FrameUniform`, `PackedVertex` and `ChunkEntry` in
// `crates/vx_render/src/terrain.rs` and `Materials` in `crates/vx_render/src/materials.rs`
// (engineering rule 9), and the first three are repeated in `terrain_cull.wgsl`.

struct Frame {
    // Projection times the rotation only view matrix (reverse-Z, infinite far plane).
    view_proj: mat4x4<f32>,
    // Frustum planes in the camera relative frame as (normal, distance); inside is positive.
    planes: array<vec4<f32>, 6>,
    // xyz: camera position relative to the render origin. w: material tile length.
    camera_offset_m: vec4<f32>,
    // xyz: planet centre relative to the camera. w: occluder radius (0 disables the horizon test).
    planet: vec4<f32>,
    // Entries in the chunk table this frame.
    slot_count: u32,
    // Always 0; see `rounded`.
    zero: u32,
    pad0: u32,
    pad1: u32,
};

// Four u32 words, bit layout documented in vx_core::mesh.
struct PackedVertex {
    words: vec4<u32>,
};

// 64 bytes (D23).
struct ChunkEntry {
    // Chunk origin relative to the render origin.
    offset_m: vec3<f32>,
    vertex_base: u32,
    // Chunk origin modulo the material tile length.
    texture_phase_m: vec3<f32>,
    index_base: u32,
    regular_count: u32,
    // Index counts of the six transition ranges as u16 pairs: face 2k in the low half of
    // element k, face 2k + 1 in the high half.
    transition_counts: array<u32, 3>,
    voxel_size_m: f32,
    // Bit 0: visible. Bits 8 to 13: transition mask, bit `8 + face`.
    flags: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> vertices: array<PackedVertex>;
@group(0) @binding(2) var<storage, read> chunks: array<ChunkEntry>;
// Per material id (D39): the GGX roughness of id `i` is `roughness[i / 4][i % 4]`, from
// `MaterialTextures::roughness` (`vx_worldgen::material_roughness`).
struct Materials {
    roughness: array<vec4<f32>, 4>,
    // LightingParams::albedo_variation: strength of the macro variation of the ground albedo
    // (D49); 0 skips it.
    variation: f32,
    // LightingParams::detail_normal_strength: weight of the bump the cavity adds to the normal
    // (D49); 0 skips it.
    detail_normal: f32,
};

// RGB: albedo. A: openness, 1 on open surface and lower in the small scale hollows the
// procedural recipes draw (D39); the G-buffer stores one minus it as the cavity.
@group(1) @binding(0) var material_albedo: texture_2d_array<f32>;
@group(1) @binding(1) var material_sampler: sampler;
@group(1) @binding(2) var<uniform> materials: Materials;

const TRIPLANAR_SHARPNESS: f32 = 4.0;
const CHUNK_MASK_SHIFT: u32 = 8u;
// Highest material id with a weight varying: vx_render::TERRAIN_MATERIAL_IDS minus one. Ids 13 to
// 15 are free (D34); a vertex carrying one blends it as id 12, the layer the texture lookup clamps
// it to anyway.
const MAX_WEIGHTED_ID: u32 = 12u;
// Bit `id` set for the ground materials the macro variation tints (D49): soil 2, grass 3, sand 4,
// gravel 7, dry grass 9 and tundra 10.
const GROUND_MASK: u32 = 1692u;
// Metres of one cell of the two value noise octaves of the variation and the cells per period of
// the world: vx_render::VARIATION_PERIOD_M (30,000 m) is 100 and 1,000 cells, so the pattern
// repeats seamlessly across a rebase of the render origin.
const VARIATION_COARSE_M: f32 = 300.0;
const VARIATION_FINE_M: f32 = 30.0;
const VARIATION_COARSE_CELLS: i32 = 100;
const VARIATION_FINE_CELLS: i32 = 1000;
// vx_render::VARIATION_PERIOD_M over 2^21: the unit of the packed chunk phase.
const VARIATION_PHASE_UNIT_M: f32 = 30000.0 / 2097152.0;

// vx_core::mesh::GROUND_TINT_SHIFT (24) and the shift of the warmth class above the six moisture
// bits (30): the moisture in bits 24 to 29 and the warmth in bits 30 and 31 of word 3.
const GROUND_MOISTURE_SHIFT: u32 = 24u;
const GROUND_WARMTH_SHIFT: u32 = 30u;

// Ground tint (D58): multipliers of the linear albedo of a ground material that move its mean
// colour to the dry, middle, wet and marsh stops (sRGB targets over the recipe bases in
// vx_worldgen::textures: grass 80 146 44, dry grass 166 156 66, tundra 116 132 98). The stops sit
// at moisture 0.15, 0.5, 0.85 and 1.0.
const GRASS_DRY: vec3<f32> = vec3<f32>(3.372, 0.884, 1.794);
const GRASS_MID: vec3<f32> = vec3<f32>(1.216, 0.941, 1.0);
const GRASS_WET: vec3<f32> = vec3<f32>(0.368, 0.63, 0.7);
const GRASS_MARSH: vec3<f32> = vec3<f32>(0.22, 0.372, 0.635);
const DRY_DRY: vec3<f32> = vec3<f32>(1.448, 1.241, 1.964);
const DRY_MID: vec3<f32> = vec3<f32>(0.8, 0.917, 0.941);
const DRY_WET: vec3<f32> = vec3<f32>(0.281, 0.764, 0.585);
const DRY_MARSH: vec3<f32> = vec3<f32>(0.078, 0.416, 0.356);
const TUNDRA_DRY: vec3<f32> = vec3<f32>(1.321, 0.904, 1.0);
const TUNDRA_MID: vec3<f32> = vec3<f32>(0.893, 0.936, 0.837);
const TUNDRA_WET: vec3<f32> = vec3<f32>(0.414, 0.65, 0.473);
const TUNDRA_MARSH: vec3<f32> = vec3<f32>(0.226, 0.443, 0.324);
// Warmth multipliers at class 0 (cold, boreal) and 1 (hot, tropical); the middle is neutral.
const WARMTH_COLD: vec3<f32> = vec3<f32>(0.92, 0.98, 1.1);
const WARMTH_HOT: vec3<f32> = vec3<f32>(1.08, 1.02, 0.88);

fn tint_stops(dry: vec3<f32>, mid: vec3<f32>, wet: vec3<f32>, marsh: vec3<f32>, m: f32) -> vec3<f32> {
    var t = mix(dry, mid, smoothstep(0.15, 0.5, m));
    t = mix(t, wet, smoothstep(0.5, 0.85, m));
    return mix(t, marsh, smoothstep(0.85, 1.0, m));
}

// The albedo multiplier of material `id` at ground moisture `m` and warmth `w` (0 to 1). Only
// the ground materials change: soil 2 darkens when wet, grass 3, dry grass 9 and tundra 10 follow
// the stops. Moisture 0 and warmth 0.5 are not neutral: a vertex without a tint reads as dry
// ground, which the blend never leaves (it sets every land vertex).
fn ground_tint(id: u32, m: f32, w: f32) -> vec3<f32> {
    var t = vec3<f32>(1.0);
    if id == 3u {
        t = tint_stops(GRASS_DRY, GRASS_MID, GRASS_WET, GRASS_MARSH, m);
    } else if id == 9u {
        t = tint_stops(DRY_DRY, DRY_MID, DRY_WET, DRY_MARSH, m);
    } else if id == 10u {
        t = tint_stops(TUNDRA_DRY, TUNDRA_MID, TUNDRA_WET, TUNDRA_MARSH, m);
    } else if id == 2u {
        return vec3<f32>(1.0 - 0.35 * m);
    } else {
        return t;
    }
    let warm = select(mix(WARMTH_COLD, vec3<f32>(1.0), w * 2.0), mix(vec3<f32>(1.0), WARMTH_HOT, w * 2.0 - 1.0), w > 0.5);
    return t * warm;
}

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

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
    // Displaced chunk local position plus the chunk's texture phase: periodic in the tile length
    // and independent of the camera and the render origin.
    @location(1) triplanar_m: vec3<f32>,
    // One weight per material id (0 to 12), so interpolation across a triangle blends
    // materials, never slots: a slot that is empty on one vertex and soil on another would
    // otherwise interpolate a weight onto whichever id the provoking vertex holds. The free ids
    // 13 to 15 have neither a varying nor a loop step: together the three unused weights and
    // their steps cost about 1 ms of this pass in the M3 flight on the M1, mostly in the fragment
    // stage (the varyings alone measured about 0.25 ms).
    @location(2) weights0: vec4<f32>,
    @location(3) weights1: vec4<f32>,
    @location(4) weights2: vec4<f32>,
    // x: the weight of id 12. y: the ground moisture 0 to 1 and z: the warmth class 0 to 1 of the
    // vertex's ground tint (D58, word 3 bits 24 to 31).
    @location(5) weight12_tint: vec3<f32>,
    // Position modulo the variation period: the chunk's packed phase plus the chunk local
    // position, so the pattern is the same whatever the render origin (D49).
    @location(6) world_phase_m: vec3<f32>,
    // The coarse octave of the variation at the vertex, interpolated across the triangle, in
    // chunks of voxels up to `VARIATION_VERTEX_VOXEL_M`; `VARIATION_PER_PIXEL` in coarser chunks,
    // where the fragment stage evaluates the octave (D49).
    @location(7) variation_coarse: f32,
};

// Largest voxel size whose chunks take the coarse octave per vertex. Linear interpolation of a
// 300 m wave over a 16 m edge is off by at most (2 pi 16 / 300)^2 / 8 = 1.4 % of the octave,
// 0.1 % of the albedo, so a level border shows no step; coarser chunks would undersample the
// wave and step against their finer neighbours (rule 6).
const VARIATION_VERTEX_VOXEL_M: f32 = 16.0;
// Marks a chunk whose coarse octave is evaluated per pixel; the octave itself lies in -1 to 1.
const VARIATION_PER_PIXEL: f32 = 2.0;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOut {
    let v = vertices[vi].words;
    let chunk = chunks[v.w & 0xffffu];
    let normal = unpack_normal(v);
    let mask = (chunk.flags >> CHUNK_MASK_SHIFT) & 0x3fu;
    let local_voxels =
        secondary_position_voxels(unpack_position_voxels(v), normal, vertex_flags(v), mask, frame.zero);
    let local_m = local_voxels * chunk.voxel_size_m;
    // Both terms stay within the rebase distance plus the chunk's distance from the camera (D23).
    // The position relative to the render origin is rounded where it stands: with the origin on
    // the voxel grid that sum is exact, so a vertex shared by two chunks of different levels gets
    // the same bits from both, and fast math must not fold the camera offset into it first.
    let z = frame.zero;
    let world_m = local_m + chunk.offset_m;
    let anchored_m = vec3<f32>(rounded(world_m.x, z), rounded(world_m.y, z), rounded(world_m.z, z));
    let relative_m = anchored_m - frame.camera_offset_m.xyz;

    var out: VertexOut;
    out.clip = frame.view_proj * vec4<f32>(relative_m, 1.0);
    out.normal = normal;
    out.triplanar_m = local_m + chunk.texture_phase_m;
    // Three 21 bit fractions of the variation period: x in pad0, y in pad1, z split across the
    // high bits of both (vx_render::pack_variation_phase).
    let phase_units = vec3<f32>(
        f32(chunk.pad0 & 0x1fffffu),
        f32(chunk.pad1 & 0x1fffffu),
        f32((chunk.pad0 >> 21u) | ((chunk.pad1 >> 21u) << 11u)),
    );
    out.world_phase_m = local_m + phase_units * VARIATION_PHASE_UNIT_M;
    out.variation_coarse = VARIATION_PER_PIXEL;
    if chunk.voxel_size_m <= VARIATION_VERTEX_VOXEL_M {
        out.variation_coarse =
            value_noise(out.world_phase_m / VARIATION_COARSE_M, VARIATION_COARSE_CELLS);
    }
    var w = array<f32, 13>();
    for (var i = 0u; i < 4u; i++) {
        let id = min((v.z >> (4u * i)) & 0xfu, MAX_WEIGHTED_ID);
        w[id] += f32((v.z >> (16u + 4u * i)) & 0xfu);
    }
    out.weights0 = vec4<f32>(w[0], w[1], w[2], w[3]);
    out.weights1 = vec4<f32>(w[4], w[5], w[6], w[7]);
    out.weights2 = vec4<f32>(w[8], w[9], w[10], w[11]);
    out.weight12_tint = vec3<f32>(
        w[12],
        f32((v.w >> GROUND_MOISTURE_SHIFT) & 0x3fu) / 63.0,
        f32(v.w >> GROUND_WARMTH_SHIFT) / 3.0,
    );
    return out;
}

// Explicit gradients let the samples sit inside per slot branches, which textureSample forbids
// because it needs uniform control flow for its implicit derivatives. A projection is sampled only
// where its blend weight is above 0; written this way the pass measured about 0.3 ms faster in the
// M3 flight on the M1 than with three unconditional samples summed at the end. Returns the albedo
// and the openness of the alpha, which the same samples fetch.
fn triplanar(layer: u32, p: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, blend: vec3<f32>) -> vec4<f32> {
    let l = min(layer, textureNumLayers(material_albedo) - 1u);
    var c = vec4<f32>(0.0);
    if blend.x > 0.0 {
        c += textureSampleGrad(material_albedo, material_sampler, p.zy, l, dx.zy, dy.zy) * blend.x;
    }
    if blend.y > 0.0 {
        c += textureSampleGrad(material_albedo, material_sampler, p.xz, l, dx.xz, dy.xz) * blend.y;
    }
    if blend.z > 0.0 {
        c += textureSampleGrad(material_albedo, material_sampler, p.xy, l, dx.xy, dy.xy) * blend.z;
    }
    return c;
}

// Integer hash of a lattice cell to -1 to 1.
fn cell_hash(c: vec3<i32>) -> f32 {
    var h = bitcast<u32>(c.x) * 0x8da6b343u ^ bitcast<u32>(c.y) * 0xd8163841u
        ^ bitcast<u32>(c.z) * 0xcb1ab31fu;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    h = h ^ (h >> 16u);
    return f32(h >> 8u) / 8388608.0 - 1.0;
}

fn wrap_cell(i: i32, cells: i32) -> i32 {
    let r = i % cells;
    return select(r, r + cells, r < 0);
}

// The cell after `x` (already wrapped), wrapped, without a second remainder.
fn next_cell(x: i32, cells: i32) -> i32 {
    return select(x + 1, 0, x + 1 == cells);
}

// Smooth value noise in -1 to 1 with `cells` lattice cells per period on every axis, so a position
// shifted by a whole period gives the same value. `x` is in cells.
fn value_noise(x: vec3<f32>, cells: i32) -> f32 {
    let base = floor(x);
    let f = x - base;
    let u = f * f * (3.0 - 2.0 * f);
    let i = vec3<i32>(base);
    let x0 = wrap_cell(i.x, cells);
    let x1 = next_cell(x0, cells);
    let y0 = wrap_cell(i.y, cells);
    let y1 = next_cell(y0, cells);
    let z0 = wrap_cell(i.z, cells);
    let z1 = next_cell(z0, cells);
    let a = mix(cell_hash(vec3<i32>(x0, y0, z0)), cell_hash(vec3<i32>(x1, y0, z0)), u.x);
    let b = mix(cell_hash(vec3<i32>(x0, y1, z0)), cell_hash(vec3<i32>(x1, y1, z0)), u.x);
    let c = mix(cell_hash(vec3<i32>(x0, y0, z1)), cell_hash(vec3<i32>(x1, y0, z1)), u.x);
    let d = mix(cell_hash(vec3<i32>(x0, y1, z1)), cell_hash(vec3<i32>(x1, y1, z1)), u.x);
    return mix(mix(a, b, u.y), mix(c, d, u.y), u.z);
}

// Smooth value noise in -1 to 1 of the plane position `uv` in cells, `cells` lattice cells per
// period; `salt` separates the three axis planes.
fn plane_noise(uv: vec2<f32>, salt: i32, cells: i32) -> f32 {
    let base = floor(uv);
    let f = uv - base;
    let u = f * f * (3.0 - 2.0 * f);
    let i = vec2<i32>(base);
    let x0 = wrap_cell(i.x, cells);
    let x1 = next_cell(x0, cells);
    let y0 = wrap_cell(i.y, cells);
    let y1 = next_cell(y0, cells);
    return mix(
        mix(cell_hash(vec3<i32>(x0, y0, salt)), cell_hash(vec3<i32>(x1, y0, salt)), u.x),
        mix(cell_hash(vec3<i32>(x0, y1, salt)), cell_hash(vec3<i32>(x1, y1, salt)), u.x),
        u.y,
    );
}

// The plane position and salt of axis `axis` (0 x, 1 y, 2 z) for `plane_noise`.
fn plane_uv(x: vec3<f32>, axis: u32) -> vec2<f32> {
    if axis == 0u {
        return x.zy;
    }
    if axis == 1u {
        return x.xz;
    }
    return x.xy;
}

// Width of the band of the normal's two largest components in which the fine octave blends the
// two planes, so the pattern has no line where the dominant axis changes (rule 6).
const VARIATION_PLANE_BAND: f32 = 0.1;

// Smooth value noise in -1 to 1 on the plane of the dominant axis of the unit normal `n`, with
// `cells` lattice cells per period: the fine octave of the variation, four lattice values
// instead of eight. Where the two largest components of `n` are within `VARIATION_PLANE_BAND`
// the second plane is evaluated too and the two blend to equal shares at the switch. `x` is in
// cells.
fn value_noise_plane(x: vec3<f32>, n: vec3<f32>, cells: i32) -> f32 {
    let a = abs(n);
    var first = 1u;
    var second = 2u;
    if a.x >= a.y && a.x >= a.z {
        first = 0u;
        second = select(2u, 1u, a.y >= a.z);
    } else if a.z > a.y {
        first = 2u;
        second = select(1u, 0u, a.x >= a.y);
    } else {
        second = select(2u, 0u, a.x >= a.z);
    }
    let p = plane_noise(plane_uv(x, first), i32(first) + 1, cells);
    let lead = a[first] - a[second];
    if lead >= VARIATION_PLANE_BAND {
        return p;
    }
    let q = plane_noise(plane_uv(x, second), i32(second) + 1, cells);
    return mix(q, p, 0.5 + 0.5 * lead / VARIATION_PLANE_BAND);
}

fn roughness_of(id: u32) -> f32 {
    return materials.roughness[id / 4u][id % 4u];
}

struct GBuffer {
    // Linear albedo (the target stores sRGB) and the GGX roughness, both blended by the material
    // weights (D39).
    @location(0) albedo: vec4<f32>,
    // Unit normal in body fixed axes and the cavity: the share of the ambient light the small
    // scale hollows block, 0 for none (D39).
    @location(1) normal: vec4<f32>,
};

@fragment
fn fs_main(in: VertexOut) -> GBuffer {
    let n = normalize(in.normal);
    var blend = pow(abs(n), vec3<f32>(TRIPLANAR_SHARPNESS));
    blend = blend / (blend.x + blend.y + blend.z);

    let p = in.triplanar_m / frame.camera_offset_m.w;
    let dx = dpdx(p);
    let dy = dpdy(p);
    var weights = array<vec4<f32>, 4>(
        in.weights0,
        in.weights1,
        in.weights2,
        vec4<f32>(in.weight12_tint.x, 0.0, 0.0, 0.0),
    );
    let ones = vec4<f32>(1.0);
    let total = dot(in.weights0, ones) + dot(in.weights1, ones) + dot(in.weights2, ones)
        + in.weight12_tint.x;
    var albedo = vec4<f32>(0.0);
    var roughness = 0.0;
    var ground = 0.0;
    if total > 0.0 {
        for (var i = 0u; i <= MAX_WEIGHTED_ID; i++) {
            let weight = weights[i / 4u][i % 4u];
            if weight > 0.0 {
                let share = weight / total;
                let tint = ground_tint(i, in.weight12_tint.y, in.weight12_tint.z);
                albedo += triplanar(i, p, dx, dy, blend) * vec4<f32>(tint, 1.0) * share;
                roughness += roughness_of(i) * share;
                ground += f32((GROUND_MASK >> i) & 1u) * share;
            }
        }
    } else {
        // A vertex without materials renders layer 0, the debug colour.
        albedo = triplanar(0u, p, dx, dy, blend);
        roughness = roughness_of(0u);
    }

    var rgb = albedo.rgb;
    if materials.variation > 0.0 && ground > 0.0 {
        // Two octaves of value noise on the ground, each faded out once a pixel spans a quarter
        // of its cell or more, so distant ground does not shimmer (D49).
        let footprint_m = max(length(dx), length(dy)) * frame.camera_offset_m.w;
        let fade_coarse = 1.0 - smoothstep(0.25 * VARIATION_COARSE_M, VARIATION_COARSE_M, footprint_m);
        let fade_fine = 1.0 - smoothstep(0.25 * VARIATION_FINE_M, VARIATION_FINE_M, footprint_m);
        var s = in.variation_coarse;
        if s > 1.5 {
            s = value_noise(in.world_phase_m / VARIATION_COARSE_M, VARIATION_COARSE_CELLS);
        }
        s *= fade_coarse;
        var m = 0.0;
        if fade_fine > 0.0 {
            m = value_noise_plane(in.world_phase_m / VARIATION_FINE_M, n, VARIATION_FINE_CELLS) * fade_fine;
        }
        let v = 1.0 + materials.variation * (0.7 * s + 0.3 * m);
        let tint = vec3<f32>(1.0 + 0.5 * materials.variation * s, 1.0, 1.0 - 0.5 * materials.variation * s);
        rgb = rgb * mix(vec3<f32>(1.0), v * tint, ground);
    }
    var normal = n;
    if materials.detail_normal > 0.0 {
        // Derivative bump from the cavity: the openness gradient on the screen, moved onto the
        // surface along the screen derivatives of the position (D49).
        let h = albedo.a;
        let dhdx = dpdx(h);
        let dhdy = dpdy(h);
        let px = dpdx(in.triplanar_m);
        let py = dpdy(in.triplanar_m);
        let lx = length(px);
        let ly = length(py);
        if lx > 1.0e-6 && ly > 1.0e-6 {
            let bump = dhdx * (px / lx) + dhdy * (py / ly);
            normal = normalize(n - materials.detail_normal * bump);
        }
    }

    var out: GBuffer;
    out.albedo = vec4<f32>(rgb, roughness);
    out.normal = vec4<f32>(normal, 1.0 - albedo.a);
    return out;
}
