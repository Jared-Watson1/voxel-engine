// River water corridors (D33, D52, D57): flat bands at the water surface of each reach, wider
// than the channel so the terrain's depth test cuts the shoreline, drawn into the river depth
// target and the river attribute target, one draw per visible mesh with the placement slot as
// the first instance. Positions are `(local + offset) - camera_offset` as in `terrain.wgsl`, all
// relative to the floating render origin or the camera (D4, D23). The water itself is shaded in
// the lighting pass, which reads both targets.
//
// Layouts match `RiverFrameUniform` and `PlacementEntry` in `crates/vx_render/src/river.rs`
// (engineering rule 9); the packed vertex word is `RiverVertex::new` there, the attribute word
// `RIVER_ATTRIBUTE_FORMAT`.

struct RiverFrame {
    // Projection times the rotation only view matrix (reverse-Z, infinite far plane).
    view_proj: mat4x4<f32>,
    // xyz: camera position relative to the render origin. w: unused.
    camera_offset_m: vec4<f32>,
    // xyz: unit east of the camera's tangent frame, the axis of the first velocity component the
    // attribute target holds. w: unused.
    camera_east: vec4<f32>,
    // xyz: unit north of the camera's tangent frame. w: unused.
    camera_north: vec4<f32>,
    // x: distance per metre of carve voxel where the far fade starts. y: where it ends. z: the
    // coarsest voxel the octree draws, metres. w: 1 when the fade is on.
    fade: vec4<f32>,
};

struct Placement {
    // Mesh origin relative to the render origin.
    offset_m: vec3<f32>,
    // Bounding radius around the origin, for the caller's culling.
    radius_m: f32,
    // xyz: body fixed axis of the first vertex velocity component (the tile's east).
    east: vec4<f32>,
    // xyz: axis of the second component (the tile's north).
    north: vec4<f32>,
};

@group(0) @binding(0) var<uniform> river: RiverFrame;
@group(0) @binding(1) var<storage, read> placements: array<Placement>;

// `RIVER_SPEED_RANGE_M_S` in river.rs.
const SPEED_RANGE_M_S: f32 = 8.0;

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    // Camera relative position, for the far fade per fragment.
    @location(0) relative_m: vec3<f32>,
    // Velocity along the camera's east and north, metres per second.
    @location(1) velocity_m_s: vec2<f32>,
    // White water weight of the reach class, blended across a piece where the class changes.
    @location(2) whitewater: f32,
    // The packed vertex word of the piece's first vertex (class, carve level, palette index).
    @location(3) @interpolate(flat) packed: u32,
    // 1 at the corridor's outer edge vertices, 0 on its centre line.
    @location(4) edge: f32,
};

// Share of the corridor's half width from which the water fades out towards its outer edge.
const EDGE_FADE_FROM: f32 = 0.7;

// How much a reach of each class (`vx_worldgen::ReachClass`: cascade, riffle and pool,
// meandering, braided, waterfall) churns its surface into white water where it runs fast.
fn whitewater_of(reach_class: u32) -> f32 {
    switch reach_class {
        case 0u, 4u: {
            return 1.0;
        }
        case 1u: {
            return 0.45;
        }
        case 3u: {
            return 0.2;
        }
        default: {
            return 0.0;
        }
    }
}

@vertex
fn vs_main(
    @location(0) position_m: vec3<f32>,
    @location(1) packed: u32,
    @builtin(instance_index) slot: u32,
) -> VertexOut {
    let placement = placements[slot];
    let p = (position_m + placement.offset_m) - river.camera_offset_m.xyz;
    // The companded snorm8 pair: the stored vector's length is the square root of the speed's
    // share of the range.
    let s = unpack4x8snorm(packed).xy;
    let v = s * (length(s) * SPEED_RANGE_M_S);
    let velocity = placement.east.xyz * v.x + placement.north.xyz * v.y;
    var out: VertexOut;
    out.clip = river.view_proj * vec4<f32>(p, 1.0);
    out.relative_m = p;
    out.velocity_m_s = vec2<f32>(dot(velocity, river.camera_east.xyz), dot(velocity, river.camera_north.xyz));
    out.whitewater = whitewater_of((packed >> 16u) & 7u);
    out.packed = packed;
    out.edge = f32((packed >> 23u) & 1u);
    return out;
}

// Share of the water kept at `distance_m` from the camera for a reach carved down to the voxel
// `2^carve_level` metres (`CarveFade` in river.rs): 1 while the octree cannot draw the ground
// coarser than that voxel, 0 from the first distance at which it can draw twice that voxel, which
// no longer carves the reach.
fn carve_fade(distance_m: f32, carve_level: u32) -> f32 {
    if river.fade.w < 0.5 {
        return 1.0;
    }
    let voxel = exp2(f32(carve_level));
    if 2.0 * voxel > river.fade.z {
        return 1.0;
    }
    return 1.0 - smoothstep(river.fade.x * voxel, river.fade.y * voxel, distance_m);
}

// A 4 x 4 ordered (Bayer) dither in [0, 1) for the pixel at `clip`, so a value quantised to 4
// bits keeps its mean over a few pixels: the bits of x xor y and of y interleaved and reversed.
fn dither(clip: vec2<f32>) -> f32 {
    let p = vec2<u32>(clip);
    let a = p.x ^ p.y;
    let b = p.y;
    let index = ((a & 1u) << 3u) | ((b & 1u) << 2u) | ((a & 2u) << 0u) | ((b & 2u) >> 1u);
    return (f32(index) + 0.5) / 16.0;
}

// `RIVER_ATTRIBUTE_FORMAT` in river.rs: the velocity companded into two snorm8 (bits 0 to 15),
// the palette index (16 to 23), the white water weight (24 to 27) and the fade (28 to 31): the
// far fade times the fade towards the corridor's outer edge.
@fragment
fn fs_main(in: VertexOut) -> @location(0) u32 {
    let carve_level = (in.packed >> 19u) & 15u;
    let d = dither(in.clip.xy);
    let keep = carve_fade(length(in.relative_m), carve_level) * (1.0 - smoothstep(EDGE_FADE_FROM, 1.0, in.edge));
    let fade = u32(floor(keep * 15.0 + d));
    if fade == 0u {
        discard;
    }
    let s = in.velocity_m_s / SPEED_RANGE_M_S;
    let share = min(length(s), 1.0);
    let companded = select(vec2<f32>(0.0), normalize(s) * sqrt(share), share > 0.0);
    let velocity = pack4x8snorm(vec4<f32>(companded, 0.0, 0.0)) & 0xffffu;
    let whitewater = u32(floor(saturate(in.whitewater) * 15.0 + d));
    let palette = in.packed >> 24u;
    return velocity | (palette << 16u) | (min(whitewater, 15u) << 24u) | (min(fade, 15u) << 28u);
}
