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
    // x: levels a valley outlasts its channel in the carve (0 without a fade). y: the bias of
    // the ground level code in the G-buffer normal (`GROUND_LEVEL_BIAS`). z, w: unused.
    ground: vec4<f32>,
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
// The terrain pass's depth and G-buffer normal (whose length carries the ground's level code).
@group(1) @binding(0) var ground_depth: texture_depth_2d;
@group(1) @binding(1) var ground_normal: texture_2d<f32>;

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

// `RIVER_BANK_REACH_M` in water.wgsl: a corridor farther than this behind the terrain neither
// shows nor marks a bank, so it leaves the pixel to a corridor behind it.
const BANK_REACH_M: f32 = 30.0;
// Over ground too coarse to carve the channel (M4.8 W): the ground may stand over the water by
// this share of its voxel, and lie this many voxels in front of the corridor along the view, and
// still be taken for the unresolved bed rather than for ground that hides the water.
const COARSE_RISE_VOXELS: f32 = 0.25;
const COARSE_REACH_VOXELS: f32 = 2.0;
// Depth of the water over an unresolved bed: this share of the ground voxel, at most
// UNRESOLVED_DEPTH_M, so the river reads as a body of water where its bed lies at the water line.
const UNRESOLVED_DEPTH_VOXELS: f32 = 0.5;
const UNRESOLVED_DEPTH_M: f32 = 1.5;
// Shallowest view across the surface the unresolved depth is measured along.
const GRAZING_COS: f32 = 0.02;
// BEGIN V (M4.8)
// The canopy relief's tallest lift at the default scale (`CANOPY_HEIGHT_TEMPERATE_M` in
// terrain.wgsl with a margin) and the camera distance from which it may grow (the relief starts
// at 0.8 of the tree range of 1,000 m without impostors and later with them). The reach over the
// rise is held under 1 / CANOPY_COS.
const CANOPY_RISE_M: f32 = 24.0;
const CANOPY_FROM_M: f32 = 800.0;
const CANOPY_COS: f32 = 0.25;
// END V

// BEGIN R3 (M4.8)
// An escarpment fall's sheet: the largest cosine between its face and the vertical, the voxels of
// rock across the sheet that may stand before it, and how far in front of that rock it is drawn.
const FALL_STEEP_COS: f32 = 0.5;
const FALL_REACH_VOXELS: f32 = 2.5;
const FALL_FRONT_M: f32 = 0.6;
// END R3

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

// Share of the water kept at `distance_m` from the camera for a reach whose valley is carved down
// to the voxel `2^carve_level` metres (`CarveFade` in river.rs): 1 while the octree cannot draw
// the ground coarser than that voxel, 0 from the first distance at which it can draw twice that
// voxel, which no longer carves the valley.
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

// The voxel exponent (log2 of its size in metres) of the terrain at `coord` from the length of
// the G-buffer normal, or a level finer than any carve where the pixel holds no terrain level
// (the vegetation, the sky).
fn ground_level(coord: vec2<i32>) -> f32 {
    let code = round(length(textureLoad(ground_normal, coord, 0).xyz) - 1.0);
    return select(-64.0, code - river.ground.y, code >= 0.5);
}

struct FragmentOut {
    @location(0) attributes: u32,
    @builtin(frag_depth) depth: f32,
};

// `RIVER_ATTRIBUTE_FORMAT` in river.rs: the velocity companded into two snorm8 (bits 0 to 15),
// the palette index (16 to 23), the white water weight (24 to 27) and the fade (28 to 31): the
// far fade times the fade towards the corridor's outer edge.
//
// Against the terrain (M4.8 W, D52): where the ground at the pixel is fine enough to carve the
// channel in full, the depth is the corridor's own and a corridor more than a bank's reach behind
// the ground is dropped (it would only hide a corridor behind it). Where the ground is coarser
// (the channel carved in part or not at all at that level, or the octree still refining), its bed
// lies near the water line or above it: a corridor behind such ground by at most a share of its
// voxel in height and a few voxels along the view is drawn over it, and the surface is moved
// towards the camera so the bed lies UNRESOLVED_DEPTH_M under it, which the water reads as depth.
@fragment
fn fs_main(in: VertexOut) -> FragmentOut {
    // The face normal comes first: derivatives need uniform control flow.
    let face = cross(dpdx(in.relative_m), dpdy(in.relative_m));
    let carve_level = (in.packed >> 19u) & 15u;
    let d = dither(in.clip.xy);
    let t = length(in.relative_m);
    var out: FragmentOut;
    out.depth = in.clip.z;
    let coord = vec2<i32>(in.clip.xy);
    let ground = textureLoad(ground_depth, coord, 0);
    if ground > 0.0 {
        // Reverse-Z: distances along one ray go as the inverse of the depth.
        let t_ground = t * in.clip.z / ground;
        var resolved = true;
        let level = ground_level(coord);
        let coarse = level >= f32(carve_level) - river.ground.x;
        // BEGIN V (M4.8)
        // Far forest lifts the terrain by its canopy (`CanopyRelief` in terrain.wgsl), which the
        // coarse vertices spread over a narrow river: canopy standing over the water by up to the
        // lift is taken for the water's banks, not for ground that hides it.
        let canopy_rise = CANOPY_RISE_M * smoothstep(CANOPY_FROM_M, 2.0 * CANOPY_FROM_M, t);
        // END V
        if coarse || canopy_rise > 0.0 {
            let voxel = exp2(level);
            let ray = in.relative_m / max(t, 1.0e-6);
            let cos_view = max(abs(dot(ray, face)) / max(length(face), 1.0e-12), GRAZING_COS);
            let in_front = t - t_ground;
            var rise = 0.0;
            var reach = -1.0;
            if coarse {
                rise = COARSE_RISE_VOXELS * voxel;
                reach = COARSE_REACH_VOXELS * voxel;
            }
            if in_front > 0.0 {
                rise = max(rise, canopy_rise);
                reach = max(reach, canopy_rise / max(cos_view, CANOPY_COS));
            }
            if in_front * cos_view <= rise && in_front <= reach {
                resolved = false;
                let depth_m = min(UNRESOLVED_DEPTH_VOXELS * voxel, UNRESOLVED_DEPTH_M);
                let t_surface = max(min(t, t_ground - depth_m / cos_view), 0.5 * min(t, t_ground));
                out.depth = in.clip.z * t / t_surface;
            }
        }
        // BEGIN R3 (M4.8)
        // The sheet of an escarpment fall (class 4, steep) hangs a few metres in front of its
        // wall, less than a voxel of the terrain at a distance: rock standing before it by up to
        // FALL_REACH_VOXELS of its voxel across the sheet is the unresolved wall, so the sheet is
        // drawn over it and the water never breaks off down the drop (D52, D68).
        if resolved && ((in.packed >> 16u) & 7u) == 4u {
            let radial = cross(river.camera_east.xyz, river.camera_north.xyz);
            let n = face / max(length(face), 1.0e-12);
            let voxel = exp2(max(level, 0.0));
            let across = (t - t_ground) * abs(dot(in.relative_m, n)) / max(t, 1.0e-6);
            if abs(dot(n, radial)) < FALL_STEEP_COS && t > t_ground - FALL_FRONT_M
                && across <= FALL_REACH_VOXELS * voxel {
                resolved = false;
                out.depth = in.clip.z * t / max(min(t, t_ground - FALL_FRONT_M), 0.5 * t_ground);
            }
        }
        // END R3
        if resolved && t - t_ground > BANK_REACH_M {
            discard;
        }
    }
    let keep = carve_fade(t, carve_level) * (1.0 - smoothstep(EDGE_FADE_FROM, 1.0, in.edge));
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
    out.attributes = velocity | (palette << 16u) | (min(whitewater, 15u) << 24u) | (min(fade, 15u) << 28u);
    return out;
}
