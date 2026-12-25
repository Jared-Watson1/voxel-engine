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
    // The crossfades' clock in ticks modulo 256 (M4.8 S, `lod_fade_state`).
    fade_clock: u32,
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
    // Camera distances over which the far canopy tint fades in (D59): from where the trees thin
    // out to the end of their range.
    canopy_from_m: f32,
    canopy_full_m: f32,
    // The look of the ground plants and the shrubs where the drawn ones thin out (D74,
    // `PlantLook` in `crates/vx_render/src/materials.rs`): x the distance within which every one
    // is drawn, y their range, z candidates per square metre; `ground_plants.w` the slope at
    // which plants stop growing.
    ground_plants: vec4<f32>,
    shrubs: vec4<f32>,
    // Seed of the flower drifts.
    drift_seed: u32,
};

// RGB: albedo. A: openness, 1 on open surface and lower in the small scale hollows the
// procedural recipes draw (D39); the G-buffer stores one minus it as the cavity.
@group(1) @binding(0) var material_albedo: texture_2d_array<f32>;
@group(1) @binding(1) var material_sampler: sampler;
@group(1) @binding(2) var<uniform> materials: Materials;

// BEGIN rock column (M4.8)
// The rock columns (vx_render::RockPalette, vx_worldgen::RockColumn): bands from a datum down,
// repeating every `cycle_m`, folded along one axis and dipping along another. Until provinces are
// set one column covers the planet (`rock_column`, the phase 0 stub); with them (D67) the column
// of the province under each pixel, read from the province texture and the column buffer.
// Matches `RockUniform` and `ProvinceColumnGpu` in `crates/vx_render/src/materials.rs`
// (engineering rule 9).
struct RockColumn {
    // rgb: linear colour. w: depth of the band's top within the cycle, metres.
    bands: array<vec4<f32>, 6>,
    // xyz: unit fold axis in the body fixed frame. w: fold wavelength, metres.
    warp_axis: vec4<f32>,
    cycle_m: f32,
    count: u32,
    datum_radius_m: f32,
    warp_m: f32,
    edge_m: f32,
    // 0 until a palette or provinces are set: rock keeps its texture's colour.
    enabled: u32,
    // Cells per face edge of the province texture, 0 without provinces.
    province_cells: u32,
    pad1: u32,
};

// One province's column (D67).
struct ProvinceColumn {
    bands: array<vec4<f32>, 6>,
    warp_axis: vec4<f32>,
    // xyz: unit dip axis. w: dip, rise over run.
    dip: vec4<f32>,
    cycle_m: f32,
    count: u32,
    // The province's datum over the mean radius, metres.
    datum_m: f32,
    warp_m: f32,
    edge_m: f32,
    // Radius the fold and the dip are measured at, metres.
    datum_radius_m: f32,
    pad0: u32,
    pad1: u32,
};

@group(1) @binding(3) var<uniform> rock_column: RockColumn;
// Province id per atlas node: six layers of (cells + 1)^2 texels.
@group(1) @binding(4) var rock_provinces: texture_2d_array<u32>;
@group(1) @binding(5) var<storage, read> province_columns: array<ProvinceColumn>;

// Linear means of the rock, red rock and gravel layers (vx_worldgen::textures, base plus half the
// tint): the layer's albedo is multiplied by the target colour over its mean.
const MEAN_ROCK: vec3<f32> = vec3<f32>(0.5457, 0.4999, 0.3864); // 195 188 167
const MEAN_RED_ROCK: vec3<f32> = vec3<f32>(0.4910, 0.1590, 0.0612); // 186 111 70
const MEAN_GRAVEL: vec3<f32> = vec3<f32>(0.3419, 0.3140, 0.2582); // 158 152 139
// Red rock (desert slopes, D34) is the column warmed; scree (gravel) the column paler and greyer,
// broken rock of the bands above. Tuning without a measured source.
const RED_ROCK_WARMTH: vec3<f32> = vec3<f32>(1.25, 0.88, 0.72);
const SCREE_GREY: f32 = 0.35;
const SCREE_LIGHT: f32 = 1.1;
// Share of a band's difference from the column's mean shown on a cliff, and the sine of the
// slope over which the bands fade in from the mean: weathered rock on moderate slopes hides its
// bedding, cliffs show it. Tuning without a measured source.
const BAND_CONTRAST: f32 = 0.6;
const BAND_SLOPE_FROM: f32 = 0.45;
const BAND_SLOPE_FULL: f32 = 0.85;

// The band colour at depth `d` (metres below the datum after the fold and the dip) of a column
// given by its bands, count, cycle and soft edge, in two copies that read the bands where they
// lie, the planet's column in the uniform and a province's in the storage buffer: an array passed
// by value and indexed at run time is copied into registers or scratch, which held every pixel of
// the pass to a lower occupancy (M4.8 perf, about 1 ms of the walk on the Radeon 860M). Mirrored
// by `RockColumn::tint` in `crates/vx_worldgen/src/rock.rs`.
fn planet_band_colour(d: f32) -> vec3<f32> {
    let n = rock_column.count;
    let cycle = rock_column.cycle_m;
    let e = rock_column.edge_m;
    let x = d - floor(d / cycle) * cycle;
    var k = n - 1u;
    for (var i = 1u; i < n; i++) {
        if x < rock_column.bands[i].w {
            k = i - 1u;
            break;
        }
    }
    let top = rock_column.bands[k].w;
    let bottom = select(cycle, rock_column.bands[min(k + 1u, 5u)].w, k + 1u < n);
    let previous = rock_column.bands[(k + n - 1u) % n].rgb;
    let following = rock_column.bands[(k + 1u) % n].rgb;
    let c = mix(previous, rock_column.bands[k].rgb, smoothstep(-e, e, x - top));
    return mix(c, following, smoothstep(-e, e, x - bottom));
}

fn province_band_colour(id: u32, d: f32) -> vec3<f32> {
    let n = province_columns[id].count;
    let cycle = province_columns[id].cycle_m;
    let e = province_columns[id].edge_m;
    let x = d - floor(d / cycle) * cycle;
    var k = n - 1u;
    for (var i = 1u; i < n; i++) {
        if x < province_columns[id].bands[i].w {
            k = i - 1u;
            break;
        }
    }
    let top = province_columns[id].bands[k].w;
    let bottom = select(cycle, province_columns[id].bands[min(k + 1u, 5u)].w, k + 1u < n);
    let previous = province_columns[id].bands[(k + n - 1u) % n].rgb;
    let following = province_columns[id].bands[(k + 1u) % n].rgb;
    let c = mix(previous, province_columns[id].bands[k].rgb, smoothstep(-e, e, x - top));
    return mix(c, following, smoothstep(-e, e, x - bottom));
}

// The thickness weighted mean colour of a column, in the same two copies.
fn planet_bands_mean() -> vec3<f32> {
    let n = rock_column.count;
    let cycle = rock_column.cycle_m;
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < n; i++) {
        let bottom = select(cycle, rock_column.bands[min(i + 1u, 5u)].w, i + 1u < n);
        sum += rock_column.bands[i].rgb * (bottom - rock_column.bands[i].w);
    }
    return sum / max(cycle, 1.0e-3);
}

fn province_bands_mean(id: u32) -> vec3<f32> {
    let n = province_columns[id].count;
    let cycle = province_columns[id].cycle_m;
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < n; i++) {
        let bottom = select(cycle, province_columns[id].bands[min(i + 1u, 5u)].w, i + 1u < n);
        sum += province_columns[id].bands[i].rgb * (bottom - province_columns[id].bands[i].w);
    }
    return sum / max(cycle, 1.0e-3);
}

// The smooth triangle wave of the fold along `axis` at radius `radius_m`, -1 to 1.
fn fold_wave(dir: vec3<f32>, axis: vec4<f32>, radius_m: f32) -> f32 {
    let u = dot(dir, axis.xyz) * (radius_m / axis.w);
    let tri = abs(fract(u) * 2.0 - 1.0);
    return tri * tri * (3.0 - 2.0 * tri) * 2.0 - 1.0;
}

// Province column `id`: its colour at `depth_m` below the mean radius (`mean` false) or its
// mean colour (`mean` true).
fn province_colour(id: u32, dir: vec3<f32>, depth_m: f32, mean: bool) -> vec3<f32> {
    if mean {
        return province_bands_mean(id);
    }
    let radius_m = province_columns[id].datum_radius_m;
    let dip = province_columns[id].dip;
    let tilt = dip.w * radius_m * dot(dir, dip.xyz);
    let fold = fold_wave(dir, province_columns[id].warp_axis, radius_m);
    let d = depth_m + province_columns[id].datum_m + province_columns[id].warp_m * fold + tilt;
    return province_band_colour(id, d);
}

// The cube sphere mapping of D21 as `level_texel` in water.wgsl: node coordinates (0 to
// `cells`) and the face of direction `p`.
fn province_texel(p: vec3<f32>, cells: f32) -> vec3<f32> {
    let a = abs(p);
    var face = 0.0;
    var major = a.x;
    var minor = vec2<f32>(p.y, p.z);
    if a.x >= a.y && a.x >= a.z {
        face = select(0.0, 1.0, p.x < 0.0);
    } else if a.y >= a.z {
        face = select(2.0, 3.0, p.y < 0.0);
        major = a.y;
        minor = vec2<f32>(p.z, p.x);
    } else {
        face = select(4.0, 5.0, p.z < 0.0);
        major = a.z;
        minor = vec2<f32>(p.x, p.y);
    }
    let x = minor / max(major, 1.0e-30);
    let grid = 5.0 * x / (4.0 + abs(x));
    return vec3<f32>((grid + 1.0) * (0.5 * cells), face);
}

// The provinces' colour at `dir`: the bilinear blend over the four nodes around it, each distinct
// province evaluated once, so borders soften over one atlas cell.
fn provinces_colour(dir: vec3<f32>, depth_m: f32, mean: bool) -> vec3<f32> {
    let cells = rock_column.province_cells;
    let t = province_texel(dir, f32(cells));
    let base = floor(t.xy);
    let f = t.xy - base;
    let layer = i32(t.z);
    let hi = i32(cells);
    let i0 = clamp(vec2<i32>(base), vec2<i32>(0), vec2<i32>(hi));
    let i1 = min(i0 + vec2<i32>(1), vec2<i32>(hi));
    // Unrolled without local arrays (see `planet_band_colour`): each node's weight joins the
    // first earlier node of the same province with a weight.
    let a = textureLoad(rock_provinces, i0, layer, 0).r;
    let b = textureLoad(rock_provinces, vec2<i32>(i1.x, i0.y), layer, 0).r;
    let c = textureLoad(rock_provinces, vec2<i32>(i0.x, i1.y), layer, 0).r;
    let d = textureLoad(rock_provinces, i1, layer, 0).r;
    var wa = (1.0 - f.x) * (1.0 - f.y);
    var wb = f.x * (1.0 - f.y);
    var wc = (1.0 - f.x) * f.y;
    var wd = f.x * f.y;
    if wa > 0.0 {
        if b == a { wa += wb; wb = 0.0; }
        if c == a { wa += wc; wc = 0.0; }
        if d == a { wa += wd; wd = 0.0; }
    }
    if wb > 0.0 {
        if c == b { wb += wc; wc = 0.0; }
        if d == b { wb += wd; wd = 0.0; }
    }
    if wc > 0.0 && d == c {
        wc += wd;
        wd = 0.0;
    }
    var colour = vec3<f32>(0.0);
    if wa > 0.0 {
        colour += wa * province_colour(a, dir, depth_m, mean);
    }
    if wb > 0.0 {
        colour += wb * province_colour(b, dir, depth_m, mean);
    }
    if wc > 0.0 {
        colour += wc * province_colour(c, dir, depth_m, mean);
    }
    if wd > 0.0 {
        colour += wd * province_colour(d, dir, depth_m, mean);
    }
    return colour;
}

// The mean colour of the rock at unit body fixed direction `dir`: the province's column, or the
// planet's single column without provinces.
fn rock_mean(dir: vec3<f32>) -> vec3<f32> {
    if rock_column.province_cells != 0u {
        return provinces_colour(dir, 0.0, true);
    }
    return planet_bands_mean();
}

// The rock colour (linear) at unit body fixed direction `dir` and `depth_below_surface_m` below
// the mean radius (the caller passes minus the height above it): the seam of the geology layer
// (D67). With provinces, the column of the province under the pixel below its own datum, dipped
// and folded; without, the planet's single column folded by up to `warp_m` along one axis.
fn rock_tint(dir: vec3<f32>, depth_below_surface_m: f32) -> vec3<f32> {
    if rock_column.province_cells != 0u {
        return provinces_colour(dir, depth_below_surface_m, false);
    }
    let d = depth_below_surface_m
        + rock_column.warp_m * fold_wave(dir, rock_column.warp_axis, rock_column.datum_radius_m);
    return planet_band_colour(d);
}

// The albedo multiplier of the rock layers given the column colour `rock`: rock 1, gravel 7 and
// red rock 11; 1 for every other id.
fn rock_layer_tint(id: u32, rock: vec3<f32>) -> vec3<f32> {
    if id == 1u {
        return rock / MEAN_ROCK;
    } else if id == 11u {
        return rock * RED_ROCK_WARMTH / MEAN_RED_ROCK;
    } else if id == 7u {
        let grey = vec3<f32>(dot(rock, vec3<f32>(0.2126, 0.7152, 0.0722)));
        return mix(rock, grey, SCREE_GREY) * SCREE_LIGHT / MEAN_GRAVEL;
    }
    return vec3<f32>(1.0);
}
// END rock column

// BEGIN A (M4.8)
// The planet surface map (vx_render::SurfaceMap, baked by vx_worldgen::surface_map): six faces of
// the albedo the per vertex materials converge to over hundreds of metres, with the forests,
// rivers, rock and snow of the whole planet, blended in by the pixel's ground footprint so the
// far terrain reads from 10 to 100 km and from orbit, while near views keep the per vertex
// materials. Matches `SurfaceMapUniform` in `crates/vx_render/src/surface_map.rs` (engineering
// rule 9).
struct SurfaceMapParams {
    // x: footprint (metres per pixel) from which the map blends in. y: footprint at which it is
    // full. z: ground length of a texel of the first level, metres. w: 1 with a map, 0 without.
    band: vec4<f32>,
};

@group(1) @binding(6) var surface_map: texture_2d_array<f32>;
@group(1) @binding(7) var surface_map_sampler: sampler;
@group(1) @binding(8) var<uniform> surface_map_params: SurfaceMapParams;

// GGX roughness and openness of the map's ground: about the mean of grass, dry grass, soil and
// canopy (vx_worldgen::material_roughness, D39). Tuning without a measured source.
const SURFACE_MAP_ROUGHNESS: f32 = 0.86;
const SURFACE_MAP_OPENNESS: f32 = 0.8;

// The map's share at a pixel whose material coordinate (metres over the tile length) has the
// screen derivatives `dx` and `dy`: the smaller of the two footprints, so a grazing view of
// near ground keeps its per vertex materials.
fn surface_map_weight(dx: vec3<f32>, dy: vec3<f32>) -> f32 {
    let band = surface_map_params.band;
    if band.w == 0.0 {
        return 0.0;
    }
    let footprint = min(length(dx), length(dy)) * frame.camera_offset_m.w;
    return smoothstep(band.x, band.y, footprint);
}

// The map's albedo (linear) along the body fixed direction `dir`, through the cube sphere mapping
// of D21 (`level_texel` in water.wgsl, `surface_map_texel_of` in vx_worldgen): texel centres at
// (i + 0.5) / size of the grid coordinate. The level of detail follows the geometric mean of the
// two footprints, computed from world lengths, so face edges, where the texture coordinates jump,
// pick no wrong level.
fn surface_map_albedo(dir: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>) -> vec3<f32> {
    let a = abs(dir);
    var face = 0;
    var major = a.x;
    var minor = vec2<f32>(dir.y, dir.z);
    if a.x >= a.y && a.x >= a.z {
        face = select(0, 1, dir.x < 0.0);
    } else if a.y >= a.z {
        face = select(2, 3, dir.y < 0.0);
        major = a.y;
        minor = vec2<f32>(dir.z, dir.x);
    } else {
        face = select(4, 5, dir.z < 0.0);
        major = a.z;
        minor = vec2<f32>(dir.x, dir.y);
    }
    let x = minor / max(major, 1.0e-30);
    let uv = (5.0 * x / (4.0 + abs(x)) + 1.0) * 0.5;
    let tile = frame.camera_offset_m.w;
    let footprint = sqrt(length(dx) * length(dy)) * tile;
    let lod = max(log2(footprint / surface_map_params.band.z), 0.0);
    return textureSampleLevel(surface_map, surface_map_sampler, uv, face, lod).rgb;
}
// END A

// BEGIN V (M4.8)
// Far canopy relief (M4.8 V, amends D59): beyond the impostors forest is a canopy over the
// ground, so the vertex stage lifts the surface along the radial up by the canopy height of the
// vertex's climate times its cover, growing with the camera distance from `from_m` to `full_m`,
// and the fragment stage gives it crowns: a 10 m bump on the normal, darker gaps and the lift's
// own slope at the forest's edges, faded by the pixel's footprint. The lift reads only the
// vertex's position and its word 3 bits 20 to 31, which a transition vertex shares with the
// finer chunk's face vertex (the blend's transition test), so no crack opens between levels.
// Matches `CanopyRelief` in `crates/vx_render/src/materials.rs` (engineering rule 9).
struct CanopyRelief {
    from_m: f32,
    full_m: f32,
    // LightingParams::canopy_relief; 0 lifts nothing and draws no crowns.
    scale: f32,
    // Distance at which the crown detail is whole.
    crown_from_m: f32,
};

@group(1) @binding(9) var<uniform> canopy_relief: CanopyRelief;

// Canopy heights of closed stands, metres: boreal conifers, temperate broadleaf and dry warm
// woodland (after the tree models' mature heights with the stand field's ages, D71). Tuning
// without a measured source.
const CANOPY_HEIGHT_COLD_M: f32 = 17.0;
const CANOPY_HEIGHT_TEMPERATE_M: f32 = 22.0;
const CANOPY_HEIGHT_DRY_M: f32 = 9.0;
// Crown cell (the variation period over it is whole: 3,000 cells), the bump's height over its
// cell, and the albedo of a gap and of a lit crown top against the canopy colour, which is their
// mean, so the canopy keeps its brightness where the crowns fade.
const CROWN_M: f32 = 10.0;
const CROWN_CELLS: i32 = 3000;
const CROWN_BUMP: f32 = 0.9;
const CROWN_GAP: f32 = 0.6;
const CROWN_TOP: f32 = 1.35;

// The lift in metres of a vertex with canopy cover `cover`, ground moisture `m` and warmth `w`
// at `distance_m` from the camera.
fn canopy_lift(cover: f32, m: f32, w: f32, distance_m: f32) -> f32 {
    if canopy_relief.scale <= 0.0 || cover <= 0.0 {
        return 0.0;
    }
    let leaf = mix(CANOPY_HEIGHT_COLD_M, CANOPY_HEIGHT_TEMPERATE_M, smoothstep(0.0, 0.5, w));
    let dry = (1.0 - smoothstep(0.35, 0.7, m)) * smoothstep(0.5, 1.0, w);
    let height = mix(leaf, CANOPY_HEIGHT_DRY_M, dry);
    let grow = smoothstep(canopy_relief.from_m, canopy_relief.full_m, distance_m);
    return canopy_relief.scale * height * smoothstep(0.1, 0.6, cover) * grow;
}

// The surface normal `n` tilted by the slope of a height `h` given the screen derivatives of the
// position and of the height (Mikkelsen 2020, surface gradient).
fn tilt_by_height(n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, dhx: f32, dhy: f32) -> vec3<f32> {
    let r1 = cross(dpy, n);
    let r2 = cross(n, dpx);
    let det = dot(dpx, r1);
    if abs(det) < 1.0e-12 {
        return n;
    }
    let grad = sign(det) * (dhx * r1 + dhy * r2);
    return normalize(abs(det) * n - grad);
}
// END V

const TRIPLANAR_SHARPNESS: f32 = 4.0;
const CHUNK_MASK_SHIFT: u32 = 8u;

// BEGIN S (M4.8)
// Level change crossfade: `ChunkEntry::flags` bit 1 marks a chunk in a crossfade, bit 2 its
// outgoing side, bits 16 to 23 the clock tick it started at (vx_render::ChunkFade), so a chunk's
// table entry is written only when its crossfade starts and ends. Both sides test the same 4x4
// ordered dither threshold per pixel against the same coverage, the incoming side keeping the
// pixels under it and the outgoing side the rest, so every pixel shows exactly one of them and
// the change dissolves over `lod_fade_s` instead of popping.
const FLAG_FADING: u32 = 2u;
const FLAG_FADE_OUT: u32 = 4u;
const FADE_SHIFT: u32 = 16u;
// vx_render::FADE_TICKS.
const FADE_TICKS: u32 = 128u;

// The crossfade bits of `flags` with the start tick replaced by the incoming side's coverage at
// `clock`, 0 to 255.
fn lod_fade_state(flags: u32, clock: u32) -> u32 {
    let age = min((clock - (flags >> FADE_SHIFT)) & 0xffu, FADE_TICKS);
    return (flags & (FLAG_FADING | FLAG_FADE_OUT)) | ((age * 255u / FADE_TICKS) << FADE_SHIFT);
}

// True when the chunk in the state `state` (`lod_fade_state`) draws the pixel at `pixel`.
fn lod_fade_keeps(pixel: vec2<f32>, state: u32) -> bool {
    if (state & FLAG_FADING) == 0u {
        return true;
    }
    let bayer = array<u32, 16>(0u, 8u, 2u, 10u, 12u, 4u, 14u, 6u, 3u, 11u, 1u, 9u, 15u, 7u, 13u, 5u);
    let p = vec2<u32>(pixel) & vec2<u32>(3u);
    // Thresholds at the centres of 16 steps over 0 to 255.
    let threshold = bayer[p.y * 4u + p.x] * 16u + 8u;
    let coverage = (state >> FADE_SHIFT) & 0xffu;
    let incoming_here = threshold < coverage;
    return incoming_here != ((state & FLAG_FADE_OUT) != 0u);
}
// END S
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
// vx_core::mesh::CANOPY_SHIFT: the far canopy cover in bits 20 to 23 of word 3 (D59).
const CANOPY_SHIFT: u32 = 20u;

// Far canopy (D59, D63): forest seen from beyond the trees' range, linear albedo: the mean leaf
// colour of the conifer, broadleaf and acacia models (vx_worldgen flora palettes) times 0.6 for
// the shade the crowns cast on each other, so a stand keeps its colour where the impostors give
// way (M4.8 V). `vx_worldgen::surface_map` repeats the values. Tuning without a measured source; the roughness of a leaf canopy and its openness (deep gaps between crowns).
const CANOPY_COLD: vec3<f32> = vec3<f32>(0.020, 0.051, 0.019);
const CANOPY_TEMPERATE: vec3<f32> = vec3<f32>(0.047, 0.112, 0.019);
const CANOPY_DRY: vec3<f32> = vec3<f32>(0.063, 0.092, 0.020);
const CANOPY_ROUGHNESS: f32 = 0.9;
const CANOPY_OPENNESS: f32 = 0.55;

// The canopy colour by the ground's moisture and warmth class (both 0 to 1).
fn canopy_albedo(m: f32, w: f32) -> vec3<f32> {
    let leaf = mix(CANOPY_COLD, CANOPY_TEMPERATE, smoothstep(0.0, 0.5, w));
    let dry = (1.0 - smoothstep(0.35, 0.7, m)) * smoothstep(0.5, 1.0, w);
    return mix(leaf, CANOPY_DRY, dry);
}

// Ground tint (D58, D63): one palette of linear target colours for the grass, dry grass and
// tundra layers, by ground moisture (stops at 0.1, 0.3, 0.5 and 0.8) and warmth class (rows at
// 0 cold, 1 temperate, 2 warm and 3 hot), so the three covers agree in colour wherever the biome
// blend (D45) mixes them and only their textures differ. A layer's albedo is multiplied by the
// palette colour over the layer's mean (`MEAN_*`, the linear form of the recipe base plus half
// its tint in vx_worldgen::textures). The sRGB targets: golden and tan dry grass, olive, meadow
// green and deep green near water, cooler and duller in the cold row, more golden in the warm
// and hot rows.
const MEAN_GRASS: vec3<f32> = vec3<f32>(0.1384, 0.2270, 0.0331); // 104 131 51
const MEAN_DRY_GRASS: vec3<f32> = vec3<f32>(0.3763, 0.3372, 0.0999); // 165 157 89
const MEAN_TUNDRA: vec3<f32> = vec3<f32>(0.2122, 0.2195, 0.1221); // 127 129 98
const MEAN_SOIL: vec3<f32> = vec3<f32>(0.2232, 0.1500, 0.0887); // 130 108 84
const COLD_0: vec3<f32> = vec3<f32>(0.2961, 0.2462, 0.1384); // 148 136 104
const COLD_1: vec3<f32> = vec3<f32>(0.1878, 0.1812, 0.0887); // 120 118 84
const COLD_2: vec3<f32> = vec3<f32>(0.1070, 0.1384, 0.0578); // 92 104 68
const COLD_3: vec3<f32> = vec3<f32>(0.0513, 0.0887, 0.0343); // 64 84 52
const TEMPERATE_0: vec3<f32> = vec3<f32>(0.4342, 0.3419, 0.1559); // 176 158 110
const TEMPERATE_1: vec3<f32> = vec3<f32>(0.3050, 0.2623, 0.0931); // 150 140 86
const TEMPERATE_2: vec3<f32> = vec3<f32>(0.1500, 0.1946, 0.0482); // 108 122 62
const TEMPERATE_3: vec3<f32> = vec3<f32>(0.0545, 0.1274, 0.0252); // 66 100 44
const WARM_0: vec3<f32> = vec3<f32>(0.5149, 0.3613, 0.1384); // 190 162 104
const WARM_1: vec3<f32> = vec3<f32>(0.3712, 0.2789, 0.0844); // 164 144 82
const WARM_2: vec3<f32> = vec3<f32>(0.1746, 0.2016, 0.0452); // 116 124 60
const WARM_3: vec3<f32> = vec3<f32>(0.0612, 0.1384, 0.0232); // 70 104 42
const HOT_0: vec3<f32> = vec3<f32>(0.5395, 0.3419, 0.1221); // 194 158 98
const HOT_1: vec3<f32> = vec3<f32>(0.4020, 0.2874, 0.0802); // 170 146 80
const HOT_2: vec3<f32> = vec3<f32>(0.1620, 0.2159, 0.0369); // 112 128 54
const HOT_3: vec3<f32> = vec3<f32>(0.0423, 0.1384, 0.0194); // 58 104 38
// Sedge of a marsh (146 132 80), towards which the grass turns as the mud share rises from
// `MARSH_TONE_FROM` to `MARSH_TONE_FULL` (the blend's marsh, D58).
const MARSH_SEDGE: vec3<f32> = vec3<f32>(0.2874, 0.2307, 0.0802);
const MARSH_TONE_FROM: f32 = 0.08;
const MARSH_TONE_FULL: f32 = 0.4;
// Soil: a pale dry earth (150 128 100) to a dark wet one (84 68 52), greyer in the cold and
// redder in the heat.
const SOIL_DRY: vec3<f32> = vec3<f32>(0.3050, 0.2159, 0.1274);
const SOIL_WET: vec3<f32> = vec3<f32>(0.0887, 0.0578, 0.0343);
const SOIL_COLD: vec3<f32> = vec3<f32>(0.94, 0.97, 1.04);
const SOIL_HOT: vec3<f32> = vec3<f32>(1.1, 0.95, 0.86);
// Wet look (D58): ground moisture from which a vertex reads as wet ground (the river banks the
// blend saturates within `TerrainParams::wet_bank_height_m` of the water, marsh, the shore under
// water), the albedo factor and the GGX roughness it reaches at moisture 1.
const WET_FROM: f32 = 0.93;
const WET_ALBEDO: f32 = 0.8;
const WET_ROUGHNESS: f32 = 0.5;
// Ground moisture the macro variation (D49) moves the palette lookup by at its extremes (M4.8):
// greener and drier patches of a few tens to hundreds of metres in one meadow. Tuning without a
// measured source.
const PALETTE_MOISTURE_VARIATION: f32 = 0.45;
// Cell of the third octave the palette's moisture takes near the camera (M4.8), and its cells per
// variation period (vx_render::VARIATION_PERIOD_M over the cell, so it repeats across a rebase).
const PALETTE_NEAR_M: f32 = 6.0;
const PALETTE_NEAR_CELLS: i32 = 5000;

fn moisture_stops(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>, m: f32) -> vec3<f32> {
    var t = mix(a, b, smoothstep(0.1, 0.3, m));
    t = mix(t, c, smoothstep(0.3, 0.5, m));
    return mix(t, d, smoothstep(0.5, 0.8, m));
}

// The palette colour (linear) at ground moisture `m` and warmth `w` (the class over 3, 0 to 1,
// interpolated across the triangle), turned towards the sedge by the marsh share `marsh`.
// Moisture 0 is not neutral: a vertex without a tint reads as parched ground, which the blend
// never leaves (it sets every land vertex).
fn ground_palette(m: f32, w: f32, marsh: f32) -> vec3<f32> {
    let x = clamp(w, 0.0, 1.0) * 3.0;
    var c: vec3<f32>;
    if x < 1.0 {
        c = mix(moisture_stops(COLD_0, COLD_1, COLD_2, COLD_3, m), moisture_stops(TEMPERATE_0, TEMPERATE_1, TEMPERATE_2, TEMPERATE_3, m), x);
    } else if x < 2.0 {
        c = mix(moisture_stops(TEMPERATE_0, TEMPERATE_1, TEMPERATE_2, TEMPERATE_3, m), moisture_stops(WARM_0, WARM_1, WARM_2, WARM_3, m), x - 1.0);
    } else {
        c = mix(moisture_stops(WARM_0, WARM_1, WARM_2, WARM_3, m), moisture_stops(HOT_0, HOT_1, HOT_2, HOT_3, m), x - 2.0);
    }
    return mix(c, MARSH_SEDGE, smoothstep(MARSH_TONE_FROM, MARSH_TONE_FULL, marsh));
}

const SALT_TINT: vec3<f32> = vec3<f32>(0.94, 0.83, 0.70);

// The albedo multiplier of material `id` given the pixel's palette colour, moisture `m` and
// warmth `w`. Only the ground materials change: grass 3, dry grass 9 and tundra 10 take the
// palette, soil 2 its own dry to wet ramp.
fn ground_tint(id: u32, palette: vec3<f32>, m: f32, w: f32) -> vec3<f32> {
    if id == 3u {
        return palette / MEAN_GRASS;
    } else if id == 9u {
        return palette / MEAN_DRY_GRASS;
    } else if id == 10u {
        return palette / MEAN_TUNDRA;
    } else if id == 2u {
        let warmth = select(mix(SOIL_COLD, vec3<f32>(1.0), w * 2.0), mix(vec3<f32>(1.0), SOIL_HOT, w * 2.0 - 1.0), w > 0.5);
        return mix(SOIL_DRY, SOIL_WET, smoothstep(0.1, 0.9, m)) * warmth / MEAN_SOIL;
    } else if id == 5u {
        // Snow in the warm is the salt of a dry lake (D56, `vx_worldgen::planet::lakes`).
        return mix(vec3<f32>(1.0), SALT_TINT, smoothstep(0.1, 0.4, w));
    }
    return vec3<f32>(1.0);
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

// Seven interpolators: the pass draws millions of small triangles, and on the Radeon 860M each
// further one costs 0.2 to 0.4 ms of it in the walk. What is the chunk local position plus a
// constant of the chunk (the triplanar position, the variation's phase, the direction from the
// planet centre) is therefore sent once and rebuilt per pixel in `surface_point`.
struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    // xyz: the vertex normal. w: the coarse octave of the variation at the vertex, interpolated
    // across the triangle, in chunks of voxels up to `VARIATION_VERTEX_VOXEL_M`;
    // `VARIATION_PER_PIXEL` in coarser chunks, where the fragment stage evaluates the octave (D49).
    @location(0) normal_coarse: vec4<f32>,
    // xyz: the displaced chunk local position in metres, without the canopy lift. w: the canopy
    // lift in metres (M4.8 V).
    @location(1) local_lift: vec4<f32>,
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
    // vertex's ground tint (D58, word 3 bits 24 to 31). w: the far canopy cover 0 to 1 (D59, bits
    // 20 to 23) faded in by the camera distance; the fourth component of the same interpolator.
    @location(5) weight12_tint: vec4<f32>,
    // The chunk's slot in the table.
    @location(6) @interpolate(flat) slot: u32,
};

// What a pixel derives from the chunk local position and its chunk's table entry.
struct SurfacePoint {
    // The position plus the chunk's texture phase, periodic in the tile length and independent
    // of the camera and the render origin.
    triplanar_m: vec3<f32>,
    // Position modulo the variation period, so the pattern is the same whatever the render origin
    // (D49).
    world_phase_m: vec3<f32>,
    // The position relative to the camera, and its unit direction from the planet centre.
    relative_m: vec3<f32>,
    up: vec3<f32>,
    // Depth below the rock column's datum, metres (M4.8, `rock_tint`).
    depth_m: f32,
};

// Three 21 bit fractions of the variation period: x in pad0, y in pad1, z split across the high
// bits of both (vx_render::pack_variation_phase).
fn variation_phase_m(chunk: ChunkEntry) -> vec3<f32> {
    let units = vec3<f32>(
        f32(chunk.pad0 & 0x1fffffu),
        f32(chunk.pad1 & 0x1fffffu),
        f32((chunk.pad0 >> 21u) | ((chunk.pad1 >> 21u) << 11u)),
    );
    return units * VARIATION_PHASE_UNIT_M;
}

fn surface_point(local_m: vec3<f32>, chunk: ChunkEntry) -> SurfacePoint {
    var out: SurfacePoint;
    out.triplanar_m = local_m + chunk.texture_phase_m;
    out.world_phase_m = local_m + variation_phase_m(chunk);
    out.relative_m = local_m + (chunk.offset_m - frame.camera_offset_m.xyz);
    // f32 at the planet's radius: about 0.06 m of rounding in the depth, under the bands' soft
    // edge.
    let from_centre = out.relative_m - frame.planet.xyz;
    let r = max(length(from_centre), 1.0);
    out.up = from_centre / r;
    out.depth_m = rock_column.datum_radius_m - r;
    return out;
}

// `vx_render::GROUND_LEVEL_BIAS`: the G-buffer normal is the unit normal times one plus the level
// code of the chunk's voxel, `round(log2(voxel_size_m)) + GROUND_LEVEL_BIAS` in 1 to 31, which
// the river pass reads to draw water over ground too coarse to carve its channel (M4.8 W, D52).
const GROUND_LEVEL_BIAS: f32 = 8.0;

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
    out.slot = v.w & 0xffffu;
    var coarse = VARIATION_PER_PIXEL;
    if chunk.voxel_size_m <= VARIATION_VERTEX_VOXEL_M {
        let phase_m = local_m + variation_phase_m(chunk);
        coarse = value_noise(phase_m / VARIATION_COARSE_M, VARIATION_COARSE_CELLS);
    }
    out.normal_coarse = vec4<f32>(normal, coarse);
    var w = array<f32, 13>();
    for (var i = 0u; i < 4u; i++) {
        let id = min((v.z >> (4u * i)) & 0xfu, MAX_WEIGHTED_ID);
        w[id] += f32((v.z >> (16u + 4u * i)) & 0xfu);
    }
    out.weights0 = vec4<f32>(w[0], w[1], w[2], w[3]);
    out.weights1 = vec4<f32>(w[4], w[5], w[6], w[7]);
    out.weights2 = vec4<f32>(w[8], w[9], w[10], w[11]);
    let canopy = f32((v.w >> CANOPY_SHIFT) & 0xfu) / 15.0;
    out.weight12_tint = vec4<f32>(
        w[12],
        f32((v.w >> GROUND_MOISTURE_SHIFT) & 0x3fu) / 63.0,
        f32(v.w >> GROUND_WARMTH_SHIFT) / 3.0,
        canopy * smoothstep(materials.canopy_from_m, materials.canopy_full_m, length(relative_m)),
    );
    // BEGIN V (M4.8)
    let distance_m = length(relative_m);
    let lift = canopy_lift(canopy, out.weight12_tint.y, out.weight12_tint.z, distance_m);
    out.local_lift = vec4<f32>(local_m, lift);
    if lift > 0.0 {
        let up = normalize(relative_m - frame.planet.xyz);
        out.clip = frame.view_proj * vec4<f32>(relative_m + up * lift, 1.0);
        // The lifted edge of a stand is crowns down to its foot: the canopy covers the slope the
        // lift draws, which would show as a pale bank of the ground's own material otherwise.
        let grown = smoothstep(canopy_relief.from_m, canopy_relief.full_m, distance_m);
        out.weight12_tint.w = max(out.weight12_tint.w, grown * smoothstep(0.05, 0.4, canopy));
    }
    // END V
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

// Metres of ground under a pixel up to which the cavity bends the normal, and from which not.
const DETAIL_NORMAL_FULL_M: f32 = 0.1;
const DETAIL_NORMAL_NONE_M: f32 = 0.4;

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

// BEGIN ground plants (D74)
// Where the drawn grass, flowers and shrubs thin out the ground carries on their look: the share
// of it they cover, their colour and, while a pixel resolves it, their grain, from the density
// the scatter accepts against (`Rules::ground_density` and `shrub_density` in
// `vx_worldgen::flora::scatter`) on the same grass materials, so bare ground stays bare. The
// flower drifts are the scatter's own (`vx_core::flora::drift_noise`).

// vx_core::flora::GROUND_KEEP_END and the square of GROUND_GROWTH_MAX.
const GROUND_KEEP_END: f32 = 0.55;
const GROUND_COVER_HELD: f32 = 2.25;
// Mean linear colours of the tufts of grass, dry grass and tundra, of the shrubs' leaves and of
// the four petals (the palettes of `vx_worldgen::flora::species`, the upper parts weighted).
const TUFT_GRASS: vec3<f32> = vec3<f32>(0.082, 0.237, 0.025);
const TUFT_DRY: vec3<f32> = vec3<f32>(0.365, 0.301, 0.075);
const TUFT_TUNDRA: vec3<f32> = vec3<f32>(0.181, 0.209, 0.103);
const SHRUB_LEAF: vec3<f32> = vec3<f32>(0.041, 0.113, 0.023);
const PETAL_WHITE: vec3<f32> = vec3<f32>(0.838, 0.807, 0.701);
const PETAL_YELLOW: vec3<f32> = vec3<f32>(0.838, 0.552, 0.040);
const PETAL_PURPLE: vec3<f32> = vec3<f32>(0.296, 0.107, 0.491);
const PETAL_RED: vec3<f32> = vec3<f32>(0.604, 0.040, 0.034);
// Square metres one tuft and one shrub hide seen from above, and per unit of the view's tangent
// from the side.
const TUFT_COVER: vec2<f32> = vec2<f32>(0.9, 0.8);
const SHRUB_COVER: vec2<f32> = vec2<f32>(2.0, 1.4);
// Most of the ground the plants hide at a grazing view.
const PLANT_COVER_MAX: f32 = 0.85;
// Share of mud over which the ground is a marsh's open mud, where the scatter plants nothing
// (`PlanetSampler::open_mud_at`: half of MARSH_MUD_SHARE).
const MUD_BARE_FROM: f32 = 0.2;
const MUD_BARE_FULL: f32 = 0.4;
// Cells of the grain: at most a tuft or a shrub in each, drawn in squares of the model's voxel;
// the tufts from two grids turned against each other, so no rows show.
const TUFT_CELL_M: f32 = 1.875;
const SHRUB_CELL_M: f32 = 4.0;
// Cells after which each grid repeats. The place of a pixel is known modulo VARIATION_PERIOD_M
// (30 km), a step of 16000 tuft cells, or of 12800 and 9600 on the turned grid: whole multiples of
// 3200 on both, so no tuft is cut where the place starts over.
const TUFT_CELLS: i32 = 3200;
const SHRUB_CELLS: i32 = 7500;
const GRAIN_VOXEL_M: f32 = 0.25;
// Smallest and largest shrub of the grain, whose cover is near the mean's at the usual slants and
// somewhat over it from straight above.
const SHRUB_RADIUS_M: vec2<f32> = vec2<f32>(0.3, 1.3);
// Metres of ground under a pixel over which the shrubs' grain turns into their mean cover: a
// shrub of a few pixels is a dot.
const SHRUB_GRAIN_FROM_M: f32 = 0.2;
const SHRUB_GRAIN_NONE_M: f32 = 1.1;
// The drifts' cells and the colour noise's steps: vx_core::flora::DRIFT_CELL_M,
// DRIFT_COLOUR_CELL_M and DRIFT_COLOUR_STEPS.
const DRIFT_CELL_M: f32 = 12.0;
const DRIFT_CELLS: i32 = 2500;
const DRIFT_COLOUR_CELL_M: f32 = 40.0;
const DRIFT_COLOUR_CELLS: i32 = 750;
const DRIFT_COLOUR_STEP: f32 = 0.22;
// Share of a drift's middle its flowers tint seen from afar, more than their petals cover, so a
// drift reads from the air.
const DRIFT_TINT: f32 = 0.3;
// Largest share of the ground plants that flower, in the middle of a drift (the scatter's).
const DRIFT_FLOWERS: f32 = 0.6;
// Mean share of the ground plants the scatter's clumps keep (`Rules::clump`).
const CLUMP_MEAN: f32 = 0.8;

// The share of the plants' cover the drawn ones lack at distance `d`: one minus
// vx_core::flora::ground_cover_drawn of ground_keep.
fn plants_missing(d: f32, full_m: f32, range_m: f32) -> f32 {
    if d >= range_m {
        return 1.0;
    }
    let keep = full_m / max(d, full_m) * (1.0 - smoothstep(GROUND_KEEP_END * range_m, range_m, d));
    return 1.0 - min(keep * GROUND_COVER_HELD, 1.0);
}

fn hash_bits(c: vec3<u32>, seed: u32) -> u32 {
    var h = c.x * 0x8da6b343u ^ c.y * 0xd8163841u ^ c.z * 0xcb1ab31fu ^ seed;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    return h ^ (h >> 16u);
}

fn drift_corner(c: vec3<i32>, seed: u32) -> f32 {
    return f32(hash_bits(vec3<u32>(c), seed) >> 8u) / 8388608.0 - 1.0;
}

// vx_core::flora::drift_noise at `x` in cells, `cells` of them per period.
fn drift_noise(x: vec3<f32>, seed: u32, cells: i32) -> f32 {
    let base = floor(x);
    let f = x - base;
    let u = f * f * (3.0 - 2.0 * f);
    let i = vec3<i32>(base);
    let p = vec3<i32>(wrap_cell(i.x, cells), wrap_cell(i.y, cells), wrap_cell(i.z, cells));
    let q = vec3<i32>(next_cell(p.x, cells), next_cell(p.y, cells), next_cell(p.z, cells));
    let a = mix(drift_corner(p, seed), drift_corner(vec3<i32>(q.x, p.y, p.z), seed), u.x);
    let b = mix(drift_corner(vec3<i32>(p.x, q.y, p.z), seed), drift_corner(vec3<i32>(q.x, q.y, p.z), seed), u.x);
    let c = mix(drift_corner(vec3<i32>(p.x, p.y, q.z), seed), drift_corner(vec3<i32>(q.x, p.y, q.z), seed), u.x);
    let d = mix(drift_corner(vec3<i32>(p.x, q.y, q.z), seed), drift_corner(q, seed), u.x);
    return mix(mix(a, b, u.y), mix(c, d, u.y), u.z);
}

// The petal colour of the drift at colour noise `v`, blended over the span in which the scatter
// mixes two colours.
fn petal_colour(v: f32) -> vec3<f32> {
    let e = 0.06;
    var c = mix(PETAL_WHITE, PETAL_YELLOW, smoothstep(-DRIFT_COLOUR_STEP - e, -DRIFT_COLOUR_STEP + e, v));
    c = mix(c, PETAL_PURPLE, smoothstep(-e, e, v));
    return mix(c, PETAL_RED, smoothstep(DRIFT_COLOUR_STEP - e, DRIFT_COLOUR_STEP + e, v));
}

// Tint of the grass tufts by moisture `m` and warmth `w`: `grass_tint` of vegetation.wgsl.
fn tuft_tint(m: f32, w: f32) -> vec3<f32> {
    var t = mix(vec3<f32>(1.5, 1.0, 0.75), vec3<f32>(1.0), smoothstep(0.1, 0.5, m));
    t = mix(t, vec3<f32>(0.6, 0.78, 0.8), smoothstep(0.5, 1.0, m));
    return t * mix(vec3<f32>(0.94, 0.98, 1.06), vec3<f32>(1.06, 1.0, 0.9), w);
}

// The grain at plane position `at_m`: xy the place on the plant of its cell from its centre,
// -1 to 1, z a roll of the plant, 0 to 1, and w 1 on a plant, 0 beside it. A cell holds a plant
// of a radius in `radius_m` with probability `density`, and the grid repeats after `cells`. One
// hash: a plant never leaves its cell.
fn plant_grain(at_m: vec2<f32>, cell_m: f32, cells: i32, radius_m: vec2<f32>, density: f32, salt: u32) -> vec4<f32> {
    let q = at_m / cell_m;
    let base = floor(q);
    let i = vec2<i32>(base);
    let c = vec2<u32>(u32(wrap_cell(i.x, cells)), u32(wrap_cell(i.y, cells)));
    let h = hash_bits(vec3<u32>(c, salt), 0x5bd1e995u);
    let r = mix(radius_m.x, radius_m.y, f32((h >> 24u) & 0xffu) / 255.0);
    let place = vec2<f32>(f32(h & 0xffu), f32((h >> 8u) & 0xffu)) / 255.0;
    let centre = r + place * (cell_m - 2.0 * r);
    let e = (floor(((q - base) * cell_m - centre) / GRAIN_VOXEL_M) + 0.5) * GRAIN_VOXEL_M;
    let inside = max(abs(e.x), abs(e.y)) < r && min(abs(e.x), abs(e.y)) < 0.65 * r;
    let roll = f32((h >> 16u) & 0xffu) / 256.0;
    return vec4<f32>(e / r, fract(roll * 37.0), select(0.0, 1.0, inside && roll < density));
}

// The place `at_m` in the shrubs' grid with every row moved along itself by its own share of a
// cell, so no columns of shrubs show from the air. The row's number is taken modulo the grid's period.
fn shrub_rows(at_m: vec2<f32>) -> vec2<f32> {
    let row = u32(wrap_cell(i32(floor(at_m.y / SHRUB_CELL_M)), SHRUB_CELLS));
    let shift = f32(hash_bits(vec3<u32>(row, 0u, 0u), 0x2545f491u) >> 16u) / 65536.0;
    return vec2<f32>(at_m.x + shift * SHRUB_CELL_M, at_m.y);
}

// 1 where a tuft with the roll `roll` flowers in a drift of strength `flowers`, 0 to 1. Strict:
// the roll of one tuft in 256 is 0, and outside the drifts none flowers.
fn tuft_flowers(roll: f32, flowers: f32) -> f32 {
    return select(0.0, 1.0, roll < flowers * DRIFT_FLOWERS);
}

// The direction in space of the plane vector `v` of axis `axis` (`plane_uv`).
fn plane_vector(v: vec2<f32>, axis: u32) -> vec3<f32> {
    if axis == 0u {
        return vec3<f32>(0.0, v.y, v.x);
    }
    if axis == 1u {
        return vec3<f32>(v.x, 0.0, v.y);
    }
    return vec3<f32>(v, 0.0);
}
// END ground plants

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

// BEGIN S (M4.8)
// Two entry points over one body: `fs_main` for every chunk outside a level change crossfade and
// `fs_fade`, with the dither's discard, for the crossfade's own list, so the discard never costs
// the other chunks their early depth test.
@fragment
fn fs_main(in: VertexOut) -> GBuffer {
    return terrain_gbuffer(in);
}

@fragment
fn fs_fade(in: VertexOut) -> GBuffer {
    if !lod_fade_keeps(in.clip.xy, lod_fade_state(chunks[in.slot].flags, frame.fade_clock)) {
        discard;
    }
    return terrain_gbuffer(in);
}
// END S

// Metres of ground under a pixel over which the textures fade to their mean colour, and the mip
// levels they are moved by at the end: a texel of the last level is the whole tile.
const TILE_FADE_FROM_M: f32 = 0.03;
const TILE_FADE_FULL_M: f32 = 0.2;
const TILE_FADE_LEVELS: f32 = 5.0;
// Share of ice and salt or snow from which level ground shows none of the bed under it.
const CRUST_FROM: f32 = 0.1;
const CRUST_FULL: f32 = 0.35;

fn terrain_gbuffer(in: VertexOut) -> GBuffer {
    let chunk = chunks[in.slot];
    let at = surface_point(in.local_lift.xyz, chunk);
    let n = normalize(in.normal_coarse.xyz);
    var blend = pow(abs(n), vec3<f32>(TRIPLANAR_SHARPNESS));
    blend = blend / (blend.x + blend.y + blend.z);

    let p = at.triplanar_m / frame.camera_offset_m.w;
    let dx = dpdx(p);
    let dy = dpdy(p);
    // The textures repeat every few metres, which drew a grid over ground seen from the air (D74): from `TILE_FADE_FROM_M` of ground under a pixel they turn to
    // coarser levels, down to their mean colour.
    let tile_footprint_m = sqrt(length(dx) * length(dy)) * frame.camera_offset_m.w;
    let coarser = exp2(TILE_FADE_LEVELS * smoothstep(TILE_FADE_FROM_M, TILE_FADE_FULL_M, tile_footprint_m));
    let tdx = dx * coarser;
    let tdy = dy * coarser;
    // BEGIN A (M4.8)
    let map_weight = surface_map_weight(dx, dy);
    // END A
    var weights = array<vec4<f32>, 4>(
        in.weights0,
        in.weights1,
        in.weights2,
        vec4<f32>(in.weight12_tint.x, 0.0, 0.0, 0.0),
    );
    let ones = vec4<f32>(1.0);
    var total = dot(in.weights0, ones) + dot(in.weights1, ones) + dot(in.weights2, ones)
        + in.weight12_tint.x;
    // The vertices of level ice and salt take a share of the bed under them that changes with the
    // place of the surface in its voxel, which drew a weave of the voxel grid over a whole lake
    // (D74): there the bed's rock, soil, sand and mud give way to the crust.
    let crust = in.weights1.y + in.weights1.z;
    if crust > 0.0 {
        let hides = smoothstep(CRUST_FROM, CRUST_FULL, crust / total) * smoothstep(0.97, 0.99, dot(n, at.up));
        let bed = in.weights0.y + in.weights0.z + in.weights1.x + in.weight12_tint.x;
        weights[0].y *= 1.0 - hides;
        weights[0].z *= 1.0 - hides;
        weights[1].x *= 1.0 - hides;
        weights[3].x *= 1.0 - hides;
        total -= bed * hides;
    }
    var albedo = vec4<f32>(0.0);
    var roughness = 0.0;
    var ground = 0.0;
    let moisture = in.weight12_tint.y;
    let warmth = in.weight12_tint.z;
    let canopy = in.weight12_tint.w;
    // The two octaves of the macro variation (D49), each faded out once a pixel spans a quarter
    // of its cell or more, so distant ground does not shimmer. Evaluated where ground or canopy
    // is drawn: the palette's moisture takes them too (M4.8), so a meadow is not one green.
    let ground_weight = in.weights0.z + in.weights0.w + in.weights1.x + in.weights1.w
        + in.weights2.y + in.weights2.z;
    var s = 0.0;
    var m = 0.0;
    var near = 0.0;
    if materials.variation > 0.0 && (ground_weight > 0.0 || canopy > 0.0) {
        let footprint_m = max(length(dx), length(dy)) * frame.camera_offset_m.w;
        let fade_coarse = 1.0 - smoothstep(0.25 * VARIATION_COARSE_M, VARIATION_COARSE_M, footprint_m);
        let fade_fine = 1.0 - smoothstep(0.25 * VARIATION_FINE_M, VARIATION_FINE_M, footprint_m);
        s = in.normal_coarse.w;
        if s > 1.5 {
            s = value_noise(at.world_phase_m / VARIATION_COARSE_M, VARIATION_COARSE_CELLS);
        }
        s *= fade_coarse;
        if fade_fine > 0.0 {
            m = value_noise_plane(at.world_phase_m / VARIATION_FINE_M, n, VARIATION_FINE_CELLS) * fade_fine;
        }
        // Near the camera only: the patches of a meadow a few metres across (M4.8). Only the
        // palette reads it, which only grass 3, dry grass 9 and tundra 10 take.
        let fade_near = 1.0 - smoothstep(0.25 * PALETTE_NEAR_M, PALETTE_NEAR_M, footprint_m);
        if fade_near > 0.0 && in.weights0.w + in.weights2.y + in.weights2.z > 0.0 {
            near = value_noise_plane(at.world_phase_m / PALETTE_NEAR_M, n, PALETTE_NEAR_CELLS) * fade_near;
        }
    }
    if total > 0.0 && map_weight < 1.0 {
        // Once per pixel: the palette is shared by the three grass layers. Its moisture is moved
        // by the variation from at most the last stop (0.8, beyond which the palette is flat), so
        // wet meadows show greener and paler patches too. Id 12 is mud.
        let palette_moisture = clamp(
            min(moisture, 0.8) + PALETTE_MOISTURE_VARIATION * (0.4 * s + 0.3 * m + 0.3 * near),
            0.0,
            1.0,
        );
        let palette = ground_palette(palette_moisture, warmth, in.weight12_tint.x / total);
        // Once per pixel where rock, gravel or red rock is drawn: the rock column (M4.8).
        var rock = MEAN_ROCK;
        if rock_column.enabled != 0u && (in.weights0.y + in.weights1.w + in.weights2.w) > 0.0 {
            let dir = at.up;
            let steep = length(cross(n, dir));
            let bands = BAND_CONTRAST * smoothstep(BAND_SLOPE_FROM, BAND_SLOPE_FULL, steep);
            // The bands only where a slope shows them (M4.8 perf: the mean alone elsewhere).
            rock = rock_mean(dir);
            if bands > 0.0 {
                rock = mix(rock, rock_tint(dir, at.depth_m), bands);
            }
        }
        for (var i = 0u; i <= MAX_WEIGHTED_ID; i++) {
            let weight = weights[i / 4u][i % 4u];
            if weight > 0.0 {
                let share = weight / total;
                var tint = ground_tint(i, palette, moisture, warmth);
                if rock_column.enabled != 0u {
                    tint *= rock_layer_tint(i, rock);
                }
                albedo += triplanar(i, p, tdx, tdy, blend) * vec4<f32>(tint, 1.0) * share;
                roughness += roughness_of(i) * share;
                ground += f32((GROUND_MASK >> i) & 1u) * share;
            }
        }
    } else if map_weight < 1.0 {
        // A vertex without materials renders layer 0, the debug colour.
        albedo = triplanar(0u, p, tdx, tdy, blend);
        roughness = roughness_of(0u);
    }

    // Wet ground is darker and smoother (D58).
    let wet = smoothstep(WET_FROM, 1.0, moisture);
    var rgb = albedo.rgb * mix(1.0, WET_ALBEDO, wet);
    roughness = mix(roughness, min(roughness, WET_ROUGHNESS), wet);
    // Beyond the trees' range the forest is a canopy over the ground (D59); the macro variation
    // below varies it like the ground.
    var openness = albedo.a;
    if canopy > 0.0 {
        rgb = mix(rgb, canopy_albedo(moisture, warmth), canopy);
        roughness = mix(roughness, CANOPY_ROUGHNESS, canopy);
        openness = mix(openness, CANOPY_OPENNESS, canopy);
        ground = max(ground, canopy);
    }
    // BEGIN ground plants (D74)
    let grass_weight = in.weights0.w + in.weights2.y + in.weights2.z;
    var plant_lean = 0.0;
    // Turns the normal to the sides of the grain's plants, so the sun lights them as bodies.
    var plant_side = vec3<f32>(0.0);
    if materials.ground_plants.z + materials.shrubs.z > 0.0 && grass_weight > 0.0 && map_weight < 1.0 && canopy < 1.0 {
        let d = length(at.relative_m);
        let tufts_missing = plants_missing(d, materials.ground_plants.x, materials.ground_plants.y);
        let shrubs_missing = plants_missing(d, materials.shrubs.x, materials.shrubs.y);
        if tufts_missing + shrubs_missing > 0.0 {
            let share = vec3<f32>(in.weights0.w, in.weights2.y, in.weights2.z) / grass_weight;
            let level = max(dot(n, at.up), 0.05);
            let slope = sqrt(max(1.0 - level * level, 0.0)) / level;
            let grows = (1.0 - smoothstep(0.55 * materials.ground_plants.w, materials.ground_plants.w, slope))
                * (1.0 - canopy) * (1.0 - map_weight) * grass_weight / total
                * (1.0 - smoothstep(MUD_BARE_FROM, MUD_BARE_FULL, in.weight12_tint.x / total));
            // The tangent of the view from the surface normal: the plants hide more of the ground
            // the flatter it is seen.
            let facing = clamp(-dot(n, at.relative_m) / d, 0.02, 1.0);
            let slant = sqrt(1.0 - facing * facing) / facing;
            let axis = select(select(2u, 1u, abs(n.y) >= abs(n.z)), 0u, abs(n.x) >= max(abs(n.y), abs(n.z)));
            let plane_m = plane_uv(at.world_phase_m, axis);

            let tuft_density = CLUMP_MEAN * dot(share, vec3<f32>(0.85, 0.7, 0.45));
            let tufts_per_m2 = tuft_density * materials.ground_plants.z;
            let tufts = PLANT_COVER_MAX * (1.0 - exp(-tufts_per_m2 * (TUFT_COVER.x + TUFT_COVER.y * slant)));
            var tuft = TUFT_GRASS * share.x + TUFT_DRY * share.y + TUFT_TUNDRA * share.z;
            // Moved by the patches of the ground, so a far meadow is not one green.
            tuft *= tuft_tint(clamp(moisture + 0.12 * s + 0.12 * m, 0.0, 1.0), warmth);
            // The grain stands out of the mean cover while a pixel resolves it.
            let tuft_detail = 1.0 - smoothstep(0.2, 0.7, tile_footprint_m);
            var cover = tufts;
            var flowers = 0.0;
            var petals = vec3<f32>(0.0);
            // The meadow factor of the scatter, the temperature from the warmth class.
            let meadow = smoothstep(0.1, 0.33, warmth) * (1.0 - 0.8 * smoothstep(0.7, 1.0, warmth))
                * smoothstep(0.3, 0.45, moisture) * (1.0 - smoothstep(0.92, 1.0, moisture)) * (1.0 - share.z);
            if meadow > 0.0 && tufts_missing > 0.0 && materials.ground_plants.z > 0.0 {
                let drift = drift_noise(at.world_phase_m / DRIFT_CELL_M, materials.drift_seed, DRIFT_CELLS);
                flowers = meadow * smoothstep(0.1, 0.45, drift) * (1.0 - smoothstep(3.0, 12.0, tile_footprint_m));
                // Broken up by the patches of the meadow, so no drift is an even stain.
                flowers *= clamp(0.6 + 0.8 * near + 0.4 * m, 0.15, 1.0);
                if flowers > 0.0 {
                    petals = petal_colour(drift_noise(at.world_phase_m / DRIFT_COLOUR_CELL_M, ~materials.drift_seed, DRIFT_COLOUR_CELLS));
                }
            }
            var bloom = flowers * DRIFT_TINT;
            if tuft_detail > 0.0 && tufts_missing > 0.0 {
                let per_cell = 0.5 * tufts_per_m2 * TUFT_CELL_M * TUFT_CELL_M;
                let turned_m = vec2<f32>(0.8 * plane_m.x - 0.6 * plane_m.y, 0.6 * plane_m.x + 0.8 * plane_m.y);
                var grain = plant_grain(plane_m, TUFT_CELL_M, TUFT_CELLS, vec2<f32>(0.3, 0.55), per_cell, axis);
                if grain.w == 0.0 {
                    grain = plant_grain(turned_m, TUFT_CELL_M, TUFT_CELLS, vec2<f32>(0.3, 0.55), per_cell, axis + 8u);
                    grain = vec4<f32>(0.8 * grain.x + 0.6 * grain.y, 0.8 * grain.y - 0.6 * grain.x, grain.zw);
                }
                // Out of the mean cover: the plants themselves whole, the ground between them
                // partly bare.
                cover = mix(cover, mix(0.5 * cover, 1.0, grain.w), tuft_detail);
                tuft *= mix(1.0, 0.8 + 0.4 * grain.z, tuft_detail * grain.w);
                let flower = grain.w * tuft_flowers(grain.z, flowers);
                bloom = mix(bloom, mix(0.4 * bloom, 0.9, flower), tuft_detail);
                plant_side = plane_vector(grain.xy, axis) * (0.25 * grain.w * tuft_detail * tufts_missing * grows);
            }
            let tuft_share = cover * tufts_missing * grows;
            rgb = mix(rgb, tuft, tuft_share);
            rgb = mix(rgb, petals, bloom * tufts_missing * grows);

            // Shrubs as the scatter's density without the forest's mantle.
            let shrub_density = (0.1 + 0.32 * smoothstep(0.2, 0.65, moisture)) * smoothstep(0.0, 0.33, warmth);
            let shrubs = PLANT_COVER_MAX
                * (1.0 - exp(-shrub_density * materials.shrubs.z * (SHRUB_COVER.x + SHRUB_COVER.y * slant)));
            var shrub_cover = shrubs;
            let shrub_detail = 1.0 - smoothstep(SHRUB_GRAIN_FROM_M, SHRUB_GRAIN_NONE_M, tile_footprint_m);
            var leaf = SHRUB_LEAF;
            if shrub_detail > 0.0 && shrubs_missing > 0.0 {
                let grain = plant_grain(shrub_rows(plane_m), SHRUB_CELL_M, SHRUB_CELLS, SHRUB_RADIUS_M,
                    clamp(1.0 + 1.5 * m + 0.8 * near, 0.15, 2.0) * shrub_density * materials.shrubs.z * SHRUB_CELL_M * SHRUB_CELL_M, axis + 4u);
                shrub_cover = mix(shrubs, mix(0.3 * shrubs, 1.0, grain.w), shrub_detail);
                leaf *= mix(1.0, 0.8 + 0.6 * grain.z, shrub_detail);
                plant_side = mix(plant_side, 0.4 * plane_vector(grain.xy, axis),
                    grain.w * shrub_detail * shrubs_missing * grows);
            }
            let shrub_share = shrub_cover * shrubs_missing * grows;
            rgb = mix(rgb, leaf, shrub_share);
            plant_lean = max(tuft_share, shrub_share);
            openness = mix(openness, 0.75, plant_lean);
        }
    }
    // END ground plants
    // BEGIN A (M4.8)
    if map_weight > 0.0 {
        let map_albedo = surface_map_albedo(at.up, dx, dy);
        rgb = mix(rgb, map_albedo, map_weight);
        roughness = mix(roughness, SURFACE_MAP_ROUGHNESS, map_weight);
        openness = mix(openness, SURFACE_MAP_OPENNESS, map_weight);
        ground = mix(ground, 1.0, map_weight);
    }
    // END A
    if materials.variation > 0.0 && ground > 0.0 {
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
        let px = dpdx(in.local_lift.xyz);
        let py = dpdy(in.local_lift.xyz);
        let lx = length(px);
        let ly = length(py);
        if lx > 1.0e-6 && ly > 1.0e-6 {
            // The gradient between texels a pixel skips is noise: at a slant it drew dark and
            // bright dashes over level ground, so the bump fades with the pixel's footprint.
            let seen = 1.0 - smoothstep(DETAIL_NORMAL_FULL_M, DETAIL_NORMAL_NONE_M, max(lx, ly));
            let bump = dhdx * (px / lx) + dhdy * (py / ly);
            normal = normalize(n - materials.detail_normal * seen * bump);
        }
    }

    // Plants seen at a slant show their sides that face the viewer, as the far canopy (D74).
    if plant_lean > 0.0 {
        normal = normalize(normal + plant_side - 0.4 * plant_lean * normalize(at.relative_m));
    }

    // BEGIN V (M4.8)
    // Derivatives in uniform control flow, used only where the canopy is.
    let relief_dpx = dpdx(in.local_lift.xyz);
    let relief_dpy = dpdy(in.local_lift.xyz);
    let lift_dx = dpdx(in.local_lift.w);
    let lift_dy = dpdy(in.local_lift.w);
    if canopy > 0.0 && canopy_relief.scale > 0.0 {
        // The lifted shell's own slope: forest edges stand as lit or shaded walls.
        normal = tilt_by_height(normal, relief_dpx, relief_dpy, lift_dx, lift_dy);
        // The crown detail by the camera distance.
        let crown_weight = canopy
            * smoothstep(canopy_relief.crown_from_m, canopy_relief.full_m, length(at.relative_m));
        if crown_weight > 0.0 {
            // Seen at a slant a stand shows the sides of its crowns that face the viewer, not its
            // level top: the mean normal leans halfway to the view, as the impostors' does.
            normal = normalize(normal - crown_weight * normalize(at.relative_m));
            let footprint = max(length(relief_dpx), length(relief_dpy));
            let detail = 1.0 - smoothstep(0.3 * CROWN_M, 1.5 * CROWN_M, footprint);
            var gaps = 1.0;
            if detail > 0.0 {
                // Crowns as the bumps of a value noise of the crown cell; the gradient by forward
                // differences along two directions in the surface's plane.
                let x = at.world_phase_m / CROWN_M;
                let h = value_noise(x, CROWN_CELLS);
                let e = 0.25;
                let t1 = normalize(cross(n, select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.x) > 0.7)));
                let t2 = cross(n, t1);
                let tangent = (t1 * (value_noise(x + e * t1, CROWN_CELLS) - h)
                    + t2 * (value_noise(x + e * t2, CROWN_CELLS) - h)) / e;
                normal = normalize(normal - CROWN_BUMP * detail * crown_weight * tangent);
                let top = smoothstep(-0.6, 0.7, h);
                gaps = mix(gaps, mix(CROWN_GAP, CROWN_TOP, top), detail);
                openness = mix(openness, mix(openness, 0.25 + 0.75 * top, crown_weight), detail);
            }
            // The surface map's canopy colour is the mean already.
            rgb = rgb * mix(1.0, gaps, crown_weight * (1.0 - map_weight));
        }
    }
    // END V
    var out: GBuffer;
    out.albedo = vec4<f32>(rgb, roughness);
    let level_code = clamp(round(log2(chunk.voxel_size_m)) + GROUND_LEVEL_BIAS, 1.0, 31.0);
    out.normal = vec4<f32>(normal * (1.0 + level_code), 1.0 - openness);
    return out;
}
