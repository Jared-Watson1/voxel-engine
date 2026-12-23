// The bake of the tree impostors (M4.8 V): `vs_bake` and `fs_bake` render one view of one tree
// model into its tile of the supersampled bake targets, `downsample` halves the bake targets into
// the atlas's first level and each level into the next. `impostor.wgsl` documents the atlas and
// draws it; the shared definitions below repeat its own (engineering rule 9: `Model`, `Bake` and
// `Down` match `ModelEntry`, `BakeEntry` and `DownEntry` in
// `crates/vx_render/src/vegetation/impostor.rs`, `ModelVertex` matches
// `vx_core::flora::ModelVertex`).

struct Model {
    // Bounding sphere radius about the point half way up, metres at scale 1.
    radius_m: f32,
    height_m: f32,
    lod_scale: f32,
    layer: u32,
    first_draw: u32,
    lods: u32,
    // Full detail voxel edge in metres, as bits.
    voxel_bits: u32,
    // Layer of the model's impostor in the atlas.
    impostor: u32,
};

struct ModelVertex {
    position: u32,
    paint: u32,
};

struct Bake {
    model: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

struct Down {
    // 1 when the source is an atlas level (premultiplied, sRGB encoded colour), 0 when it is
    // the bake targets (straight linear colour, coverage 0 or 1).
    from_atlas: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

// vegetation/impostor.rs IMPOSTOR_FRAMES: views per side of the hemi-octahedral grid.
const FRAMES: u32 = 8u;
// The quad's half size over the model's bounding radius, a margin
// so the coarse levels of the atlas do not bleed between views.
const EXTENT: f32 = 1.05;
// vx_core::flora::MODEL_ORIGIN_XZ and MODEL_ORIGIN_Y.
const ORIGIN_XZ: f32 = 512.0;
const ORIGIN_Y: f32 = 64.0;
// ---------------------------------------------------------------------------------------------
// Shared

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let low = c * 12.92;
    let high = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(high, low, c <= vec3<f32>(0.0031308));
}

// The unit view direction (model space, y up) of grid point `g` (0 to FRAMES - 1 on each axis):
// the hemi-octahedral map, whose square's centre is the view from straight above and whose
// edges are the horizon.
fn frame_direction(g: vec2<f32>) -> vec3<f32> {
    let o = g / f32(FRAMES - 1u) * 2.0 - 1.0;
    let q = vec2<f32>(0.5 * (o.x - o.y), 0.5 * (o.x + o.y));
    return normalize(vec3<f32>(q.x, 1.0 - abs(q.x) - abs(q.y), q.y));
}

// Right and up of the view along `f`, so the model's up stays up on the horizon views.
fn frame_basis(f: vec3<f32>) -> array<vec3<f32>, 2> {
    var right = vec3<f32>(1.0, 0.0, 0.0);
    let c = cross(vec3<f32>(0.0, 1.0, 0.0), f);
    if dot(c, c) > 1.0e-8 {
        right = normalize(c);
    }
    return array<vec3<f32>, 2>(right, cross(f, right));
}

fn face_normal(face: u32) -> vec3<f32> {
    var n = vec3<f32>(0.0);
    n[face / 2u] = select(1.0, -1.0, (face & 1u) == 1u);
    return n;
}

fn cell_hash(c: vec3<i32>) -> f32 {
    var h = bitcast<u32>(c.x) * 0x8da6b343u ^ bitcast<u32>(c.y) * 0xd8163841u ^ bitcast<u32>(c.z) * 0xcb1ab31fu;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    h = h ^ (h >> 16u);
    return f32(h >> 8u) / 16777216.0;
}

// ---------------------------------------------------------------------------------------------
// Bake

@group(0) @binding(0) var<storage, read> bake_vertices: array<ModelVertex>;
@group(0) @binding(1) var<storage, read> bake_models: array<Model>;
@group(0) @binding(2) var<uniform> bake: Bake;

struct BakeOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) albedo: vec3<f32>,
    // Model space position in full detail voxels, a quarter voxel behind the face.
    @location(2) cell: vec3<f32>,
    // Depth along the view towards the viewer over the extent, -1 to 1.
    @location(3) depth: f32,
};

// One corner of the model in the view of grid point `frame` (the instance index, row major).
@vertex
fn vs_bake(@builtin(instance_index) frame: u32, @builtin(vertex_index) vertex: u32) -> BakeOut {
    let model = bake_models[bake.model];
    let v = bake_vertices[vertex];
    let corner = vec3<f32>(
        f32(v.position & 0x3ffu) - ORIGIN_XZ,
        f32((v.position >> 10u) & 0xfffu) - ORIGIN_Y,
        f32(v.position >> 22u) - ORIGIN_XZ,
    );
    let voxel = bitcast<f32>(model.voxel_bits);
    let extent = model.radius_m * EXTENT;
    let q = corner * voxel - vec3<f32>(0.0, 0.5 * model.height_m, 0.0);
    let f = frame_direction(vec2<f32>(f32(frame % FRAMES), f32(frame / FRAMES)));
    let basis = frame_basis(f);
    let toward = dot(q, f) / extent;
    var out: BakeOut;
    out.clip = vec4<f32>(dot(q, basis[0]) / extent, dot(q, basis[1]) / extent, 0.5 - 0.5 * toward, 1.0);
    let face = (v.paint >> 24u) & 7u;
    out.normal = face_normal(face);
    let rgb = vec3<f32>(f32(v.paint & 0xffu), f32((v.paint >> 8u) & 0xffu), f32((v.paint >> 16u) & 0xffu)) / 255.0;
    out.albedo = srgb_to_linear(rgb);
    out.cell = corner - face_normal(face) * 0.25;
    out.depth = toward;
    return out;
}

struct BakeTargets {
    @location(0) albedo: vec4<f32>,
    @location(1) normal: vec4<f32>,
};

@fragment
fn fs_bake(in: BakeOut) -> BakeTargets {
    // The models' own per voxel shade (`vegetation.wgsl`), at full detail.
    let shade = 0.86 + 0.28 * cell_hash(vec3<i32>(floor(in.cell)));
    var out: BakeTargets;
    out.albedo = vec4<f32>(in.albedo * shade, 1.0);
    out.normal = vec4<f32>(normalize(in.normal) * 0.5 + 0.5, in.depth * 0.5 + 0.5);
    return out;
}

// ---------------------------------------------------------------------------------------------
// Downsample

@group(0) @binding(3) var down_albedo: texture_2d<f32>;
@group(0) @binding(4) var down_normal: texture_2d<f32>;
@group(0) @binding(5) var out_albedo: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(6) var out_normal: texture_storage_2d<rgba8unorm, write>;
@group(1) @binding(0) var<uniform> down: Down;

// Each texel of the next level from the 2 x 2 texels under it, coverage weighted: the colour
// and the normal and depth are stored premultiplied by the coverage, so filtering never darkens
// a crown's edge or bends its normals towards the empty background.
@compute @workgroup_size(8, 8)
fn downsample(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out_albedo);
    if id.x >= size.x || id.y >= size.y {
        return;
    }
    var colour = vec3<f32>(0.0);
    var cover = 0.0;
    var normal = vec4<f32>(0.0);
    for (var k = 0u; k < 4u; k++) {
        let src = vec2<i32>(id.xy * 2u + vec2<u32>(k & 1u, k >> 1u));
        let a = textureLoad(down_albedo, src, 0);
        let n = textureLoad(down_normal, src, 0);
        if down.from_atlas != 0u {
            colour += srgb_to_linear(a.rgb);
            normal += n;
        } else {
            colour += a.rgb * a.a;
            normal += n * a.a;
        }
        cover += a.a;
    }
    textureStore(out_albedo, vec2<i32>(id.xy), vec4<f32>(linear_to_srgb(colour * 0.25), cover * 0.25));
    textureStore(out_normal, vec2<i32>(id.xy), normal * 0.25);
}

