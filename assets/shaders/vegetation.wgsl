// The vegetation (D59, D63): instanced fine voxel models drawn after the terrain into the same
// G-buffer (albedo with the GGX roughness in alpha, the normal with the cavity in w, D39), so the
// lighting pass lights them with no change, and depth only into the near shadow cascades (D37).
// Each draw is one model level of one view; the instances come from the visible lists of
// `vegetation_cull.wgsl` (positions relative to the camera, D4), the vertices are pulled from the
// model pool. A model's up is the radial up at the instance, its yaw turns it about that axis.
// Both vertex entry points share `place`, so the sway and every placement agree between the
// G-buffer and the shadows. Trees in the crossfade band to their impostors (M4.8 V) draw through
// `fs_fade`, which drops the pixels the impostor of `impostor.wgsl` draws (the same dither), and
// so do the levels of a model that share an instance about to change its level.
//
// `Frame` repeats the definition in `terrain.wgsl`; `Vegetation`, `DrawView` and `Model` match
// `DrawUniform`, `DrawViewEntry` and `ModelEntry` in `crates/vx_render/src/vegetation.rs`;
// `ModelVertex` matches `vx_core::flora::ModelVertex`; `PassView` matches `PassView` in
// `crates/vx_render/src/shadow.rs` (engineering rule 9).

struct Frame {
    view_proj: mat4x4<f32>,
    planes: array<vec4<f32>, 6>,
    camera_offset_m: vec4<f32>,
    // xyz: planet centre relative to the camera.
    planet: vec4<f32>,
    slot_count: u32,
    zero: u32,
    pad0: u32,
    pad1: u32,
};

struct Vegetation {
    // Simulation time in seconds, wrapped (WaterView::time_s).
    time_s: f32,
    // Sway amplitude at the top of a model as a share of its height; 0 holds it still.
    sway: f32,
    // The crossfade band from a tree's model to its impostor (M4.8 V); equal ends draw no band.
    fade_from_m: f32,
    fade_to_m: f32,
    // Distance of the first coarser level for a voxel share of 1.
    lod_m: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
};

struct Visible {
    position_m: vec3<f32>,
    packed: u32,
};

struct ModelVertex {
    position: u32,
    paint: u32,
};

struct Model {
    radius_m: f32,
    height_m: f32,
    lod_scale: f32,
    layer: u32,
    first_draw: u32,
    lods: u32,
    // Full detail voxel edge in metres, as bits.
    voxel_bits: u32,
    pad: u32,
};

// One draw: the view and draw whose list it reads, the model and its level.
struct DrawView {
    slot: u32,
    model: u32,
    lod: u32,
    pad: u32,
};

struct PassView {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<uniform> vegetation: Vegetation;
@group(0) @binding(2) var<storage, read> visible: array<Visible>;
@group(0) @binding(3) var<storage, read> bases: array<u32>;
@group(0) @binding(4) var<storage, read> vertices: array<ModelVertex>;
@group(0) @binding(5) var<storage, read> models: array<Model>;
@group(1) @binding(0) var<uniform> draw: DrawView;
@group(2) @binding(0) var<uniform> pass_view: PassView;

// Set where the device has no unclipped depth: shadow depth is clamped at 0 per vertex instead.
override PANCAKE: bool = false;

// vx_core::flora::MODEL_ORIGIN_XZ and MODEL_ORIGIN_Y.
const ORIGIN_XZ: f32 = 512.0;
const ORIGIN_Y: f32 = 64.0;
// vx_core::flora::CLASS_FOLIAGE and CLASS_GROUND_TINT.
const CLASS_FOLIAGE: u32 = 4u;
const CLASS_GROUND_TINT: u32 = 8u;
const TAU: f32 = 6.2831853;
const GROUND_LAYER: u32 = 3u;
// vx_render::vegetation::LOD_BAND.
const LOD_BAND: f32 = 0.2;

struct Placed {
    position_m: vec3<f32>,
    normal: vec3<f32>,
    // Model space corner in full detail voxels.
    model: vec3<f32>,
};

fn face_normal(face: u32) -> vec3<f32> {
    var n = vec3<f32>(0.0);
    n[face / 2u] = select(1.0, -1.0, (face & 1u) == 1u);
    return n;
}

// The instance's model vertex in camera relative metres, turned to its radial up and yaw.
fn place(instance: u32, vertex: u32) -> Placed {
    let inst = visible[bases[draw.slot] + instance];
    let v = vertices[vertex];
    let model = models[draw.model];
    let corner = vec3<f32>(
        f32(v.position & 0x3ffu) - ORIGIN_XZ,
        f32((v.position >> 10u) & 0xfffu) - ORIGIN_Y,
        f32(v.position >> 22u) - ORIGIN_XZ,
    );
    let scale = f32(inst.packed >> 24u) / 64.0 * bitcast<f32>(model.voxel_bits);
    let yaw = f32((inst.packed >> 8u) & 0xffu) * (TAU / 256.0);
    let up = normalize(inst.position_m - frame.planet.xyz);
    let axis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(up.y) < 0.9);
    let e1 = normalize(cross(axis, up));
    let e2 = cross(up, e1);
    let east = e1 * cos(yaw) + e2 * sin(yaw);
    // Right handed like the model's axes (x cross y is z), so faces keep their winding.
    let north = cross(east, up);
    var local = corner * scale;
    let material = v.paint >> 27u;
    if (material & CLASS_FOLIAGE) != 0u && vegetation.sway > 0.0 && corner.y > 0.0 {
        // A gentle sway (no wind physics): zero at the base, growing with the square of the
        // height, out of phase between instances.
        let h = corner.y * scale / max(model.height_m * f32(inst.packed >> 24u) / 64.0, 0.1);
        let phase = f32(inst.packed & 0xffffu) * 0.0123;
        let w = vegetation.sway * model.height_m * h * h;
        local.x += w * sin(vegetation.time_s * 1.3 + phase);
        local.z += 0.6 * w * sin(vegetation.time_s * 1.9 + phase * 1.7);
    }
    var out: Placed;
    out.position_m = inst.position_m + east * local.x + up * local.y + north * local.z;
    let n = face_normal((v.paint >> 24u) & 7u);
    out.normal = east * n.x + up * n.y + north * n.z;
    out.model = corner;
    return out;
}

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) albedo: vec3<f32>,
    // Model space position in voxels of the drawn level, for the per voxel shading.
    @location(2) cell: vec3<f32>,
    @location(3) @interpolate(flat) roughness: f32,
    // The dither values this level draws, from x up to y: the rest are the impostor's (M4.8 V)
    // and the neighbouring levels'.
    @location(4) @interpolate(flat) band: vec2<f32>,
};

// The levels of `model` passed at distance `d`: level n ends and level n + 1 begins at n.
fn lod_steps(model: Model, d: f32) -> f32 {
    return log2(max(d, 1.0e-3) / (vegetation.lod_m * model.lod_scale))
        * select(1.0, 0.5, model.layer == GROUND_LAYER);
}

// The dither values level `lod` of `model` draws at distance `d`: from the start of the band
// before a change the next level takes them over from 0 up.
fn lod_band(model: Model, lod: u32, d: f32) -> vec2<f32> {
    let steps = lod_steps(model, d);
    var band = vec2<f32>(0.0, 1.0);
    if lod + 1u < model.lods {
        band.x = clamp((steps - f32(lod)) / LOD_BAND + 1.0, 0.0, 1.0);
    }
    if lod > 0u {
        band.y = clamp((steps - f32(lod - 1u)) / LOD_BAND + 1.0, 0.0, 1.0);
    }
    return band;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}

// Albedo multipliers of the ground tint of grass (D58) by the instance's moisture (0 to 1) over
// the tufts' middle colour: dry ground yellows, wet ground deepens, as in `terrain.wgsl`.
fn grass_tint(m: f32, warmth: f32) -> vec3<f32> {
    var t = mix(vec3<f32>(1.5, 1.0, 0.75), vec3<f32>(1.0), smoothstep(0.1, 0.5, m));
    t = mix(t, vec3<f32>(0.6, 0.78, 0.8), smoothstep(0.5, 1.0, m));
    let warm = mix(vec3<f32>(0.94, 0.98, 1.06), vec3<f32>(1.06, 1.0, 0.9), warmth);
    return t * warm;
}

// GGX roughness of the four roughness classes: bark, leaf, rock, petal.
const ROUGHNESS: vec4<f32> = vec4<f32>(0.9, 0.72, 0.82, 0.6);

@vertex
fn vs_main(@builtin(instance_index) instance: u32, @builtin(vertex_index) vertex: u32) -> VertexOut {
    let p = place(instance, vertex);
    let inst = visible[bases[draw.slot] + instance];
    let v = vertices[vertex];
    var out: VertexOut;
    out.clip = frame.view_proj * vec4<f32>(p.position_m, 1.0);
    out.normal = p.normal;
    let rgb = vec3<f32>(f32(v.paint & 0xffu), f32((v.paint >> 8u) & 0xffu), f32((v.paint >> 16u) & 0xffu)) / 255.0;
    var albedo = srgb_to_linear(rgb);
    let tint = (inst.packed >> 16u) & 0xffu;
    let material = v.paint >> 27u;
    if (material & CLASS_GROUND_TINT) != 0u {
        albedo *= grass_tint(f32(tint & 0xfu) / 15.0, f32((tint >> 4u) & 3u) / 3.0);
    }
    // A colour jitter per instance.
    let jitter = f32(tint >> 6u) / 3.0 - 0.5;
    albedo *= vec3<f32>(1.0 + 0.08 * jitter, 1.0 + 0.04 * jitter, 1.0 - 0.06 * jitter);
    out.albedo = albedo;
    // A quarter voxel behind the face, so `floor` picks the voxel the face belongs to.
    out.cell = p.model / f32(1u << draw.lod) - face_normal((v.paint >> 24u) & 7u) * 0.25;
    out.roughness = ROUGHNESS[material & 3u];
    let d = length(inst.position_m);
    out.band = lod_band(models[draw.model], draw.lod, d);
    if vegetation.fade_to_m > vegetation.fade_from_m && models[draw.model].layer == 0u {
        out.band.x = max(out.band.x, smoothstep(vegetation.fade_from_m, vegetation.fade_to_m, d));
    }
    return out;
}

fn cell_hash(c: vec3<i32>) -> f32 {
    var h = bitcast<u32>(c.x) * 0x8da6b343u ^ bitcast<u32>(c.y) * 0xd8163841u ^ bitcast<u32>(c.z) * 0xcb1ab31fu;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    h = h ^ (h >> 16u);
    return f32(h >> 8u) / 16777216.0;
}

struct GBuffer {
    @location(0) albedo: vec4<f32>,
    @location(1) normal: vec4<f32>,
};

fn shade(in: VertexOut) -> GBuffer {
    // Each voxel of the drawn level gets its own shade, so a merged face still reads as blocks.
    let shade = 0.86 + 0.28 * cell_hash(vec3<i32>(floor(in.cell)));
    var out: GBuffer;
    out.albedo = vec4<f32>(in.albedo * shade, in.roughness);
    out.normal = vec4<f32>(normalize(in.normal), 0.0);
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> GBuffer {
    return shade(in);
}

// Interleaved gradient noise (Jimenez 2014) of the pixel, 0 to 1: the crossfade's dither, the
// same function in `impostor.wgsl`, so the model and the impostor share out each pixel.
fn crossfade_noise(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

// A model in a crossfade band: the pixels the impostor (M4.8 V) or the neighbouring level takes
// are left to it.
@fragment
fn fs_fade(in: VertexOut) -> GBuffer {
    let noise = crossfade_noise(in.clip.xy);
    if noise < in.band.x || noise >= in.band.y {
        discard;
    }
    return shade(in);
}

@vertex
fn vs_shadow(@builtin(instance_index) instance: u32, @builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let p = place(instance, vertex);
    var clip = pass_view.view_proj * vec4<f32>(p.position_m, 1.0);
    if PANCAKE {
        clip.z = max(clip.z, 0.0);
    }
    return clip;
}
