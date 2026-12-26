// Instance culling of the vegetation (D59): every resident instance is tested against each view
// of the frame (the main view and the near shadow cascades), given the level of detail its
// distance from the camera picks, and appended to that view's list of its model level, so one
// indexed indirect draw per model level and view draws them all. Four dispatches in one compute
// pass: `reset` clears the counters, `count` counts each draw's instances, `prefix` gives each
// draw its region and writes its indirect arguments and each view's impostor draw's, `write`
// fills the regions. `count` and `write` run the same test, so their decisions agree; `count`
// also appends the trees drawn as impostors to the view's impostor list (M4.8 V). Units are
// metres; positions are relative to the camera, built from the batch's offset from the render
// origin (D4, D23).
//
// Far trees (M4.8 V): a tree is kept while its thinning roll (from its yaw, the same in every
// chunk level) is below the share kept at its distance, `tree_keep`, and the kept ones grow by
// the inverse square root of the share; the model draws to the end of the crossfade band and the
// impostor from its start, each dithered against the other in `vegetation.wgsl` and
// `impostor.wgsl`.
//
// A model changes its level the same way in the main view: in the last `LOD_BAND` before the
// change the instance is in the lists of both levels, which `vegetation.wgsl` dithers.
//
// `Frame` repeats the definition in `terrain.wgsl`; `Params`, `ClearBox`, `View`, `Batch`, `Model`, `Draw`
// and `Args` match `CullParams`, its `clear`, `ViewEntry`, `BatchEntry`, `ModelEntry`, `DrawEntry` and
// `wgpu::util::DrawIndexedIndirectArgs` in `crates/vx_render/src/vegetation.rs`; `Instance`
// matches `vx_core::flora::PackedInstance` (engineering rule 9).

struct Frame {
    view_proj: mat4x4<f32>,
    planes: array<vec4<f32>, 6>,
    camera_offset_m: vec4<f32>,
    // xyz: planet centre relative to the camera.
    planet: vec4<f32>,
    slot_count: u32,
    zero: u32,
    // The crossfades' clock in ticks modulo 256 (M4.8 S).
    fade_clock: u32,
    pad1: u32,
};

struct Params {
    // Draw distance of each layer (trees, boulders, shrubs, ground plants).
    range_m: vec4<f32>,
    // x: distance of the first coarser level for a voxel share of 1. y: distance from which
    // trees thin out. z: smallest share of the trees kept. w: share of each layer's range over
    // which its instances shrink away at the end.
    lod: vec4<f32>,
    // x: 1 when trees draw as impostors. y and z: the crossfade band from the model to the
    // impostor. w: 0.
    impostor: vec4<f32>,
    // Distances within which every shrub (x) and ground plant (y) is drawn; beyond, they thin
    // to nothing at their range (D74). zw: 0.
    full: vec4<f32>,
    view_count: u32,
    draw_count: u32,
    batch_count: u32,
    // Index of the first write cursor in `counters`.
    counter_stride: u32,
    // Boxes of `clear` in use.
    clear_count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    clear: array<ClearBox, MAX_CLEAR_BOXES>,
};

// A box about a ship in which no plant stands (D91): the rows that take a position relative to the
// camera into the box, -1 to 1 along each axis.
struct ClearBox {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
};

struct View {
    // Inside positive; the sixth plane always passes for the main view (far plane at infinity).
    // A shadow view adds the planes that bound its casters to its receivers (terrain_cull.wgsl);
    // unused planes always pass.
    planes: array<vec4<f32>, VIEW_PLANES>,
    // x: first instance of the view's region in the visible list. y: instances the region holds.
    // z: 1 to leave out the ground plants (shadow views). w: bit 0 the view draws models, bit 1
    // impostors.
    region: vec4<u32>,
    // x: first record of the view's region in the impostor list. y: records it holds. z and w: 0.
    impostor: vec4<u32>,
};

struct Batch {
    // Origin of the owning chunk relative to the render origin.
    offset_m: vec3<f32>,
    // Metres per unit of the instances' chunk local positions.
    unit_m: f32,
    // Bounding sphere of the batch's instances, centre relative to the chunk origin.
    centre_m: vec3<f32>,
    radius_m: f32,
    first: u32,
    count: u32,
    // Bit 0: visible. Bits 1, 2 and 16 to 23: the level change crossfade, as the chunk table's
    // (terrain.wgsl). Bits 4 to 7: the layers that grow or shrink with it (`fade_scale`).
    flags: u32,
    pad: u32,
};

struct Instance {
    w0: u32,
    w1: u32,
    w2: u32,
};

struct Model {
    // Bounding sphere radius about the point half way up, metres at scale 1.
    radius_m: f32,
    height_m: f32,
    // The level of detail distances' factor (half for the half voxel ground plants).
    lod_scale: f32,
    layer: u32,
    first_draw: u32,
    lods: u32,
    voxel_bits: u32,
    // Layer of the model's impostor in the atlas, `NO_IMPOSTOR` for none.
    impostor: u32,
};


struct Draw {
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
    model: u32,
};

struct Args {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

// A visible instance: its position relative to the camera, and the model (bits 0 to 7), yaw
// (8 to 15), tint (16 to 23) and scale in 1/64 (24 to 31).
struct Visible {
    position_m: vec3<f32>,
    packed: u32,
};

// vegetation.rs MAX_VIEWS: the main view and one per shadow cascade.
const MAX_VIEWS: u32 = 5u;
// vegetation.rs MAX_CLEAR_BOXES: two per ship.
const MAX_CLEAR_BOXES: u32 = 16u;

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<uniform> views: array<View, MAX_VIEWS>;
@group(0) @binding(3) var<storage, read> batches: array<Batch>;
@group(0) @binding(4) var<storage, read> instances: array<Instance>;
@group(0) @binding(5) var<storage, read> models: array<Model>;
@group(0) @binding(6) var<storage, read> draws: array<Draw>;
// Per view and draw: the instance count, then from `counter_stride` on the write cursor.
@group(0) @binding(7) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> bases: array<u32>;
@group(0) @binding(9) var<storage, read_write> args: array<Args>;
@group(0) @binding(10) var<storage, read_write> visible: array<Visible>;
// The impostors share the buffers above, within the eight storage buffers a stage may bind
// everywhere: per view the impostor records appended are `counters[2 * counter_stride + view]`,
// the view's impostor list is a region of `visible` and its draw's arguments are
// `args[counter_stride + view]`, read as `wgpu::util::DrawIndirectArgs` (its first four words).

// crates/vx_render/src/cull.rs VIEW_PLANES.
const VIEW_PLANES: u32 = 12u;
const WORKGROUP: u32 = 64u;
const INSTANCE_UNIT_SCALE: f32 = 64.0;
const GROUND_LAYER: u32 = 3u;
const TREE_LAYER: u32 = 0u;
const SHRUB_LAYER: u32 = 2u;
const NO_IMPOSTOR: u32 = 0xffffffffu;
const VIEW_MODELS: u32 = 1u;
const VIEW_IMPOSTORS: u32 = 2u;
// vx_render::vegetation::LOD_BAND.
const LOD_BAND: f32 = 0.2;

// vx_core::flora::thin_roll of the yaw in bits 0 to 7: its bits reversed.
fn thin_roll(yaw: u32) -> f32 {
    return (f32(reverseBits(yaw & 0xffu) >> 24u) + 0.5) / 256.0;
}

// vx_core::flora::far_tree_keep.
fn tree_keep(d: f32) -> f32 {
    if d <= params.lod.y {
        return 1.0;
    }
    return max(params.lod.y / d, params.lod.z);
}

// vx_core::flora::GROUND_KEEP_END and GROUND_GROWTH_MAX.
const GROUND_KEEP_END: f32 = 0.55;
const GROUND_GROWTH_MAX: f32 = 1.5;
// vx_core::flora::GROUND_SHRINK.
const GROUND_SHRINK: f32 = 0.3;

// vx_core::flora::ground_keep.
fn ground_keep(d: f32, full_m: f32, range_m: f32) -> f32 {
    return full_m / max(d, full_m) * (1.0 - smoothstep(GROUND_KEEP_END * range_m, range_m, d));
}

// vx_core::flora::ground_scale at the kept share of distance `d` (D74).
fn ground_scale(roll: f32, d: f32, full_m: f32, range_m: f32) -> f32 {
    let keep = ground_keep(d, full_m, range_m);
    if roll >= keep {
        return 0.0;
    }
    if keep >= 1.0 {
        return 1.0;
    }
    let grown = min(inverseSqrt(keep), GROUND_GROWTH_MAX);
    let band = min(GROUND_SHRINK, (1.0 - keep) / keep);
    return grown * smoothstep(0.0, band, (keep - roll) / keep);
}

fn sphere_visible(view: u32, centre: vec3<f32>, radius: f32) -> bool {
    for (var i = 0u; i < VIEW_PLANES; i++) {
        let p = views[view].planes[i];
        if dot(p.xyz, centre) + p.w < -radius {
            return false;
        }
    }
    return true;
}

fn hash(x: u32) -> u32 {
    var h = x * 0x9e3779b1u;
    h = (h ^ (h >> 16u)) * 0x85ebca6bu;
    h = (h ^ (h >> 13u)) * 0xc2b2ae35u;
    return h ^ (h >> 16u);
}

// BEGIN S (M4.8)
const FLAG_FADING: u32 = 2u;
const FLAG_FADE_OUT: u32 = 4u;
const FADE_LAYERS_SHIFT: u32 = 4u;
const FADE_SHIFT: u32 = 16u;
// vx_render::FADE_TICKS.
const FADE_TICKS: u32 = 128u;

// Scale of a plant of `layer` in its chunk's level change crossfade; 0 leaves it out. A plant
// both levels scatter stands at one place in both batches, so the incoming batch draws it whole
// and the outgoing one never; a plant only this batch's level scatters grows in or shrinks away.
fn fade_scale(flags: u32, layer: u32) -> f32 {
    if (flags & FLAG_FADING) == 0u {
        return 1.0;
    }
    let outgoing = (flags & FLAG_FADE_OUT) != 0u;
    if (flags & (1u << (FADE_LAYERS_SHIFT + min(layer, 3u)))) == 0u {
        return select(1.0, 0.0, outgoing);
    }
    let age = min((frame.fade_clock - (flags >> FADE_SHIFT)) & 0xffu, FADE_TICKS);
    let t = f32(age) / f32(FADE_TICKS);
    return select(t, 1.0 - t, outgoing);
}
// END S

// Whether a ship keeps the foot of a plant at camera relative `position` clear.
fn under_a_ship(position: vec3<f32>) -> bool {
    let p = vec4<f32>(position, 1.0);
    for (var i = 0u; i < params.clear_count; i++) {
        let q = vec3<f32>(dot(params.clear[i].row0, p), dot(params.clear[i].row1, p), dot(params.clear[i].row2, p));
        if max(abs(q.x), max(abs(q.y), abs(q.z))) <= 1.0 {
            return true;
        }
    }
    return false;
}

struct Decision {
    keep: bool,
    draw: u32,
    // The instance is also drawn at the next level, `draw + 1`.
    next: bool,
    record: Visible,
    // The tree is also drawn as an impostor; its record carries the scale before the thinning's
    // growth, which the impostor's vertex stage applies itself.
    impostor: bool,
    impostor_record: Visible,
};

// The test `count` and `write` share: the instance's place, range, thinning, level and frustum.
fn decide(view: u32, batch: Batch, index: u32) -> Decision {
    var out: Decision;
    out.keep = false;
    out.next = false;
    out.impostor = false;
    let inst = instances[index];
    let local = vec3<f32>(f32(inst.w0 & 0xffffu), f32(inst.w0 >> 16u), f32(inst.w1 & 0xffffu));
    let position = batch.offset_m + local * batch.unit_m - frame.camera_offset_m.xyz;
    let model_index = inst.w2 & 0xffu;
    let model = models[model_index];
    if views[view].region.z != 0u && model.layer == GROUND_LAYER {
        return out;
    }
    let range = params.range_m[min(model.layer, 3u)];
    let d = length(position);
    if d >= range || under_a_ship(position) {
        return out;
    }
    var scale = f32((inst.w2 >> 16u) & 0xffu) / INSTANCE_UNIT_SCALE;
    // BEGIN S (M4.8)
    let level_fade = fade_scale(batch.flags, model.layer);
    scale *= level_fade;
    if scale <= 0.0 {
        return out;
    }
    // END S
    let flags = views[view].region.w;
    var models_drawn = (flags & VIEW_MODELS) != 0u;
    var impostor = false;
    var fade = 1.0 - smoothstep(1.0 - params.lod.w, 1.0, d / range);
    if model.layer >= SHRUB_LAYER {
        fade = ground_scale(thin_roll(inst.w2 >> 8u), d, params.full[model.layer - SHRUB_LAYER], range);
    } else if model.layer == TREE_LAYER {
        // Far trees thin out, the kept ones grow to keep the cover (M4.8 V).
        let keep = tree_keep(d);
        if thin_roll(inst.w2 >> 8u) >= keep {
            return out;
        }
        scale = scale * inverseSqrt(keep);
        if params.impostor.x > 0.0 && model.impostor != NO_IMPOSTOR {
            // The main view crossfades over the band; a shadow view switches at its middle.
            var band_from = params.impostor.y;
            var band_to = params.impostor.z;
            if views[view].region.z != 0u {
                band_from = 0.5 * (band_from + band_to);
                band_to = band_from;
            }
            impostor = (flags & VIEW_IMPOSTORS) != 0u && d >= band_from;
            models_drawn = models_drawn && d < band_to;
            // The impostor fades itself out at the end of the range; the model ends in the band.
            fade = 1.0;
        }
    }
    scale = scale * fade;
    if scale <= 0.0 || !(models_drawn || impostor) {
        return out;
    }
    let up = normalize(position - frame.planet.xyz);
    let centre = position + up * (0.5 * model.height_m * scale);
    if !sphere_visible(view, centre, model.radius_m * scale) {
        return out;
    }
    if impostor {
        out.impostor = true;
        out.impostor_record.position_m = position;
        out.impostor_record.packed = model_index | (inst.w2 & 0xff00u) | ((inst.w2 >> 8u) & 0xff0000u)
            | (u32(round(f32((inst.w2 >> 16u) & 0xffu) * level_fade)) << 24u);
    }
    if !models_drawn {
        return out;
    }
    // A level per doubling of the distance, per fourfold for the ground plants, whose last level
    // is one or two voxels; the same steps as `lod_steps` in `vegetation.wgsl`.
    let steps = log2(max(d, 1.0e-3) / (params.lod.x * model.lod_scale))
        * select(1.0, 0.5, model.layer == GROUND_LAYER);
    let lod = u32(clamp(i32(floor(steps)) + 1, 0, i32(model.lods) - 1));
    out.next = views[view].region.z == 0u && lod + 1u < model.lods && steps > f32(lod) - LOD_BAND;
    out.keep = true;
    out.draw = model.first_draw + lod;
    let scale_units = u32(clamp(round(scale * INSTANCE_UNIT_SCALE), 1.0, 255.0));
    out.record.position_m = position;
    out.record.packed = model_index | (inst.w2 & 0xff00u) | ((inst.w2 >> 8u) & 0xff0000u)
        | (scale_units << 24u);
    return out;
}

@compute @workgroup_size(64)
fn reset(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i < params.view_count * params.draw_count {
        atomicStore(&counters[i], 0u);
        atomicStore(&counters[params.counter_stride + i], 0u);
    }
    if i < MAX_VIEWS {
        atomicStore(&counters[2u * params.counter_stride + i], 0u);
    }
}

fn batch_in_view(view: u32, batch: Batch) -> bool {
    if (batch.flags & 1u) == 0u || batch.count == 0u {
        return false;
    }
    let centre = batch.offset_m + batch.centre_m - frame.camera_offset_m.xyz;
    let r = params.range_m;
    if length(centre) - batch.radius_m > max(max(r.x, r.y), max(r.z, r.w)) {
        return false;
    }
    return sphere_visible(view, centre, batch.radius_m);
}

// One workgroup per batch slot (x) and view (y).
@compute @workgroup_size(64)
fn count(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let view = group.y;
    if group.x >= params.batch_count || view >= params.view_count {
        return;
    }
    let batch = batches[group.x];
    if !batch_in_view(view, batch) {
        return;
    }
    for (var i = lane; i < batch.count; i += WORKGROUP) {
        let d = decide(view, batch, batch.first + i);
        if d.keep {
            atomicAdd(&counters[view * params.draw_count + d.draw], 1u);
            if d.next {
                atomicAdd(&counters[view * params.draw_count + d.draw + 1u], 1u);
            }
        }
        if d.impostor {
            let place = atomicAdd(&counters[2u * params.counter_stride + view], 1u);
            if place < views[view].impostor.y {
                visible[views[view].impostor.x + place] = d.impostor_record;
            }
        }
    }
}

// One workgroup per view; the first lane gives each draw its region in draw order.
@compute @workgroup_size(64)
fn prefix(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let view = group.x;
    if lane != 0u || view >= params.view_count {
        return;
    }
    let start = views[view].region.x;
    let size = views[view].region.y;
    var used = 0u;
    for (var k = 0u; k < params.draw_count; k++) {
        let slot = view * params.draw_count + k;
        let n = min(atomicLoad(&counters[slot]), size - used);
        bases[slot] = start + used;
        let draw = draws[k];
        var a: Args;
        a.index_count = draw.index_count;
        a.instance_count = n;
        a.first_index = draw.first_index;
        a.base_vertex = draw.base_vertex;
        a.first_instance = 0u;
        args[slot] = a;
        used += n;
    }
    // Vertex count (a strip of four), instance count, first vertex, first instance.
    var q: Args;
    q.index_count = 4u;
    q.instance_count =
        min(atomicLoad(&counters[2u * params.counter_stride + view]), views[view].impostor.y);
    q.first_index = 0u;
    q.base_vertex = 0;
    q.first_instance = 0u;
    args[params.counter_stride + view] = q;
}

fn append(slot: u32, record: Visible) {
    let place = atomicAdd(&counters[params.counter_stride + slot], 1u);
    if place < args[slot].instance_count {
        visible[bases[slot] + place] = record;
    }
}

// The same workgroups as `count`; each kept instance takes the next place of its draw's region.
@compute @workgroup_size(64)
fn write(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let view = group.y;
    if group.x >= params.batch_count || view >= params.view_count {
        return;
    }
    let batch = batches[group.x];
    if !batch_in_view(view, batch) {
        return;
    }
    for (var i = lane; i < batch.count; i += WORKGROUP) {
        let d = decide(view, batch, batch.first + i);
        if d.keep {
            append(view * params.draw_count + d.draw, d.record);
            if d.next {
                append(view * params.draw_count + d.draw + 1u, d.record);
            }
        }
    }
}
