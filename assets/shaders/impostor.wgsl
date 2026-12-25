// Octahedral impostors of the trees (M4.8 V, amends D59): each tree model is baked once at
// startup, from its own voxel model, into a grid of orthographic views over the upper hemisphere
// (a hemi-octahedral map after Ryan Brucks' octahedral impostors, 2018): premultiplied albedo
// and coverage in a layer of one array, the model space normal and the depth along the view in
// the same layer of the other. Beyond the models' range each tree is one camera facing quad
// that shows the view nearest the direction it is seen from (dithered between the nearest three
// close to a switch), reprojected onto the view's plane, and writes the G-buffer as the models do (albedo with the GGX roughness in
// alpha, the normal with the cavity in w, D39) at the depth of the crown's centre, so the
// lighting, the ambient occlusion and the aerial perspective treat it as geometry. The shadow entry points draw the
// same quad facing the light into the cascades, cut by the coverage of the view from the light.
//
// `impostor_bake.wgsl` bakes the atlas. Entry points here: `vs_main` and `fs_main` draw the
// impostors of the main view, `vs_shadow` and `fs_shadow` those of a cascade.
//
// `Frame` repeats the definition in `terrain.wgsl`; `Model`, `Impostors` and `ImpostorView`
// match `ModelEntry` in `crates/vx_render/src/vegetation.rs` and `ImpostorUniform` and
// `ImpostorViewEntry` in `vegetation/impostor.rs`; `PassView` matches `PassView` in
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

// A visible instance from `vegetation_cull.wgsl`: its position relative to the camera, and the
// model (bits 0 to 7), yaw (8 to 15), tint (16 to 23) and scale in 1/64 (24 to 31).
struct Visible {
    position_m: vec3<f32>,
    packed: u32,
};

struct Impostors {
    // x and y: the crossfade band from the model to the impostor. z: the trees' range. w: share
    // of the range over which the impostors fade out.
    band: vec4<f32>,
    // x: distance from which trees thin out. y: smallest share kept. z: share of the kept share
    // over which a tree fades before the thinning drops it. w: 0.
    thin: vec4<f32>,
};

// One impostor draw: the view's region of the impostor list.
struct ImpostorView {
    first: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

struct PassView {
    view_proj: mat4x4<f32>,
};

// vegetation/impostor.rs IMPOSTOR_FRAMES: views per side of the hemi-octahedral grid.
const FRAMES: u32 = 8u;
// The quad's half size over the model's bounding radius, a margin
// so the coarse levels of the atlas do not bleed between views.
const EXTENT: f32 = 1.05;
// GGX roughness of a crown seen from afar: mostly leaf (0.72) with bark (0.9).
const ROUGHNESS: f32 = 0.78;
// Shade of a stand's crowns on each other beyond the shadow cascades, as a factor on the albedo
// at a crown's foot and at its top, and the shares of the impostor range over which it grows. The
// mean over a crown is about the 0.6 of the far canopy's colour (`CANOPY_COLD` in terrain.wgsl),
// so a forest keeps its brightness where the terrain's canopy takes over. Tuning without a
// measured source.
const STAND_SHADE_FOOT: f32 = 0.35;
const STAND_SHADE_TOP: f32 = 0.95;
const STAND_SHADE_FROM: f32 = 0.3;
const STAND_SHADE_FULL: f32 = 0.75;

// ---------------------------------------------------------------------------------------------
// Shared

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}

// The unit view direction (model space, y up) of grid point `g` (0 to FRAMES - 1 on each axis):
// the hemi-octahedral map, whose square's centre is the view from straight above and whose
// edges are the horizon.
fn frame_direction(g: vec2<f32>) -> vec3<f32> {
    let o = g / f32(FRAMES - 1u) * 2.0 - 1.0;
    let q = vec2<f32>(0.5 * (o.x - o.y), 0.5 * (o.x + o.y));
    return normalize(vec3<f32>(q.x, 1.0 - abs(q.x) - abs(q.y), q.y));
}

// Grid coordinates (0 to FRAMES - 1) of a unit direction of the upper hemisphere.
fn frame_grid(d: vec3<f32>) -> vec2<f32> {
    let s = abs(d.x) + abs(d.y) + abs(d.z);
    let q = vec2<f32>(d.x, d.z) / s;
    let o = vec2<f32>(q.x + q.y, q.y - q.x);
    return (o * 0.5 + 0.5) * f32(FRAMES - 1u);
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

// ---------------------------------------------------------------------------------------------
// Draw

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<uniform> impostor_params: Impostors;
@group(0) @binding(2) var<storage, read> impostors: array<Visible>;
@group(0) @binding(3) var<storage, read> models: array<Model>;
// The atlas: premultiplied albedo with the coverage (an sRGB view), and the premultiplied model
// space normal (xyz, 0.5 biased) with the depth along the view (w, 0.5 biased).
@group(0) @binding(4) var atlas_albedo: texture_2d_array<f32>;
@group(0) @binding(5) var atlas_normal: texture_2d_array<f32>;
@group(0) @binding(6) var atlas_sampler: sampler;
@group(1) @binding(0) var<uniform> view: ImpostorView;
@group(2) @binding(0) var<uniform> pass_view: PassView;

// Set where the device has no unclipped depth: shadow depth is clamped at 0 per vertex instead.
override PANCAKE: bool = false;

const TAU: f32 = 6.2831853;

// vx_core::flora::thin_roll of the yaw in bits 0 to 7: its bits reversed.
fn thin_roll(yaw: u32) -> f32 {
    return (f32(reverseBits(yaw & 0xffu) >> 24u) + 0.5) / 256.0;
}

// vx_core::flora::far_tree_keep.
fn tree_keep(d: f32) -> f32 {
    if d <= impostor_params.thin.x {
        return 1.0;
    }
    return max(impostor_params.thin.x / d, impostor_params.thin.y);
}

struct DrawOut {
    @builtin(position) clip: vec4<f32>,
    // The quad's point, camera relative metres.
    @location(0) position_m: vec3<f32>,
    // Tile local coordinates of the point in the three views blended.
    @location(1) uv01: vec4<f32>,
    @location(2) uv2: vec2<f32>,
    // The three views as grid indices x + FRAMES y, and the atlas layer.
    @location(3) @interpolate(flat) frames: vec4<u32>,
    @location(4) @interpolate(flat) weights: vec3<f32>,
    // The tree's model axes in the camera relative frame (east, up; north is their cross).
    @location(5) @interpolate(flat) east: vec3<f32>,
    @location(6) @interpolate(flat) up: vec3<f32>,
    // x: the share of the pixels drawn (the thinning's and the range's fades). y: the progress
    // through the crossfade band from the model. z: unused. w: the colour jitter.
    @location(7) @interpolate(flat) fade: vec4<f32>,
    // The stand's shade on the albedo.
    @location(8) shade: f32,
};

// The corners as a triangle strip.
const CORNERS: array<vec2<f32>, 4> = array<vec2<f32>, 4>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(1.0, -1.0),
    vec2<f32>(-1.0, 1.0),
    vec2<f32>(1.0, 1.0),
);

// How far down the light a shadow caster's corner at `height` over the tree's foot moves, at most
// `behind`, for a light of zenith cosine `sin_up`: not under the foot, from where it would cast no
// shadow. Along the light a corner's shadow falls on one place, so the shadow keeps its outline.
// Level ground is assumed: a slope that faces the light still cuts the shadow.
fn caster_push(height: f32, behind: f32, sin_up: f32) -> f32 {
    return clamp(height / max(sin_up, 1.0e-3), 0.0, behind);
}

// The quad corner `vertex` of impostor `instance` of the drawn view's region: facing the camera
// with rays from it when `light` is zero, else facing the light (a unit vector towards it) with
// parallel rays.
fn impostor_corner(instance: u32, vertex: u32, light: vec3<f32>) -> DrawOut {
    var out: DrawOut;
    let inst = impostors[view.first + instance];
    let model = models[inst.packed & 0xffu];
    let d = length(inst.position_m);
    let keep = tree_keep(d);
    let scale = f32(inst.packed >> 24u) / 64.0 * inverseSqrt(keep);
    let up = normalize(inst.position_m - frame.planet.xyz);
    let centre = inst.position_m + up * (0.5 * model.height_m * scale);
    let extent = model.radius_m * EXTENT * scale;
    let shadow = dot(light, light) > 0.0;
    let toward = select(normalize(-centre), light, shadow);
    // The model's axes: its up the radial up, its yaw about it (as `place` in vegetation.wgsl).
    let yaw = f32((inst.packed >> 8u) & 0xffu) * (TAU / 256.0);
    let axis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(up.y) < 0.9);
    let e1 = normalize(cross(axis, up));
    let e2 = cross(up, e1);
    let east = e1 * cos(yaw) + e2 * sin(yaw);
    let north = cross(east, up);
    // The quad, facing the viewer, its up as near the tree's up as the view allows.
    var right = cross(up, toward);
    if dot(right, right) < 1.0e-6 {
        right = east;
    }
    right = normalize(right);
    let quad_up = cross(toward, right);
    // The quad holds the model's cylinder (the horizontal radius, out of the bounding radius and
    // the height) as seen from `toward`: a third of the bounding square's pixels for a conifer
    // seen from the side, where the overdraw of a forest is greatest.
    let radius = model.radius_m * scale;
    let half_height = 0.5 * model.height_m * scale;
    let across = sqrt(max(radius * radius - half_height * half_height, 0.0));
    let sin_up = min(abs(dot(toward, up)), 1.0);
    let half_size = EXTENT * vec2<f32>(across, min(half_height * sqrt(1.0 - sin_up * sin_up) + across * sin_up, radius));
    let c = CORNERS[vertex];
    let p = centre + right * (c.x * half_size.x) + quad_up * (c.y * half_size.y);
    // The view direction in model space, held to the upper hemisphere the atlas covers.
    var v = vec3<f32>(dot(toward, east), max(dot(toward, up), 0.0), dot(toward, north));
    v = select(vec3<f32>(0.0, 1.0, 0.0), normalize(v), dot(v, v) > 1.0e-8);
    let g = frame_grid(v);
    let cell = clamp(floor(g), vec2<f32>(0.0), vec2<f32>(f32(FRAMES - 2u)));
    let t = g - cell;
    var grid: array<vec2<f32>, 3>;
    if t.x + t.y <= 1.0 {
        grid = array<vec2<f32>, 3>(cell, cell + vec2<f32>(1.0, 0.0), cell + vec2<f32>(0.0, 1.0));
        out.weights = vec3<f32>(1.0 - t.x - t.y, t.x, t.y);
    } else {
        grid = array<vec2<f32>, 3>(cell + vec2<f32>(1.0), cell + vec2<f32>(0.0, 1.0), cell + vec2<f32>(1.0, 0.0));
        out.weights = vec3<f32>(t.x + t.y - 1.0, 1.0 - t.x, 1.0 - t.y);
    }
    // Along a parallel light the push below moves no texture coordinate.
    let ray = select(normalize(p), -light, shadow);
    var uv: array<vec2<f32>, 3>;
    for (var k = 0u; k < 3u; k++) {
        let fm = frame_direction(grid[k]);
        let bm = frame_basis(fm);
        let f = east * fm.x + up * fm.y + north * fm.z;
        let r = east * bm[0].x + up * bm[0].y + north * bm[0].z;
        let u = east * bm[1].x + up * bm[1].y + north * bm[1].z;
        // Where the ray through the corner meets the view's plane through the centre.
        let denom = dot(ray, f);
        let along = select(0.0, dot(centre - p, f) / denom, abs(denom) > 1.0e-4);
        let x = p + ray * along - centre;
        uv[k] = vec2<f32>(0.5 + 0.5 * dot(x, r) / extent, 0.5 - 0.5 * dot(x, u) / extent);
    }
    out.uv01 = vec4<f32>(uv[0], uv[1]);
    out.uv2 = uv[2];
    out.frames = vec4<u32>(
        u32(grid[0].x) + FRAMES * u32(grid[0].y),
        u32(grid[1].x) + FRAMES * u32(grid[1].y),
        u32(grid[2].x) + FRAMES * u32(grid[2].y),
        model.impostor,
    );
    out.east = east;
    out.up = up;
    // Thinning: a tree fades out over the last share of the kept share before its roll passes
    // it, so it never pops; the range: the impostors fade out at its end, where the canopy
    // relief of the terrain has taken over.
    let roll = thin_roll(inst.packed >> 8u);
    let thin = clamp((keep - roll) / max(impostor_params.thin.z * keep, 1.0e-4), 0.0, 1.0);
    let range = 1.0 - smoothstep((1.0 - impostor_params.band.w) * impostor_params.band.z, impostor_params.band.z, d);
    let band = smoothstep(impostor_params.band.x, impostor_params.band.y, d);
    let tint = (inst.packed >> 16u) & 0xffu;
    out.fade = vec4<f32>(thin * range, select(band, 1.0, shadow), 0.0, f32(tint >> 6u) / 3.0 - 0.5);
    let height = clamp(0.5 + dot(p - centre, up) / max(2.0 * half_height, 1.0e-3), 0.0, 1.0);
    let far = smoothstep(STAND_SHADE_FROM, STAND_SHADE_FULL, d / max(impostor_params.band.z, 1.0));
    out.shade = mix(1.0, mix(STAND_SHADE_FOOT, STAND_SHADE_TOP, height), far);
    // The caster stands behind the crown as the light sees it: at the crown's centre it would cut
    // the camera facing quad of its own tree, and half of every crown would lie in shade.
    let push = caster_push(dot(p - inst.position_m, up), across + half_height * sin_up, sin_up);
    out.position_m = select(p, p - light * push, shadow);
    out.clip = vec4<f32>(p, 1.0);
    return out;
}

@vertex
fn vs_main(@builtin(instance_index) instance: u32, @builtin(vertex_index) vertex: u32) -> DrawOut {
    var out = impostor_corner(instance, vertex, vec3<f32>(0.0));
    out.clip = frame.view_proj * vec4<f32>(out.position_m, 1.0);
    return out;
}

// The light's direction from the cascade's matrix: its depth row points away from the light.
fn light_direction() -> vec3<f32> {
    let m = pass_view.view_proj;
    return -normalize(vec3<f32>(m[0].z, m[1].z, m[2].z));
}

@vertex
fn vs_shadow(@builtin(instance_index) instance: u32, @builtin(vertex_index) vertex: u32) -> DrawOut {
    var out = impostor_corner(instance, vertex, light_direction());
    var clip = pass_view.view_proj * vec4<f32>(out.position_m, 1.0);
    if PANCAKE {
        clip.z = max(clip.z, 0.0);
    }
    out.clip = clip;
    return out;
}

fn tile(uv: vec2<f32>, frame_index: u32) -> vec2<f32> {
    let cell = vec2<f32>(f32(frame_index % FRAMES), f32(frame_index / FRAMES));
    return (cell + clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0))) / f32(FRAMES);
}

// The mip level of the atlas for the pixel, from the screen derivatives of the first view's
// tile coordinates, so the samples after a discard need no implicit derivatives.
fn atlas_level(in: DrawOut) -> f32 {
    let texels = f32(textureDimensions(atlas_albedo).x / FRAMES);
    let d = max(length(dpdx(in.uv01.xy)), length(dpdy(in.uv01.xy))) * texels;
    return max(log2(max(d, 1.0e-6)), 0.0);
}

// One of the three views as tile coordinates (xy) and frame index (z), picked for the pixel from
// `roll` (0 to 1). The blend's weights to the fourth power are the probabilities, so a crown is
// drawn from its nearest view alone except close to a switch, where the dither crossfades the
// two. Blending all three costs three times the texture reads over a forest's overdraw, and
// ghosts the silhouettes of views 13 degrees apart.
fn picked_view(in: DrawOut, roll: f32) -> vec3<f32> {
    let w2 = in.weights * in.weights;
    let w = w2 * w2;
    let r = roll * (w.x + w.y + w.z);
    if r < w.x {
        return vec3<f32>(in.uv01.xy, f32(in.frames.x));
    }
    if r < w.x + w.y {
        return vec3<f32>(in.uv01.zw, f32(in.frames.y));
    }
    return vec3<f32>(in.uv2, f32(in.frames.z));
}

// Interleaved gradient noise (Jimenez 2014) of the pixel, 0 to 1: the crossfade's dither, the
// same function in `vegetation.wgsl`, so the model and the impostor share out each pixel.
fn crossfade_noise(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

struct GBuffer {
    @location(0) albedo: vec4<f32>,
    @location(1) normal: vec4<f32>,
};

@fragment
fn fs_main(in: DrawOut) -> GBuffer {
    let level = atlas_level(in);
    // The crossfade band: the pixels the model keeps are left to it.
    if crossfade_noise(in.clip.xy) >= in.fade.y {
        discard;
    }
    // Coverage and the fades as a dithered share of the pixels, so the filtered coverage of the
    // coarse atlas levels does not shrink a far crown and a fading tree never pops.
    // The mirrored pixel: at a mere offset the noise is the coverage's own plus a constant, and the
    // views would share a fading crown unevenly.
    let pick = picked_view(in, crossfade_noise(in.clip.yx));
    let uv = tile(pick.xy, u32(pick.z));
    let a = textureSampleLevel(atlas_albedo, atlas_sampler, uv, in.frames.w, level);
    let threshold = fract(crossfade_noise(in.clip.xy + vec2<f32>(5.0, 3.0)) + 0.381966);
    if a.a * in.fade.x <= mix(0.15, 0.85, threshold) {
        discard;
    }
    // The quad stands at the crown's centre and keeps its own depth: a depth written per pixel
    // would turn off the early depth test for every impostor pixel (measured with the cheaper
    // terrain crowns: 2 ms off the terrain pass at walk height, under load).
    // Premultiplied by the coverage, as the albedo is.
    let texel = textureSampleLevel(atlas_normal, atlas_sampler, uv, in.frames.w, level);
    let n = texel.xyz / max(a.a, 1.0e-4) * 2.0 - 1.0;
    let north = cross(in.east, in.up);
    let normal = normalize(in.east * n.x + in.up * n.y + north * n.z);
    let jitter = in.fade.w;
    let albedo = a.rgb / max(a.a, 1.0e-4) * in.shade
        * vec3<f32>(1.0 + 0.08 * jitter, 1.0 + 0.04 * jitter, 1.0 - 0.06 * jitter);
    var out: GBuffer;
    out.albedo = vec4<f32>(albedo, ROUGHNESS);
    // A crown's inside is shaded by its own leaves: the cavity follows the coverage's thinning
    // at the crown's edge, as the models' gaps do.
    out.normal = vec4<f32>(normal, 0.25 * (1.0 - a.a));
    return out;
}

@fragment
fn fs_shadow(in: DrawOut) {
    // The view of the largest weight alone: a cascade texel covers many atlas texels, and two
    // samples fewer per pixel over the far cascade.
    let w = in.weights;
    var uv = in.uv01.xy;
    var frame_index = in.frames.x;
    if w.y > w.x && w.y >= w.z {
        uv = in.uv01.zw;
        frame_index = in.frames.y;
    } else if w.z > w.x && w.z > w.y {
        uv = in.uv2;
        frame_index = in.frames.z;
    }
    let level = atlas_level(in);
    let cover = textureSampleLevel(atlas_albedo, atlas_sampler, tile(uv, frame_index), in.frames.w, level).a;
    if cover * in.fade.x < 0.5 {
        discard;
    }
}
