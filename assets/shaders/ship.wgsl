// The ships (D76, D77, D84, D85): one voxel mesh per ship, pulled from its vertex buffer and drawn
// by range, each range placed by its own `Part`. Six uses of the one vertex function, so every
// pass meets the same depth:
//   `fs_gbuffer`  the solid faces in the terrain's G-buffer pass (D39). The normal's w holds
//                 the cavity `1 - openness`, plus 2 for a face inside a room, which
//                 `lighting.wgsl` decodes.
//   `fs_light`    after the lighting, added where the depth is equal: the baked light of the
//                 lamps, and what glows of itself, with the instruments on the screens.
//   `fs_glass`    after that, the outsides of the panes, blended over the image; their insides
//                 darken it in two draws, `fs_pane` and `fs_darken`.
//   `fs_mark`     the screens again, into the alpha alone, for the metering.
//   `vs_shadow`   depth only, into the ship's own shadow map.
// `vs_cover` and `fs_halve` build the mips of the instrument texture.
//
// `Frame` repeats the definition in `terrain.wgsl`; `ShipVertex` matches `vx_core::ShipVertex`;
// `Part` and `ShadowView` match `PartEntry` and `ShadowViewEntry` in
// `crates/vx_render/src/ship.rs` (engineering rule 9). Units are metres, positions relative to
// the camera (D4).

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

struct ShipVertex {
    // Ship space, every piece at rest.
    x: f32,
    y: f32,
    z: f32,
    // sRGB colour in bits 0 to 23, the face in 24 to 31.
    paint: u32,
    // From the low byte: kind, roughness, strength, flags.
    look: u32,
    light_uv: u32,
};

// One range as this frame places it.
struct Part {
    // Rows of the affine map from ship space at rest to camera relative body fixed axes.
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    // The corner of the range's voxel grid and its cell's edge.
    grid: vec4<f32>,
    // x: factor on what glows. y: share of the lamps that is on. z: illuminance of a light map
    // value of 1. w: share of a pane that shows through the air in front of the ship. The last two
    // fall to 0 as the ship gets small.
    light: vec4<f32>,
    // The water about the ship: a camera relative p lies `level.xyz . p + level.w` over it.
    level: vec4<f32>,
    // rgb: its absorption per metre.
    absorption: vec4<f32>,
};

struct ShadowView {
    view_proj: mat4x4<f32>,
};

// The head of `Exposure` in `atmosphere.wgsl`.
struct Exposure {
    pre: f32,
};

// The head of `SkySh` in `atmosphere.wgsl`: the w of the first three hold the sky's irradiance on
// the camera's horizontal.
struct SkySh {
    coefficients: array<vec4<f32>, 9>,
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> parts: array<Part>;
@group(1) @binding(0) var<storage, read> vertices: array<ShipVertex>;
@group(1) @binding(1) var lamps_tex: texture_2d<f32>;
@group(1) @binding(2) var low_tex: texture_2d<f32>;
@group(1) @binding(3) var openness_tex: texture_2d<f32>;
@group(1) @binding(4) var light_sampler: sampler;
@group(2) @binding(0) var<storage, read> exposure: Exposure;
@group(2) @binding(1) var<storage, read> sky_sh: SkySh;
@group(2) @binding(2) var panel_tex: texture_2d<f32>;
@group(2) @binding(3) var panel_sampler: sampler;
@group(2) @binding(4) var<uniform> shadow_view: ShadowView;

const PI: f32 = 3.14159265358979;
// vx_core::ship_mesh::FaceKind.
const KIND_GLOW: u32 = 1u;
const KIND_LAMP: u32 = 2u;
const KIND_SCREEN: u32 = 4u;
// vx_core::ship_mesh::FLAG_INSIDE.
const FLAG_INSIDE: u32 = 1u;
// vx_core::ship_mesh::LIGHT_UV_PER_TEXEL and STRENGTH_ONE.
const LIGHT_UV_PER_TEXEL: f32 = 32.0;
const STRENGTH_ONE: f32 = 64.0;
// The shade per voxel spans this share of the colour: painted panels, not leaves.
const VOXEL_SHADE: f32 = 0.08;
// As in `lighting.wgsl`.
const F0_DIELECTRIC: f32 = 0.04;
const HDR_MAX: f32 = 60000.0;
// The instruments follow the exposure, as a display with a light sensor does, and so keep their
// brightness in the picture: at this `Exposure.pre`, +5.6 EV or a cabin by day, they show their
// light as modelled, before a bright view up to the most times that and by night down to the least.
const SCREEN_FULL_PRE: f32 = 48.5;
const SCREEN_MOST: f32 = 3.0;
const SCREEN_LEAST: f32 = 0.02;
// A screen is black glass: it mirrors and scatters nothing.
const SCREEN_ROUGHNESS: f32 = 0.1;
// The alpha of a screen's pixels, 0 to 1 elsewhere: far enough under 0 that
// `bloom.wgsl` finds it after its bilinear taps. The exposure leaves these
// pixels out, or it would follow the light that follows it.
const SCREEN_MARK: f32 = -1000.0;

struct VertexOut {
    @builtin(position) @invariant clip: vec4<f32>,
    // Relative to the camera.
    @location(0) position_m: vec3<f32>,
    @location(1) @interpolate(flat) normal: vec3<f32>,
    @location(2) @interpolate(flat) colour: vec3<f32>,
    // Position in the range's voxel grid, a quarter voxel behind the face.
    @location(3) cell: vec3<f32>,
    // Texels of the light map, or 0 to 1 over the instrument texture.
    @location(4) uv: vec2<f32>,
    @location(5) @interpolate(flat) look: u32,
    @location(6) @interpolate(flat) light: vec4<f32>,
    @location(7) @interpolate(flat) level: vec4<f32>,
    @location(8) @interpolate(flat) absorption: vec3<f32>,
};

fn face_normal(face: u32) -> vec3<f32> {
    var n = vec3<f32>(0.0);
    n[face / 2u] = select(1.0, -1.0, (face & 1u) == 1u);
    return n;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}

fn place(part: u32, rest: vec3<f32>) -> vec3<f32> {
    let p = vec4<f32>(rest, 1.0);
    return vec3<f32>(dot(parts[part].row0, p), dot(parts[part].row1, p), dot(parts[part].row2, p));
}

@vertex
fn vs_main(@builtin(instance_index) part: u32, @builtin(vertex_index) index: u32) -> VertexOut {
    let v = vertices[index];
    let rest = vec3<f32>(v.x, v.y, v.z);
    let position = place(part, rest);
    let n = face_normal(v.paint >> 24u);
    var out: VertexOut;
    out.clip = frame.view_proj * vec4<f32>(position, 1.0);
    out.position_m = position;
    out.normal = vec3<f32>(dot(parts[part].row0.xyz, n), dot(parts[part].row1.xyz, n), dot(parts[part].row2.xyz, n));
    out.colour = srgb_to_linear(unpack4x8unorm(v.paint).xyz);
    out.cell = (rest - parts[part].grid.xyz) / parts[part].grid.w - n * 0.25;
    let uv = vec2<f32>(f32(v.light_uv & 0xffffu), f32(v.light_uv >> 16u));
    out.uv = uv / select(LIGHT_UV_PER_TEXEL, 65535.0, (v.look & 0xffu) == KIND_SCREEN);
    out.look = v.look;
    out.light = parts[part].light;
    out.level = parts[part].level;
    out.absorption = parts[part].absorption.rgb;
    return out;
}

@vertex
fn vs_shadow(@builtin(instance_index) part: u32, @builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let v = vertices[index];
    return shadow_view.view_proj * vec4<f32>(place(part, vec3<f32>(v.x, v.y, v.z)), 1.0);
}

// As in `vegetation.wgsl`.
fn cell_hash(c: vec3<i32>) -> f32 {
    var h = bitcast<u32>(c.x) * 0x8da6b343u ^ bitcast<u32>(c.y) * 0xd8163841u ^ bitcast<u32>(c.z) * 0xcb1ab31fu;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    h = h ^ (h >> 16u);
    return f32(h >> 8u) / 16777216.0;
}

fn kind_of(look: u32) -> u32 {
    return look & 0xffu;
}

fn inside(look: u32) -> bool {
    return ((look >> 24u) & FLAG_INSIDE) != 0u;
}

// Whether the face only gives light and reflects none of the light that falls on it.
fn only_glows(kind: u32) -> bool {
    return kind == KIND_LAMP || kind == KIND_SCREEN;
}

// The colour with its voxel's shade, which fades out as the voxels shrink to pixels.
fn albedo_at(colour: vec3<f32>, cell: vec3<f32>, footprint: vec3<f32>) -> vec3<f32> {
    let voxels = max(footprint.x, max(footprint.y, footprint.z));
    let depth = VOXEL_SHADE * (1.0 - smoothstep(0.4, 1.0, voxels));
    return colour * (1.0 + depth * (cell_hash(vec3<i32>(floor(cell))) - 0.5));
}

struct GBuffer {
    @location(0) albedo: vec4<f32>,
    @location(1) normal: vec4<f32>,
};

@fragment
fn fs_gbuffer(in: VertexOut) -> GBuffer {
    let kind = kind_of(in.look);
    let albedo = albedo_at(in.colour, in.cell, fwidth(in.cell));
    let is_inside = inside(in.look);
    // A screen's `uv` lies on the instruments, so it takes the plain value of its side.
    var openness = select(1.0, 0.0, is_inside);
    if kind != KIND_SCREEN {
        let at = in.uv / vec2<f32>(textureDimensions(openness_tex));
        openness = textureSampleLevel(openness_tex, light_sampler, at, 0.0).x;
    }
    var out: GBuffer;
    let roughness = select(f32((in.look >> 8u) & 0xffu) / 255.0, SCREEN_ROUGHNESS, kind == KIND_SCREEN);
    out.albedo = vec4<f32>(select(albedo, vec3<f32>(0.0), only_glows(kind)), roughness);
    out.normal = vec4<f32>(normalize(in.normal), 1.0 - openness + select(0.0, 2.0, is_inside));
    return out;
}

// The pass multiplies the colour by the alpha of the image, what the water and the air in front of
// the face let through (from the lighting), and sets the alpha to 0: of faces that coincide only the
// first adds its light, the one whose surface the G-buffer holds.
@fragment
fn fs_light(in: VertexOut) -> @location(0) vec4<f32> {
    let kind = kind_of(in.look);
    let albedo = albedo_at(in.colour, in.cell, fwidth(in.cell));
    // Implicit derivatives need uniform control flow, and only screens hold a meaningful `uv` here.
    let shown = textureSample(panel_tex, panel_sampler, in.uv).rgb;
    let glow = in.light.x;
    let lamps = in.light.y;
    let own = in.colour * (f32((in.look >> 16u) & 0xffu) / STRENGTH_ONE * glow);
    // Radiance times pi, in units of `lamp_scale`.
    var light = vec3<f32>(0.0);
    if kind == KIND_SCREEN {
        light = shown * (glow * clamp(SCREEN_FULL_PRE / exposure.pre, SCREEN_LEAST, SCREEN_MOST));
    } else if kind == KIND_LAMP {
        light = own * lamps;
    } else {
        let at = in.uv / vec2<f32>(textureDimensions(lamps_tex));
        let low = textureSampleLevel(low_tex, light_sampler, at, 0.0).rgb;
        let full = textureSampleLevel(lamps_tex, light_sampler, at, 0.0).rgb;
        light = albedo * mix(low, full, lamps);
        if kind == KIND_GLOW {
            light += own;
        }
    }
    let radiance = light * (in.light.z / PI);
    return vec4<f32>(min(radiance * exposure.pre, vec3<f32>(HDR_MAX)), 0.0);
}

// Marks the pixels of screens for the metering, after the panes, which use the alpha too; the pass
// keeps the colour.
@fragment
fn fs_mark(in: VertexOut) -> @location(0) vec4<f32> {
    if kind_of(in.look) != KIND_SCREEN {
        discard;
    }
    return vec4<f32>(0.0, 0.0, 0.0, SCREEN_MARK);
}

// Share of the light of a camera relative `p` that the water before it lets through.
fn through_water(p: vec3<f32>, level: vec4<f32>, absorption: vec3<f32>) -> vec3<f32> {
    let there = dot(level.xyz, p) + level.w;
    let here = level.w;
    // The part of the way that lies under the level.
    var share = select(0.0, 1.0, there < 0.0);
    if (there < 0.0) != (here < 0.0) {
        share = min(there, here) / (min(there, here) - max(there, here));
    }
    return exp(-absorption * (length(p) * share));
}

fn opacity_of(look: u32) -> f32 {
    return f32((look >> 16u) & 0xffu) / 255.0;
}

// What the air and the water in front hide of a pane, they also hide of its shade.
fn shown_of(in: VertexOut) -> vec3<f32> {
    return through_water(in.position_m, in.level, in.absorption) * in.light.w;
}

// The panes of a room are dark but for what shows through. A sight that passes the end of one step
// of a slanted window and then the next step still looks through one window, so a range darkens a
// pixel once: this leaves in the alpha what shows through, and the colour as it is.
@fragment
fn fs_pane(in: VertexOut) -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0 - opacity_of(in.look) * dot(shown_of(in), vec3<f32>(1.0 / 3.0)));
}

// Then the same faces: the pass multiplies the colour by the alpha and sets the alpha to 1, so any
// further face of the range changes nothing.
@fragment
fn fs_darken(in: VertexOut) -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}

// The outside of a pane: its tint under the sky's light covers what lies behind by the opacity,
// and it reflects a little of the sky.
@fragment
fn fs_glass(in: VertexOut) -> @location(0) vec4<f32> {
    let opacity = opacity_of(in.look);
    let through = shown_of(in);
    let shown = dot(through, vec3<f32>(1.0 / 3.0));
    let sky = vec3<f32>(sky_sh.coefficients[0].w, sky_sh.coefficients[1].w, sky_sh.coefficients[2].w) / PI;
    let n = normalize(in.normal);
    let v = normalize(-in.position_m);
    let up = normalize(-frame.planet.xyz);
    let m = 1.0 - clamp(dot(n, v), 0.0, 1.0);
    let m2 = m * m;
    let fresnel = F0_DIELECTRIC + (1.0 - F0_DIELECTRIC) * m2 * m2 * m;
    // The mirrored ray sees the sky above the horizon and little below it.
    let seen = 0.2 + 0.8 * smoothstep(-0.2, 0.2, dot(reflect(-v, n), up));
    let tint = in.colour * (0.5 + 0.5 * dot(n, up));
    let radiance = sky * (tint * opacity + seen * fresnel) * through;
    let covers = (opacity + (1.0 - opacity) * fresnel) * shown;
    return vec4<f32>(min(radiance * exposure.pre, vec3<f32>(HDR_MAX)), covers);
}

struct Cover {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_cover(@builtin(vertex_index) i: u32) -> Cover {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var out: Cover;
    out.clip = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}

@fragment
fn fs_halve(in: Cover) -> @location(0) vec4<f32> {
    return textureSampleLevel(panel_tex, panel_sampler, in.uv, 0.0);
}
