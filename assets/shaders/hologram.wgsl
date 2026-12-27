// The planet in the hand (D104): a ray traced globe, lines and marks over the finished picture,
// drawn by `vx_render::hologram` in one pass with premultiplied colours. No depth and no
// exposure: what is written here is what shows.
//
// Places are in radii of the globe from its middle, x right, y up and z to the eye, after the
// rotation. The globe has no perspective, as `HologramView::project`.

struct Hologram {
    // Quaternion from the planet's axes to the view's.
    rotation: vec4<f32>,
    // xy: the globe's middle in pixels, z: its radius in pixels, w: the opacity.
    place: vec4<f32>,
    // xy: the picture's size in pixels, z: width of a line, w: distance of the scan lines, pixels.
    picture: vec4<f32>,
}

// A mark, or a point of a line.
struct Entry {
    at: vec3<f32>,
    // A mark's half width in radii; the way along the line up to a point, in radii.
    extent: f32,
    // Linear.
    color: vec3<f32>,
    // A mark's shape; the LINE_ bits of a point.
    kind: u32,
}

@group(0) @binding(0) var<uniform> hologram: Hologram;
@group(0) @binding(1) var<storage, read> entries: array<Entry>;
@group(0) @binding(2) var map: texture_2d_array<f32>;
@group(0) @binding(3) var map_sampler: sampler;

const LINE_FIRST: u32 = 1u;
const LINE_LAST: u32 = 2u;
const LINE_DASHED: u32 = 4u;

const DOT: u32 = 0u;
const RING: u32 = 1u;
const DIAMOND: u32 = 2u;

// The light the hologram is made of.
const GLOW: vec3<f32> = vec3<f32>(0.16, 0.72, 1.0);
// Colour of the disc behind it and of the edges of marks and lines.
const INK: vec3<f32> = vec3<f32>(0.002, 0.008, 0.016);
// Share of the picture the disc takes away.
const DISC: f32 = 0.7;
// Share left of a mark or a line behind the globe.
const BEHIND: f32 = 0.25;
// Dark edge of marks and lines in pixels per pixel of a line's width.
const EDGE: f32 = 0.75;
// Corners of the globe's quad in radii: the disc's reach, and the cone's foot below.
const QUAD_LOW: vec2<f32> = vec2<f32>(-1.8, -2.15);
const QUAD_HIGH: vec2<f32> = vec2<f32>(1.8, 1.8);

fn turn(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn pixel_of(at: vec2<f32>) -> vec2<f32> {
    return hologram.place.xy + vec2<f32>(at.x, -at.y) * hologram.place.z;
}

fn clip_of(pixel: vec2<f32>) -> vec4<f32> {
    let share = pixel / hologram.picture.xy;
    return vec4<f32>(share.x * 2.0 - 1.0, 1.0 - share.y * 2.0, 0.0, 1.0);
}

// Corner of a quad of two triangles, 0 to 1.
fn corner_of(vertex: u32) -> vec2<f32> {
    var corners = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u);
    let k = corners[vertex];
    return vec2<f32>(f32(k & 1u), f32(k >> 1u));
}

// What a place keeps of its strength: 1 before and beside the globe, BEHIND behind it.
fn strength(at: vec3<f32>) -> f32 {
    let inside = saturate((1.0 - length(at.xy)) * hologram.place.z + 0.5);
    return mix(1.0, BEHIND, inside * smoothstep(0.0, 0.05, -at.z));
}

// The globe, what is behind it and the light under it.

struct GlobeOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec2<f32>,
    // The view's axes in the planet's.
    @location(1) @interpolate(flat) x: vec3<f32>,
    @location(2) @interpolate(flat) y: vec3<f32>,
    @location(3) @interpolate(flat) z: vec3<f32>,
}

@vertex
fn vs_globe(@builtin(vertex_index) vertex: u32) -> GlobeOut {
    var out: GlobeOut;
    out.at = mix(QUAD_LOW, QUAD_HIGH, corner_of(vertex));
    out.clip = clip_of(pixel_of(out.at));
    let back = vec4<f32>(-hologram.rotation.xyz, hologram.rotation.w);
    out.x = turn(back, vec3<f32>(1.0, 0.0, 0.0));
    out.y = turn(back, vec3<f32>(0.0, 1.0, 0.0));
    out.z = turn(back, vec3<f32>(0.0, 0.0, 1.0));
    return out;
}

// The map towards `dir`, by the cube sphere mapping of `surface_map_albedo` in terrain.wgsl.
fn map_at(dir: vec3<f32>) -> vec4<f32> {
    let a = abs(dir);
    var face = 0;
    var major = a.x;
    var minor = dir.yz;
    if a.x >= a.y && a.x >= a.z {
        face = select(0, 1, dir.x < 0.0);
    } else if a.y >= a.z {
        face = select(2, 3, dir.y < 0.0);
        major = a.y;
        minor = dir.zx;
    } else {
        face = select(4, 5, dir.z < 0.0);
        major = a.z;
        minor = dir.xy;
    }
    let x = minor / max(major, 1.0e-30);
    let uv = (5.0 * x / (4.0 + abs(x)) + 1.0) * 0.5;
    return textureSampleLevel(map, map_sampler, uv, face, 0.0);
}

// A point of the globe in the planet's axes, and how it moves from pixel to pixel.
struct Point {
    dir: vec3<f32>,
    dx: vec3<f32>,
    dy: vec3<f32>,
}

// The globe at `at`, `z` towards the eye.
fn on_globe(in: GlobeOut, at: vec2<f32>, z: f32) -> Point {
    let px = 1.0 / hologram.place.z;
    // Towards the edge a pixel spans ever more of the globe; the bound keeps it finite.
    let steep = select(min(z, -0.08), max(z, 0.08), z >= 0.0);
    var out: Point;
    out.dir = in.x * at.x + in.y * at.y + in.z * z;
    out.dx = (in.x - in.z * (at.x / steep)) * px;
    out.dy = (in.y - in.z * (at.y / steep)) * px;
    return out;
}

// Cover of the line where `f` is 0, `slope` its change per pixel: as wide however it is turned.
fn hair(f: f32, slope: vec2<f32>) -> f32 {
    let off = abs(f) / max(length(slope), 1.0e-6);
    return saturate(0.6 * hologram.picture.z - off + 0.5);
}

// Meridians and parallels, 30 degrees apart.
fn graticule(p: Point) -> f32 {
    // The imaginary part of (x + iz)^6 is 0 on all twelve meridians, and its change along the
    // parallel there is 6 rho^5.
    let w = p.dir.xz;
    let w2 = vec2<f32>(w.x * w.x - w.y * w.y, 2.0 * w.x * w.y);
    let w3 = vec2<f32>(w2.x * w.x - w2.y * w.y, w2.x * w.y + w2.y * w.x);
    let rho2 = max(dot(w, w), 1.0e-4);
    let along = vec3<f32>(-w.y, 0.0, w.x) * 6.0 * rho2 * rho2;
    var line = hair(2.0 * w3.x * w3.y, vec2<f32>(dot(along, p.dx), dot(along, p.dy)));
    // The meridians end before they run together at the poles.
    let high = abs(p.dir.y);
    line *= 1.0 - smoothstep(0.94, 0.985, high);
    let nearest = select(select(0.8660254, 0.5, high < 0.6830127), 0.0, high < 0.25);
    return max(line, hair(high - nearest, vec2<f32>(p.dx.y, p.dy.y)));
}

@fragment
fn fs_globe(in: GlobeOut) -> @location(0) vec4<f32> {
    let at = in.at;
    let r = length(at);
    let radius_px = hologram.place.z;
    let scan = 0.5 + 0.5 * cos(6.2831853 * in.clip.y / hologram.picture.w);

    // Premultiplied throughout: `light` is what is added, `cover` what is taken away.
    var cover = DISC * (1.0 - smoothstep(1.0, 1.78, r));
    var light = INK * cover;

    // The cone, from its foot up to the globe's underside.
    let up = saturate((at.y - QUAD_LOW.y) / 1.45);
    let half_width = mix(0.035, 0.72, up);
    let across = 1.0 - smoothstep(0.55, 1.0, abs(at.x) / half_width);
    let beam = across * smoothstep(0.0, 0.05, up) * mix(0.28, 0.05, sqrt(up)) * step(at.y, 0.0);
    light += GLOW * beam * (0.8 + 0.2 * scan);

    // The air about it.
    light += GLOW * 0.36 * exp(-max(r - 1.0, 0.0) * 13.0) * (1.0 - smoothstep(1.3, 1.78, r));

    let disc = saturate((1.0 - r) * radius_px + 0.5);
    if disc > 0.0 {
        let q = at / max(r, 1.0);
        let z = sqrt(max(1.0 - dot(q, q), 0.0));
        let near = on_globe(in, q, z);
        let far = on_globe(in, q, -z);
        // Four places a pixel, for the map has no mips and is squeezed towards the edge.
        let a = 0.3 * near.dx + 0.12 * near.dy;
        let b = 0.3 * near.dy - 0.12 * near.dx;
        let seen = 0.25 * (map_at(near.dir + a) + map_at(near.dir - a)
            + map_at(near.dir + b) + map_at(near.dir - b));
        let far_land = map_at(far.dir).a;

        let land = smoothstep(0.3, 0.7, seen.a);
        let shore = 1.0 - abs(seen.a * 2.0 - 1.0);
        let facing = dot(vec3<f32>(q, z), vec3<f32>(-0.46, 0.55, 0.697));
        let lit = 0.6 + 0.4 * smoothstep(-0.55, 0.95, facing);

        let grey = dot(seen.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        // Lifted, the dark the most: a forest is to stand out from the sea.
        let rich = max(mix(vec3<f32>(grey), seen.rgb, 1.45), vec3<f32>(0.0));
        var ground = 1.45 * pow(rich, vec3<f32>(0.66)) + 0.05;
        // Snow keeps its shape below full white.
        ground = ground / (1.0 + 0.32 * ground * ground);
        let water = vec3<f32>(0.002, 0.014, 0.048) + seen.rgb * 0.22;
        var globe = mix(water, ground, land) * lit;
        // Through the water: the far side's land with its shore, and the far lines.
        let far_shore = 1.0 - abs(far_land * 2.0 - 1.0);
        let through = 0.018 * far_land + 0.07 * far_shore + 0.03 * graticule(far);
        globe += GLOW * ((1.0 - land) * through + 0.3 * shore + 0.09 * graticule(near));
        globe *= 0.86 + 0.14 * scan;
        let edge = 1.0 - z;
        globe += GLOW * edge * (0.12 + 0.75 * edge * edge * edge);

        let solid = mix(0.92, 0.98, land) * disc;
        light = light * (1.0 - solid) + globe * disc;
        cover = 1.0 - (1.0 - cover) * (1.0 - solid);
    }
    return vec4<f32>(light, cover) * hologram.place.w;
}

// Marks and lines: `inner` and `outer` are the covers of the colour and of its dark edge.
fn painted(color: vec3<f32>, inner: f32, outer: f32, share: f32) -> vec4<f32> {
    let edge = 0.6 * max(outer - inner, 0.0);
    return vec4<f32>(color * inner + INK * edge, inner + edge) * share * hologram.place.w;
}

// Lines.

struct LineOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec3<f32>,
    // x: from the middle of the ribbon in pixels, y: along the line in radii.
    @location(1) ribbon: vec2<f32>,
    @location(2) @interpolate(flat) color: vec3<f32>,
    @location(3) @interpolate(flat) dashed: u32,
}

fn across(from_px: vec2<f32>, to_px: vec2<f32>) -> vec2<f32> {
    let d = to_px - from_px;
    let l = length(d);
    return select(vec2<f32>(0.0), vec2<f32>(-d.y, d.x) / l, l > 1.0e-3);
}

// One ribbon from the point of the instance to the next one. Both sides of a joint take the same
// corner, so the ribbons of a line meet without a gap and without covering each other.
@vertex
fn vs_line(@builtin(vertex_index) vertex: u32, @builtin(instance_index) index: u32) -> LineOut {
    var out: LineOut;
    let first = entries[index];
    if (first.kind & LINE_LAST) != 0u {
        // Past the end of a line: nothing.
        out.clip = vec4<f32>(2.0, 2.0, 0.0, 1.0);
        return out;
    }
    let corner = corner_of(vertex);
    let here_index = index + u32(corner.x);
    let here = entries[here_index];
    let at = turn(hologram.rotation, here.at);
    let here_px = pixel_of(at.xy);
    let a_px = pixel_of(turn(hologram.rotation, first.at).xy);
    let b_px = pixel_of(turn(hologram.rotation, entries[index + 1u].at).xy);
    let own = across(a_px, b_px);

    var other = own;
    if corner.x == 0.0 && (here.kind & LINE_FIRST) == 0u {
        other = across(pixel_of(turn(hologram.rotation, entries[index - 1u].at).xy), here_px);
    } else if corner.x == 1.0 && (here.kind & LINE_LAST) == 0u {
        other = across(here_px, pixel_of(turn(hologram.rotation, entries[here_index + 1u].at).xy));
    }
    // A line that turns back on itself has no such corner: there the ribbon ends square.
    let together = dot(own, other);
    var normal = own;
    if together > 0.0 {
        normal = (own + other) / (1.0 + together);
    }

    let half_px = hologram.picture.z * (0.5 + EDGE) + 1.0;
    let side = corner.y * 2.0 - 1.0;
    out.at = at;
    out.clip = clip_of(here_px + normal * side * half_px);
    out.ribbon = vec2<f32>(side * half_px, here.extent);
    out.color = first.color;
    out.dashed = first.kind & LINE_DASHED;
    return out;
}

@fragment
fn fs_line(in: LineOut) -> @location(0) vec4<f32> {
    let width = hologram.picture.z;
    let off = abs(in.ribbon.x);
    let along_px = max(fwidth(in.ribbon.y), 1.0e-6);
    var inner = saturate(0.5 * width - off + 0.5);
    var outer = saturate((0.5 + EDGE) * width - off + 0.5);
    if in.dashed != 0u {
        let period = 0.075;
        let from_middle = abs(fract(in.ribbon.y / period) - 0.5) * period;
        // Dashes shorter than two pixels run into an even, thinner line.
        let fine = smoothstep(2.0, 4.0, period / along_px);
        let dash = saturate((0.29 * period - from_middle) / along_px + 0.5);
        inner *= mix(0.58, dash, fine);
        outer *= mix(0.58, saturate((0.29 * period - from_middle) / along_px + 0.5 + EDGE * width), fine);
    }
    return painted(in.color, inner, outer, strength(in.at));
}

// Marks.

struct MarkOut {
    @builtin(position) clip: vec4<f32>,
    // From the mark's middle in pixels.
    @location(0) off: vec2<f32>,
    @location(1) @interpolate(flat) half_px: f32,
    @location(2) @interpolate(flat) color: vec3<f32>,
    @location(3) @interpolate(flat) shape: u32,
    @location(4) @interpolate(flat) share: f32,
}

@vertex
fn vs_mark(@builtin(vertex_index) vertex: u32, @builtin(instance_index) index: u32) -> MarkOut {
    var out: MarkOut;
    let mark = entries[index];
    let at = turn(hologram.rotation, mark.at);
    out.half_px = max(mark.extent * hologram.place.z, 1.5 * hologram.picture.z);
    let reach = 1.9 * out.half_px + 2.0;
    out.off = (corner_of(vertex) * 2.0 - 1.0) * reach;
    out.clip = clip_of(pixel_of(at.xy) + out.off);
    out.color = mark.color;
    out.shape = mark.kind;
    out.share = strength(at);
    return out;
}

@fragment
fn fs_mark(in: MarkOut) -> @location(0) vec4<f32> {
    let h = in.half_px;
    let a = abs(in.off);
    // Distance to the outline in pixels, less than 0 inside.
    var d = length(in.off) - h;
    if in.shape == DIAMOND {
        d = (a.x + a.y - h) * 0.70710678;
    } else if in.shape != DOT && in.shape != RING {
        d = max(a.x, a.y) - h;
    }
    if in.shape == RING {
        let thick = max(0.17 * h, 0.5 * hologram.picture.z);
        d = abs(d + thick) - thick;
    }
    let inner = saturate(0.5 - d);
    let outer = saturate(EDGE * hologram.picture.z + 0.5 - d);
    let halo = 0.22 * exp(-3.0 * max(d, 0.0) / h) * (1.0 - smoothstep(0.6 * h, 0.9 * h, d));
    var out = painted(in.color, inner, outer, in.share);
    out += vec4<f32>(in.color, 0.0) * halo * (1.0 - inner) * in.share * hologram.place.w;
    return out;
}
