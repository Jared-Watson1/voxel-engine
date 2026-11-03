// The water pass (D33): the ocean and lakes as an analytic sphere cap per pixel from the water
// level map, rivers from the river depth target, shaded over the lit HDR frame into the second
// HDR target, and the view from under the water. Part of the lighting module, which is
// `atmosphere.wgsl`, `shadow_sample.wgsl`, `ao_sample.wgsl`, `night.wgsl`, this file and
// `lighting.wgsl` in that order (`crates/vx_render/src/lighting.rs`); it uses their structs,
// group 0 and group 2 bindings and lighting helpers. Its group 3 bindings 4 to 9 are those of
// the lighting pass's group 3 (D42); 12 (the lit frame) and 13 (the wave pattern's storage)
// belong to the separate water pass only, until workstream L folds the water into the lighting.
// `Water` matches `WaterUniform` in `crates/vx_render/src/water.rs` (engineering rule 9).
//
// Per pixel: the terrain hit from depth; a water surface where the ray meets the sea level
// sphere before the terrain at a direction the map holds water, or where the terrain hit lies
// under the level of its own direction; a river strip nearer than that surface replaces it. The
// surface shows the lit frame behind it through the water (the bottom fading per channel, the
// water's own colour building up), the sky and the sun glint by Fresnel on a wave normal that
// flattens with distance, foam where the water is shallow, and the atmosphere in front of it.
// Pixels without water are copied unchanged.
//
// Precision (D4, rule 1): every position is camera relative or relative to the planet centre
// through `frame.camera`. The camera's altitude comes from the CPU in f64 (`water.camera.w`);
// the altitudes of hits and the sphere roots are formed from it without the squares of
// planetary radii, so a camera a metre above the sea of a 600 km planet places the shoreline to
// millimetres rather than to the 6 cm of an f32 at that radius.
//
// Cost: the pass budget (`Budgets::WATER_MS`) leaves a few hundred instructions per pixel on an
// M1 at 1080p. The hot path has no loops (naga bounds every loop on Metal, which costs more than
// a short body), the view ray comes interpolated from the vertex stage and distances from linear
// depth, the level map is one gather, terms that depend only on the camera come from the CPU,
// and the wave normal is two texture samples.

struct Water {
    // x: time as a fraction of the time period. y: 1 when the level map is set. z: cells per face
    // of the level map, 0 without one. w: highest level on the map.
    params: vec4<f32>,
    // xyz: camera position relative to the planet centre (as `frame.camera`, for the vertex
    // stage). w: camera altitude above the mean radius in metres.
    camera: vec4<f32>,
    // xyz: the view ray through the screen centre at the near plane (not unit). w: angular size
    // of a pixel.
    ray_centre: vec4<f32>,
    // xyz: the change of that ray per unit of x in normalised device coordinates. w: atmosphere
    // height.
    ray_dx: vec4<f32>,
    // xyz: the change per unit of y. w: unused.
    ray_dy: vec4<f32>,
    // xyz: unit camera forward. w: near plane distance; a reverse-Z depth d at distance t along
    // unit ray r is near / (t dot(forward, r)).
    forward: vec4<f32>,
    // xyz: up at the camera the sky view LUT was computed for. w: zenith angle of its horizon.
    sky_up: vec4<f32>,
    // xyz: unit horizontal direction towards the sun there. w: 1 when the sun is off the zenith.
    sky_sun: vec4<f32>,
    // x: 1 when the camera is inside the atmosphere. y: angular radius of the atmosphere seen
    // from the camera (pi inside it). z: water level over the camera, NO_LEVEL without water
    // (decided on the CPU in f64). w: unused.
    air: vec4<f32>,
    // xyz: camera position modulo the wave period along each body fixed axis. w: 1 when river
    // strips were drawn into the river depth target this frame.
    wave_origin: vec4<f32>,
    // rgb: shallow absorption per metre of water path, how fast the bottom fades. w: unused.
    absorption_shallow: vec4<f32>,
    // rgb: deep absorption per metre of water path, how fast the water's own colour takes over.
    // w: unused.
    absorption_deep: vec4<f32>,
    // rgb: scattering colour, the albedo of deep water. w: Fresnel reflectance at normal
    // incidence.
    scattering: vec4<f32>,
    // rgb: foam albedo. w: foam depth, the water depth under which foam shows.
    foam: vec4<f32>,
    // x: wave amplitude (rms slope). y: wave scale (mean wavelength of the largest waves). z: far
    // field distance, where the waves have flattened out. w: sun glint exponent.
    waves: vec4<f32>,
    // Per wave layer, x: pattern periods per metre (a whole number of periods over the wave
    // period). y: slope amplitude. z: highest frequency of the layer, cycles per metre. w: unused.
    wave_layers: array<vec4<f32>, 2>,
    // Per wave layer, xyz: drift of the pattern in periods per time period (whole numbers, so
    // the pattern wraps with the time). w: unused.
    wave_drift: array<vec4<f32>, 2>,
};

@group(3) @binding(4) var<uniform> water: Water;
@group(3) @binding(5) var river_depth_tex: texture_depth_2d;
@group(3) @binding(6) var level_map: texture_2d_array<f32>;
@group(3) @binding(7) var level_sampler: sampler;
@group(3) @binding(8) var wave_pattern: texture_3d<f32>;
@group(3) @binding(9) var wave_sampler: sampler;
@group(3) @binding(12) var lit_tex: texture_2d<f32>;
@group(3) @binding(13) var wave_pattern_out: texture_storage_3d<rgba8snorm, write>;

// Levels under this are the map's no water sentinel (`PlanetAtlas::NO_WATER`, f32::MIN).
const NO_WATER_BELOW: f32 = -1.0e30;
const NO_LEVEL: f32 = -3.0e38;
const FAR: f32 = 1.0e30;
// Water path and depth behind a surface with nothing drawn behind it.
const DEEP_M: f32 = 1.0e5;
// Cosine of the critical angle of water (refractive index 1.33): flatter rays meet the surface
// from below in total internal reflection, steeper ones see out through Snell's window.
const SNELL_WINDOW_COS: f32 = 0.66;
// Share of the light from above that the surface passes downwards.
const UNDERSIDE_TRANSMISSION: f32 = 0.8;
// Camera altitudes, as fractions of the atmosphere height, over which the sky reflection turns
// from the camera's sky view LUT into the mean sky over the water.
const REFLECTION_LUT_BELOW: f32 = 0.02;
const REFLECTION_MEAN_ABOVE: f32 = 0.2;
// The wave pattern texture: texels per edge (`WAVE_PATTERN_SIZE` in water.rs), its sines, and
// the scale that fits its values into the snorm range.
const WAVE_PATTERN_SIZE: u32 = 64u;
const PATTERN_SINES: u32 = 16u;
const PATTERN_SCALE: f32 = 3.0;

// The cube sphere mapping of D21 (`crates/vx_worldgen/src/cubemap.rs`): the face of the largest
// absolute component (ties to x, then y), the gnomonic coordinates of the face's axes ((y, z) on
// the X faces, (z, x) on the Y faces, (x, y) on the Z faces) over the major component, the grid
// coordinate a = 5x / (4 + |x|). Returns the node coordinates (0 to `cells`) and the face of the
// direction of `p`. Mirrored on the CPU by `level_texel` in the tests of water.rs.
fn level_texel(p: vec3<f32>, cells: f32) -> vec3<f32> {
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

// Water at the direction of `p` (relative to the planet centre): x the level, NO_LEVEL without
// water, the bilinear blend of the four surrounding nodes renormalised over the nodes that hold
// water; y the depth allowance, their plain bilinear blend. A blend with the no water sentinel
// would dry a whole cell along every coast; renormalised, the level reaches one cell past the
// last wet node and the per pixel terrain test draws the shore, while the allowance (negative on
// dry nodes by their height above the water) stops it just past the shore instead of filling
// every hollow under the level in that cell (`PlanetAtlas::water_depth_layers`). Two gathers at
// the corner the four node texels share, so the hardware picks exactly them. Mirrored on the CPU
// by `water_at` in water.rs.
fn water_at(p: vec3<f32>) -> vec2<f32> {
    let cells = water.params.z;
    if cells < 1.0 {
        return vec2<f32>(NO_LEVEL, 0.0);
    }
    let t = level_texel(p, cells);
    let base = clamp(floor(t.xy), vec2<f32>(0.0), vec2<f32>(cells - 1.0));
    let f = clamp(t.xy - base, vec2<f32>(0.0), vec2<f32>(1.0));
    // Gather order: (i, j + 1), (i + 1, j + 1), (i + 1, j), (i, j).
    let uv = (base + 1.0) / (cells + 1.0);
    let levels = textureGather(0, level_map, level_sampler, uv, i32(t.z));
    let depths = textureGather(1, level_map, level_sampler, uv, i32(t.z));
    let weights = vec4<f32>((1.0 - f.x) * f.y, f.x * f.y, f.x * (1.0 - f.y), (1.0 - f.x) * (1.0 - f.y));
    let wet = levels > vec4<f32>(NO_WATER_BELOW);
    let wet_weights = select(vec4<f32>(0.0), weights, wet);
    let total = dot(wet_weights, vec4<f32>(1.0));
    if total <= 0.0 {
        return vec2<f32>(NO_LEVEL, 0.0);
    }
    return vec2<f32>(dot(wet_weights, select(vec4<f32>(0.0), levels, wet)) / total, dot(weights, depths));
}

// Altitude above the mean radius of the point `t` along the unit ray with `b` = dot(camera,
// ray), from the camera's own: |c + t r|^2 - R^2 = h (2R + h) + t (2b + t).
fn altitude_along(t: f32, b: f32) -> f32 {
    let radius = bottom_radius();
    let h = water.camera.w;
    let excess = h * (2.0 * radius + h) + t * (2.0 * b + t);
    return excess / (sqrt(max(radius * radius + excess, 0.0)) + radius);
}

// Distance along the ray (`b` = dot(camera, ray)) to the sphere at `level` above the mean radius:
// the near root from outside (`entering`, -1 on a miss or when the sphere is behind the camera),
// the far root from inside. The constant term |c|^2 - (R + level)^2 comes from the altitudes and
// the roots from the stable pair q and c / q.
fn sphere_root(level: f32, b: f32, entering: bool) -> f32 {
    let dh = water.camera.w - level;
    let c = dh * (2.0 * (bottom_radius() + level) + dh);
    let disc = b * b - c;
    if disc < 0.0 {
        return -1.0;
    }
    let q = -(b + select(-1.0, 1.0, b >= 0.0) * sqrt(disc));
    if entering {
        if c < 0.0 || b >= 0.0 {
            return -1.0;
        }
        return c / q;
    }
    return select(c / q, q, b < 0.0);
}

// One layer of the wave pattern at `q` (relative to the wave origin): xyz the slope, w the
// height relative to the amplitude, faded out before the layer's waves alias (a few pixels per
// wave) and towards the far field.
fn wave_layer(layer: vec4<f32>, drift: vec4<f32>, q: vec3<f32>, footprint: f32, flat: f32) -> vec4<f32> {
    let fade = flat * (1.0 - smoothstep(0.12, 0.3, footprint * layer.z));
    if fade <= 0.0 {
        return vec4<f32>(0.0);
    }
    let u = fract(q * layer.x + drift.xyz * water.params.x);
    let s = textureSampleLevel(wave_pattern, wave_sampler, u, 0.0) * PATTERN_SCALE;
    return vec4<f32>(s.xyz * (layer.y * fade), s.w * fade);
}

// Share of the wave slope kept at grazing incidence. Near the horizon the waves of a low camera
// turn into streaks of sky and deep water; the stylised sea stays calm there, with enough left
// for a glint path under a low sun.
const GRAZING_CALM: f32 = 0.35;

// The wave normal's slope (xyz, body fixed) and crest height (w, about -1 to 1) at `q`: two
// layers of one periodic pattern at different scales drifting in different directions. Each
// layer's scale is a whole number of periods over the wave period and its drift a whole number
// of periods over the time period, so the pattern is the same wherever the render origin is and
// wraps with the time.
fn waves_at(q: vec3<f32>, distance: f32, cos_incidence: f32) -> vec4<f32> {
    let far_field = water.waves.z;
    let flat = 1.0 - smoothstep(0.3 * far_field, far_field, distance);
    if flat <= 0.0 {
        return vec4<f32>(0.0);
    }
    let footprint = distance * water.ray_centre.w / max(cos_incidence, 0.05);
    let w0 = wave_layer(water.wave_layers[0], water.wave_drift[0], q, footprint, flat);
    let w1 = wave_layer(water.wave_layers[1], water.wave_drift[1], q, footprint, flat);
    let calm = mix(GRAZING_CALM, 1.0, smoothstep(0.03, 0.4, cos_incidence));
    return vec4<f32>((w0.xyz + w1.xyz) * calm, 0.5 * (w0.w + w1.w));
}

struct AirPath {
    transmittance: vec3<f32>,
    // In-scattered radiance, sun illuminance included.
    luminance: vec3<f32>,
};

// Steps of the march that stands in for the froxels where they fall short. Fewer than the
// lighting pass's 24: from outside the atmosphere the water only meets it on the rim of a large
// planet disc or on a small disc, a few pixels either way, and a quarter of the cost keeps the
// orbit view inside the budget.
const AIR_MARCH_STEPS: f32 = 8.0;

// The atmosphere between the camera and the point `distance` along `dir` through pixel `uv`:
// the blend of the froxel volume and the per pixel march that `fs_main` in lighting.wgsl applies
// to terrain, so water and terrain at the same distance get the same haze. From inside the
// atmosphere the froxels start at the camera. The terms that depend only on the camera come from
// the CPU (`water.air`).
fn air_path(uv: vec2<f32>, dir: vec3<f32>, distance: f32) -> AirPath {
    let range = atmosphere.radii.w;
    var froxel_weight = 1.0;
    var along = distance;
    let camera = lift_above_view_ground(frame.camera.xyz);
    var entry = 0.0;
    if water.air.x < 0.5 {
        let atmosphere_radius_rad = water.air.y;
        froxel_weight = smoothstep(MARCH_BELOW_RAD, LUTS_ABOVE_RAD, atmosphere_radius_rad);
        entry = max(distance_to_atmosphere(camera, dir), 0.0);
        along = distance - entry;
        let from_centre = acos(clamp(-dot(dir, water.sky_up.xyz), -1.0, 1.0));
        let margin = (atmosphere_radius_rad - from_centre) / max(frame.params.w, 1.0e-4);
        froxel_weight *= smoothstep(1.0, 2.0, margin);
    }
    froxel_weight *= 1.0 - smoothstep(0.9 * range, range, along);
    let march_weight = 1.0 - froxel_weight;
    var froxel = vec4<f32>(0.0);
    if froxel_weight > 0.0 {
        let w = sqrt(max(along, 0.0) / range);
        let slice = w * AERIAL_SIZE;
        var fade = 1.0;
        var w_lookup = w;
        if slice < 0.5 {
            fade = clamp(slice * 2.0, 0.0, 1.0);
            w_lookup = 0.5 / AERIAL_SIZE;
        }
        froxel = textureSampleLevel(aerial_lut, lut_sampler, vec3<f32>(uv, w_lookup), 0.0) * fade;
    }
    var out: AirPath;
    out.transmittance = vec3<f32>(1.0 - froxel.a);
    out.luminance = froxel.rgb;
    if march_weight > 0.0 && along > 0.0 {
        let march = integrate_scattering(camera + entry * dir, dir, frame.sun_direction.xyz, along, AIR_MARCH_STEPS, entry == 0.0, false, true, false, view_ground_radius());
        out.transmittance = mix(out.transmittance, march.transmittance, march_weight);
        out.luminance = mix(out.luminance, march.luminance, march_weight);
    }
    out.luminance *= frame.sun_illuminance.rgb;
    return out;
}

// Light at a point of the water at radius `r` with sun zenith cosine `mu_sun`, as the terms of
// `surface_radiance` in lighting.wgsl: the sun through the atmosphere and the sky irradiance on
// a horizontal surface.
struct SurfaceLight {
    sun: vec3<f32>,
    sky: vec3<f32>,
};

fn surface_light(r: f32, mu_sun: f32) -> SurfaceLight {
    let e_sun = frame.sun_illuminance.rgb;
    var light: SurfaceLight;
    light.sun = e_sun * transmittance_to_top(r, mu_sun) * planet_shadow(r, mu_sun);
    light.sky = sky_irradiance(r, mu_sun) * e_sun * frame.params.z;
    return light;
}

// Radiance of a Lambert surface of `albedo` facing `n` under `light` at the point whose up is
// `up`: direct sun, the sky on the upper hemisphere of the normal and the night floor.
fn lambert(albedo: vec3<f32>, n: vec3<f32>, up: vec3<f32>, light: SurfaceLight) -> vec3<f32> {
    let hemisphere = 0.5 + 0.5 * dot(n, up);
    let irradiance = light.sun * max(dot(n, frame.sun_direction.xyz), 0.0) + light.sky * hemisphere;
    return albedo / PI * irradiance + albedo * frame.night.rgb * hemisphere;
}

// The sky view LUT along `dir` above the horizon, as `sky_view_radiance` in lighting.wgsl with the
// terms that depend only on the camera from the CPU.
fn sky_lut(dir: vec3<f32>) -> vec3<f32> {
    let up = water.sky_up.xyz;
    let view_zenith_cos = dot(dir, up);
    let side = dir - up * view_zenith_cos;
    let side_length = length(side);
    var light_view_cos = 1.0;
    if water.sky_sun.w > 0.5 && side_length > 1.0e-5 {
        light_view_cos = dot(water.sky_sun.xyz, side) / side_length;
    }
    let coord = acos(clamp(view_zenith_cos, -1.0, 1.0)) / water.sky_up.w;
    let v = 0.5 * (1.0 - sqrt(max(1.0 - coord, 0.0)));
    let u = sqrt(clamp(-light_view_cos * 0.5 + 0.5, 0.0, 1.0));
    let uv = vec2<f32>(sub_uv_from_unit(u, SKY_VIEW_SIZE.x), sub_uv_from_unit(clamp(v, 0.0, 1.0), SKY_VIEW_SIZE.y));
    return textureSampleLevel(sky_view_lut, lut_sampler, uv, 0.0).rgb;
}

// Fresnel reflectance over which the reflection turns from the mean sky into the sky view LUT:
// looking down into the water a few percent of the sky shows and its mean is enough; towards
// grazing angles the reflected horizon and sunset colours matter.
const REFLECTION_DETAIL_FROM: f32 = 0.04;
const REFLECTION_DETAIL_TO: f32 = 0.1;

// Sky radiance the water reflects along `dir` with the Fresnel reflectance `fresnel`, the mean
// sky radiance over the water (its irradiance over pi) or the sky view LUT. The LUT holds the
// sky seen from the camera, which stands for the sky over the water while the camera is low;
// higher up the reflection stays the mean sky, so the sea seen from orbit does not reflect space.
fn sky_reflection(dir: vec3<f32>, light: SurfaceLight, fresnel: f32) -> vec3<f32> {
    let height = water.ray_dx.w;
    let low = 1.0 - smoothstep(REFLECTION_LUT_BELOW * height, REFLECTION_MEAN_ABOVE * height, water.camera.w);
    let detail = low * smoothstep(REFLECTION_DETAIL_FROM, REFLECTION_DETAIL_TO, fresnel);
    var radiance = light.sky / PI;
    if detail > 0.0 {
        radiance = mix(radiance, sky_lut(dir) * frame.sun_illuminance.rgb, detail);
    }
    return radiance + frame.night.rgb;
}

// Schlick's approximation of the Fresnel reflectance for the cosine `c`.
fn schlick(c: f32) -> f32 {
    let f0 = water.scattering.w;
    let m = 1.0 - clamp(c, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (1.0 - f0) * (m2 * m2 * m);
}

// The view from under the water at the camera's own direction: the bottom, or the surface from
// below, through the water with the same absorption and no Fresnel. Inside Snell's window the
// surface shows what is above it, dimmed; outside it mirrors the water.
fn under_water(lit: vec3<f32>, ray: vec3<f32>, b: f32, t_ground: f32, camera_level: f32) -> vec3<f32> {
    let up = normalize(frame.camera.xyz);
    let light = surface_light(bottom_radius() + camera_level, dot(up, frame.sun_direction.xyz));
    // The water's own light at the camera's depth: the light over the surface, dimmed on the way
    // down.
    let below = max(camera_level - water.camera.w, 0.0);
    let body = lambert(water.scattering.rgb, up, up, light) * exp(-water.absorption_shallow.rgb * below);
    let t_exit = sphere_root(camera_level, b, false);
    var behind = lit;
    var path = t_ground;
    if t_exit >= 0.0 && t_exit < t_ground {
        path = t_exit;
        let window = smoothstep(SNELL_WINDOW_COS - 0.04, SNELL_WINDOW_COS + 0.04, dot(ray, up));
        behind = mix(body, lit * UNDERSIDE_TRANSMISSION, window);
    }
    let bottom = exp(-water.absorption_shallow.rgb * path);
    let own = vec3<f32>(1.0) - exp(-water.absorption_deep.rgb * path);
    return behind * bottom + body * own;
}

struct WaterVertex {
    @builtin(position) clip: vec4<f32>,
    // The view ray at the near plane (not unit), linear across the screen.
    @location(0) ray: vec3<f32>,
};

@vertex
fn water_vs(@builtin(vertex_index) i: u32) -> WaterVertex {
    let ndc = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    var out: WaterVertex;
    out.clip = vec4<f32>(ndc, 0.0, 1.0);
    out.ray = water.ray_centre.xyz + ndc.x * water.ray_dx.xyz + ndc.y * water.ray_dy.xyz;
    return out;
}

@fragment
fn water_fs(in: WaterVertex) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(in.clip.xy);
    let lit = textureLoad(lit_tex, coord, 0);
    let depth = textureLoad(depth_tex, coord, 0);
    let ray = normalize(in.ray);
    let camera = frame.camera.xyz;
    let h_cam = water.camera.w;
    let b = dot(camera, ray);
    // Distance along the ray of a reverse-Z depth (vx_core::Projection: depth = near / view z).
    let depth_scale = water.forward.w / dot(water.forward.xyz, ray);

    var t_ground = FAR;
    var h_ground = 0.0;
    if depth > 0.0 {
        t_ground = depth_scale / depth;
        h_ground = altitude_along(t_ground, b);
    }

    // The level over the camera comes from the CPU (`level_at` in water.rs), decided in f64.
    let camera_level = water.air.z;
    if camera_level > NO_WATER_BELOW && h_cam < camera_level {
        return vec4<f32>(under_water(lit.rgb, ray, b, t_ground, camera_level), 1.0);
    }

    // The water surface: first where the ray meets the sea level sphere before the terrain at a
    // wet direction (the sea, its horizon over terrain beyond it, the planet where no terrain is
    // drawn), then the level at the terrain hit's own direction (lakes above the sea).
    var t_surface = FAR;
    var level = 0.0;
    if water.params.y > 0.5 {
        if h_cam > 0.0 {
            let t_sea = sphere_root(0.0, b, true);
            if t_sea >= 0.0 && t_sea < t_ground {
                let w = water_at(camera + t_sea * ray);
                let l = w.x;
                // Beyond the depth allowance the terrain behind lies too far under the level for
                // this water to reach it (no terrain: the sea from far away).
                let reaches = depth <= 0.0 || l - h_ground <= w.y;
                if l > NO_WATER_BELOW && h_cam > l && reaches {
                    var t = t_sea;
                    if l != 0.0 {
                        t = sphere_root(l, b, true);
                    }
                    if t >= 0.0 && t <= t_ground {
                        t_surface = t;
                        level = l;
                    }
                }
            }
        }
        if t_surface >= FAR && depth > 0.0 && h_ground < water.params.w {
            let w = water_at(camera + t_ground * ray);
            let l = w.x;
            if l > NO_WATER_BELOW && h_ground < l && l - h_ground <= w.y && h_cam > l {
                let t = sphere_root(l, b, true);
                if t >= 0.0 {
                    t_surface = min(t, t_ground);
                    level = l;
                }
            }
        }
    }
    if water.wave_origin.w > 0.5 {
        let river_depth = textureLoad(river_depth_tex, coord, 0);
        if river_depth > depth {
            let t = depth_scale / river_depth;
            let h = altitude_along(t, b);
            // Strips seen from below their own level are not drawn.
            if t < t_surface && h < h_cam {
                t_surface = t;
                level = h;
            }
        }
    }
    if t_surface >= FAR {
        return lit;
    }

    let p = camera + t_surface * ray;
    let up = normalize(p);
    let sun = frame.sun_direction.xyz;
    let light = surface_light(bottom_radius() + max(level, ground_offset()), dot(up, sun));

    var path = DEEP_M;
    var depth_m = DEEP_M;
    if t_ground < FAR {
        path = max(t_ground - t_surface, 0.0);
        depth_m = max(level - h_ground, 0.0);
    }

    let wave = waves_at(water.wave_origin.xyz + t_surface * ray, t_surface, abs(dot(ray, up)));
    let n = normalize(up - (wave.xyz - up * dot(wave.xyz, up)));
    let v = -ray;
    let fresnel = schlick(dot(n, v));
    var reflected = reflect(ray, n);
    let rise = dot(reflected, up);
    if rise < 0.01 {
        reflected = normalize(reflected + up * (0.01 - rise));
    }
    var surface = fresnel * sky_reflection(reflected, light, fresnel);
    let sun_n = dot(n, sun);
    if sun_n > 0.0 {
        let half_vector = normalize(sun + v);
        let shininess = water.waves.w;
        surface += light.sun * (schlick(dot(v, half_vector)) * (shininess + 8.0) / (8.0 * PI)
            * pow(max(dot(n, half_vector), 0.0), shininess) * sun_n);
    }

    // The bottom fades with the shallow absorption while the water's own colour builds up with
    // the deep absorption, lit like a horizontal surface.
    let bottom = exp(-water.absorption_shallow.rgb * path);
    let own = vec3<f32>(1.0) - exp(-water.absorption_deep.rgb * path);
    surface += (1.0 - fresnel) * lambert(water.scattering.rgb, up, up, light) * own;

    // Foam where the water is shallow: a solid line along the shore whose soft outer edge
    // wanders a little with the waves, gone by the foam depth.
    let foam_depth = water.foam.w;
    var foam = 0.0;
    if foam_depth > 0.0 && depth_m < 1.5 * foam_depth {
        foam = 1.0 - smoothstep(0.4, 0.85, depth_m / foam_depth + 0.12 * wave.w);
        surface = mix(surface, lambert(water.foam.rgb, n, up, light), foam);
    }

    // The lit frame behind already carries the atmosphere up to the bottom; the part in front of
    // the surface is taken out, the rest passes through the water and the surface, and the
    // atmosphere in front of the surface goes back on top of everything.
    let uv = in.clip.xy / frame.params.xy;
    let air = air_path(uv, ray, t_surface);
    let through = max(lit.rgb - air.luminance, vec3<f32>(0.0)) * bottom * ((1.0 - fresnel) * (1.0 - foam));
    return vec4<f32>(through + surface * air.transmittance + air.luminance, 1.0);
}

// One sine of the wave pattern: a whole number of cycles along each axis over the texture, so
// the texture tiles; directions on a Fibonacci half sphere, lengths of 3.5 to 6.5 cycles.
fn pattern_cycles(j: u32) -> vec3<f32> {
    let t = (f32(j) + 0.5) / f32(PATTERN_SINES);
    let z = 1.0 - t;
    let r = sqrt(max(1.0 - z * z, 0.0));
    let phi = f32(j) * 2.39996323;
    let length = mix(3.5, 6.5, fract(f32(j) * 0.618034));
    return round(vec3<f32>(r * cos(phi), r * sin(phi), z) * length);
}

// Writes the wave pattern texture once (and after a reload of this file): a sum of sines with
// equal slope amplitudes, xyz the gradient and w the height, both normalised to an rms of about
// one and divided by PATTERN_SCALE into the snorm range.
@compute @workgroup_size(4, 4, 4)
fn wave_pattern_main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= vec3<u32>(WAVE_PATTERN_SIZE)) {
        return;
    }
    let u = (vec3<f32>(id) + 0.5) / f32(WAVE_PATTERN_SIZE);
    var gradient = vec3<f32>(0.0);
    var height = 0.0;
    var heights = 0.0;
    for (var j = 0u; j < PATTERN_SINES; j++) {
        let k = pattern_cycles(j);
        let amplitude = 1.0 / length(k);
        let phase = 2.0 * PI * (dot(k, u) + fract(f32(j) * 0.754877666));
        gradient += k * (amplitude * cos(phase));
        height += amplitude * sin(phase);
        heights += 0.5 * amplitude * amplitude;
    }
    let rms_slope = sqrt(0.5 * f32(PATTERN_SINES));
    let value = vec4<f32>(gradient / rms_slope, height / sqrt(heights)) / PATTERN_SCALE;
    textureStore(wave_pattern_out, id, clamp(value, vec4<f32>(-1.0), vec4<f32>(1.0)));
}
