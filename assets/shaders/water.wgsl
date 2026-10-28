// The water pass (D33): the ocean and lakes as an analytic sphere cap per pixel from the water
// level map, rivers from the river depth target, shaded over the lit HDR frame into the second
// HDR target, and the view from under the water. Compiled appended to `atmosphere.wgsl` and
// `lighting.wgsl`, whose structs, group 0 and group 2 bindings and lighting helpers it uses.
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
// through `frame.camera`. The camera's altitude comes from the CPU in f64 (`water.params.w`);
// the altitudes of hits and the sphere roots are formed from it without the squares of
// planetary radii, so a camera a metre above the sea of a 600 km planet places the shoreline to
// millimetres rather than to the 6 cm of an f32 at that radius.

struct Water {
    // x: time as a fraction of the wave time period. y: 1 when the level map holds data.
    // z: cells per face of the level map, 0 without one. w: camera altitude above the mean
    // radius in metres.
    params: vec4<f32>,
    // xyz: camera position modulo the wave period along each body fixed axis. w: 1 when river
    // strips were drawn into the river depth target this frame.
    wave_origin: vec4<f32>,
    // rgb: shallow absorption per metre of water path, how fast the bottom fades. w: highest
    // level on the map.
    absorption_shallow: vec4<f32>,
    // rgb: deep absorption per metre of water path, how fast the water's own colour takes over.
    // w: angular size of a pixel.
    absorption_deep: vec4<f32>,
    // rgb: scattering colour, the albedo of deep water. w: Fresnel reflectance at normal
    // incidence.
    scattering: vec4<f32>,
    // rgb: foam albedo. w: foam depth, the water depth under which foam shows.
    foam: vec4<f32>,
    // x: wave amplitude (rms slope). y: wave scale (wavelength of the largest waves). z: far
    // field distance, where the waves have flattened out. w: sun glint exponent.
    waves: vec4<f32>,
    // Per wave, xyz: wave vector in cycles per metre, whole cycles over the wave period. w: whole
    // cycles over the time period.
    wave_k: array<vec4<f32>, 12>,
    // Per wave, xyz: slope amplitude along the wave's direction. w: phase offset in cycles.
    wave_s: array<vec4<f32>, 12>,
};

@group(3) @binding(0) var<uniform> water: Water;
@group(3) @binding(1) var lit_tex: texture_2d<f32>;
@group(3) @binding(2) var river_depth_tex: texture_depth_2d;
@group(3) @binding(3) var level_map: texture_2d_array<f32>;

const WAVE_COUNT: u32 = 12u;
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

@vertex
fn water_vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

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

// Water level at the direction of `p` (relative to the planet centre), NO_LEVEL without water:
// the bilinear blend of the four surrounding nodes, renormalised over the nodes that hold water.
// A blend with the no water sentinel would dry a whole cell along every coast; renormalised, the
// level reaches one cell past the last wet node and the per pixel terrain test draws the shore.
fn water_level(p: vec3<f32>) -> f32 {
    let cells = water.params.z;
    if cells < 1.0 {
        return NO_LEVEL;
    }
    let t = level_texel(p, cells);
    let base = clamp(floor(t.xy), vec2<f32>(0.0), vec2<f32>(cells - 1.0));
    let f = clamp(t.xy - base, vec2<f32>(0.0), vec2<f32>(1.0));
    let i = vec2<i32>(base);
    let layer = i32(t.z);
    let levels = vec4<f32>(
        textureLoad(level_map, i, layer, 0).r,
        textureLoad(level_map, i + vec2<i32>(1, 0), layer, 0).r,
        textureLoad(level_map, i + vec2<i32>(0, 1), layer, 0).r,
        textureLoad(level_map, i + vec2<i32>(1, 1), layer, 0).r,
    );
    let wet = levels > vec4<f32>(NO_WATER_BELOW);
    let weights = vec4<f32>((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
    let wet_weights = select(vec4<f32>(0.0), weights, wet);
    let total = dot(wet_weights, vec4<f32>(1.0));
    if total <= 0.0 {
        return NO_LEVEL;
    }
    return dot(wet_weights, select(vec4<f32>(0.0), levels, wet)) / total;
}

// Altitude above the mean radius of the camera relative point `pos`, from the camera's own:
// |c + pos|^2 - R^2 = h (2R + h) + 2 c.pos + pos.pos.
fn altitude_of(pos: vec3<f32>) -> f32 {
    let c = frame.camera.xyz;
    let radius = bottom_radius();
    let h = water.params.w;
    let excess = h * (2.0 * radius + h) + 2.0 * dot(c, pos) + dot(pos, pos);
    return excess / (length(c + pos) + radius);
}

// Distance along the ray (`b` = dot(camera, ray)) to the sphere at `level` above the mean radius:
// the near root from outside (`entering`, -1 on a miss or when the sphere is behind the camera),
// the far root from inside. The constant term |c|^2 - (R + level)^2 comes from the altitudes and
// the roots from the stable pair q and c / q.
fn sphere_root(level: f32, b: f32, entering: bool) -> f32 {
    let dh = water.params.w - level;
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

struct Waves {
    // Slope of the wave height field, body fixed axes (projected onto the surface by the caller).
    slope: vec3<f32>,
    // Height of the pattern relative to its amplitude, -1 to 1.
    crest: f32,
};

// The wave pattern at `q` (a position on the surface relative to the wave origin): a sum of
// sines whose wave vectors are whole cycles over the wave period and whose frequencies are whole
// cycles over the time period, so the pattern is the same wherever the render origin is and
// wraps with the time. Waves shorter than a few pixels fade out before they alias, and every
// wave fades out towards the far field distance.
fn waves_at(q: vec3<f32>, distance: f32, cos_incidence: f32) -> Waves {
    var out: Waves;
    out.slope = vec3<f32>(0.0);
    out.crest = 0.0;
    let far_field = water.waves.z;
    let flat = 1.0 - smoothstep(0.3 * far_field, far_field, distance);
    if flat <= 0.0 {
        return out;
    }
    let footprint = distance * water.absorption_deep.w / max(cos_incidence, 0.05);
    let tau = water.params.x;
    var weight = 0.0;
    for (var i = 0u; i < WAVE_COUNT; i++) {
        let k = water.wave_k[i];
        let s = water.wave_s[i];
        let fade = flat * (1.0 - smoothstep(0.12, 0.3, footprint * length(k.xyz)));
        if fade > 0.0 {
            let phase = 2.0 * PI * fract(dot(k.xyz, q) - k.w * tau + s.w);
            let amplitude = length(s.xyz) * fade;
            out.slope += s.xyz * (cos(phase) * fade);
            out.crest += amplitude * sin(phase);
            weight += amplitude;
        }
    }
    out.crest /= max(weight, 1.0e-6);
    return out;
}

struct AirPath {
    transmittance: vec3<f32>,
    // In-scattered radiance, sun illuminance included.
    luminance: vec3<f32>,
};

// The atmosphere between the camera and the point `distance` along `dir` through pixel `uv`:
// the blend of the froxel volume and the per pixel march that `fs_main` in lighting.wgsl applies
// to terrain, so water and terrain at the same distance get the same haze.
fn air_path(uv: vec2<f32>, dir: vec3<f32>, distance: f32) -> AirPath {
    let camera = lift_above_view_ground(frame.camera.xyz);
    let camera_r = length(camera);
    let inside = camera_r < top_radius();
    var lut_weight = 1.0;
    var atmosphere_radius_rad = PI;
    if !inside {
        atmosphere_radius_rad = asin(min(top_radius() / camera_r, 1.0));
        lut_weight = smoothstep(MARCH_BELOW_RAD, LUTS_ABOVE_RAD, atmosphere_radius_rad);
    }
    let entry = max(distance_to_atmosphere(camera, dir), 0.0);
    let range = atmosphere.radii.w;
    let along = distance - entry;
    var froxel_weight = lut_weight;
    if !inside {
        let from_centre = acos(clamp(dot(dir, -camera / camera_r), -1.0, 1.0));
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
    if march_weight > 0.0 {
        let march = march_view(camera, dir, distance);
        out.transmittance = mix(out.transmittance, march.transmittance, march_weight);
        out.luminance = mix(out.luminance, march.luminance, march_weight);
    }
    out.luminance *= frame.sun_illuminance.rgb;
    return out;
}

// Sky radiance the water reflects along `dir` at radius `r` with sun zenith cosine `mu_sun`. The
// sky view LUT holds the sky seen from the camera, which stands for the sky over the water while
// the camera is low; higher up the reflection turns into the mean sky radiance over the water
// (its irradiance over pi), so the sea seen from orbit does not reflect space.
fn sky_reflection(dir: vec3<f32>, r: f32, mu_sun: f32) -> vec3<f32> {
    let height = top_radius() - bottom_radius();
    let high = smoothstep(REFLECTION_LUT_BELOW * height, REFLECTION_MEAN_ABOVE * height, water.params.w);
    var radiance = sky_irradiance(r, mu_sun) * (frame.params.z / PI);
    if high < 1.0 {
        let from_camera = sky_view_radiance(lift_above_ground(frame.camera.xyz), dir, false);
        radiance = mix(from_camera, radiance, high);
    }
    return radiance * frame.sun_illuminance.rgb + frame.night.rgb;
}

// The view from under the water at the camera's own direction: the bottom, or the surface from
// below, through the water with the same absorption and no Fresnel. Inside Snell's window the
// surface shows what is above it, dimmed; outside it mirrors the water.
fn under_water(lit: vec3<f32>, ray: vec3<f32>, b: f32, t_ground: f32, camera_level: f32) -> vec3<f32> {
    let camera = frame.camera.xyz;
    let up = normalize(camera);
    // The water's own light at the camera's depth: the light over the surface, dimmed on the way
    // down.
    let below = max(camera_level - water.params.w, 0.0);
    let body = surface_radiance(camera, up, water.scattering.rgb)
        * exp(-water.absorption_shallow.rgb * below);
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

@fragment
fn water_fs(@builtin(position) clip: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(clip.xy);
    let lit = textureLoad(lit_tex, coord, 0);
    let uv = clip.xy / frame.params.xy;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let ray = normalize(unproject(ndc, 1.0));
    let camera = frame.camera.xyz;
    let h_cam = water.params.w;
    let b = dot(camera, ray);
    let depth = textureLoad(depth_tex, coord, 0);

    var ground = vec3<f32>(0.0);
    var t_ground = FAR;
    var h_ground = 0.0;
    if depth > 0.0 {
        ground = unproject(ndc, depth);
        t_ground = length(ground);
        h_ground = altitude_of(ground);
    }

    let camera_level = water_level(camera);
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
                let l = water_level(camera + t_sea * ray);
                if l > NO_WATER_BELOW && h_cam > l {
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
        if t_surface >= FAR && depth > 0.0 && h_ground < water.absorption_shallow.w {
            let l = water_level(camera + ground);
            if l > NO_WATER_BELOW && h_ground < l && h_cam > l {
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
            let strip = unproject(ndc, river_depth);
            let t = length(strip);
            let h = altitude_of(strip);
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
    let r = max(length(p), bottom_radius() + ground_offset());
    let mu_sun = dot(up, sun);
    let sun_light = frame.sun_illuminance.rgb * transmittance_to_top(r, mu_sun) * planet_shadow(r, mu_sun);

    var path = DEEP_M;
    var depth_m = DEEP_M;
    if t_ground < FAR {
        path = max(t_ground - t_surface, 0.0);
        depth_m = max(level - h_ground, 0.0);
    }

    let wave = waves_at(water.wave_origin.xyz + t_surface * ray, t_surface, abs(dot(ray, up)));
    let n = normalize(up - (wave.slope - up * dot(wave.slope, up)));
    let v = -ray;
    let f0 = water.scattering.w;
    let fresnel = f0 + (1.0 - f0) * pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 5.0);
    var reflected = reflect(ray, n);
    let rise = dot(reflected, up);
    if rise < 0.01 {
        reflected = normalize(reflected + up * (0.01 - rise));
    }
    let sky = sky_reflection(reflected, r, mu_sun);
    let half_vector = normalize(sun + v);
    let shininess = water.waves.w;
    let glint_fresnel = f0 + (1.0 - f0) * pow(1.0 - clamp(dot(v, half_vector), 0.0, 1.0), 5.0);
    let glint = sun_light * glint_fresnel * ((shininess + 8.0) / (8.0 * PI))
        * pow(max(dot(n, half_vector), 0.0), shininess) * max(dot(n, sun), 0.0);

    // The bottom fades with the shallow absorption while the water's own colour builds up with
    // the deep absorption, lit like a horizontal surface.
    let bottom = exp(-water.absorption_shallow.rgb * path);
    let own = vec3<f32>(1.0) - exp(-water.absorption_deep.rgb * path);
    let body = surface_radiance(p, up, water.scattering.rgb) * own;

    // Foam where the water is shallow, its soft edge wandering with the waves.
    let foam_depth = water.foam.w;
    var foam = 0.0;
    if foam_depth > 0.0 && depth_m < 2.0 * foam_depth {
        foam = 1.0 - smoothstep(0.55, 1.0, depth_m / foam_depth + 0.3 * wave.crest);
    }
    let foam_colour = surface_radiance(p, n, water.foam.rgb);

    // The lit frame behind already carries the atmosphere up to the bottom; the part in front of
    // the surface is taken out, the rest passes through the water and the surface, and the
    // atmosphere in front of the surface goes back on top of everything.
    let air = air_path(uv, ray, t_surface);
    let through = max(lit.rgb - air.luminance, vec3<f32>(0.0)) * bottom * ((1.0 - fresnel) * (1.0 - foam));
    let surface = mix((1.0 - fresnel) * body + fresnel * sky + glint, foam_colour, foam);
    return vec4<f32>(through + surface * air.transmittance + air.luminance, 1.0);
}
