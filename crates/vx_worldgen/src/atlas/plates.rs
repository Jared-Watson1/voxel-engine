//! Plates, their boundaries, the initial crust and the uplift field (D31).
//!
//! Plate seeds lie on a seeded, randomly rotated and jittered Fibonacci sphere; a vertex belongs to
//! the seed with the largest dot product (plus a per plate weight, so plates differ in size) after
//! a low frequency domain warp of its direction, so boundaries wander. Each plate is continental or
//! oceanic (the continental plates cover about `1 - ocean_fraction` of the surface) and turns about
//! an Euler pole. Boundary vertices carry the convergent, divergent and shear components of the
//! neighbouring plate's velocity relative to their own; every vertex takes the components of the
//! nearest boundary vertex of its own plate (a Dijkstra search within the plate) and the polynomial
//! kernels of its plate pair turn them into the crust (static relief: shelves, trenches, ridges,
//! rifts, arc platforms) and the uplift rate (collision belts, arcs, rift shoulders, the slow rise
//! of continental interiors, hotspots). Widths scale with the radius from their values at 600 km.

use glam::{DQuat, DVec3};
use vx_core::PlanetParams;

use crate::seed::{derive_seed, derive_seed64, splitmix64};
use crate::simplex::{LANES, open_simplex_2s_3d};

use super::graph::{NONE, SphereGraph, distances_from, par_chunks};

const STREAM_PLATE_SEEDS: u64 = 0x40;
const STREAM_PLATE_WARP: u64 = 0x41;
const STREAM_CRUST: u64 = 0x42;
const STREAM_UPLIFT: u64 = 0x43;
const STREAM_HARDNESS: u64 = 0x44;
const STREAM_HOTSPOTS: u64 = 0x45;

/// Radius at which the kernel widths below hold; they scale linearly with the radius.
const REFERENCE_RADIUS_M: f64 = 600_000.0;

/// Cosine and sine of the golden angle `pi (3 - sqrt 5)`, the Fibonacci sphere's turn per point.
const GOLDEN_COS: f64 = -0.737_368_878_078_319_7;
const GOLDEN_SIN: f64 = 0.675_490_294_261_523_8;
/// Seed jitter as a share of the mean seed spacing.
const SEED_JITTER: f64 = 0.35;
/// Per plate additive weight on the dot product, 0 to this: larger weights grow larger plates.
const PLATE_WEIGHT: f64 = 0.22;
/// Domain warp of the plate assignment: amplitude on the unit sphere and base frequency.
const WARP_AMPLITUDE: f64 = 0.32;
const WARP_FREQUENCY: f64 = 1.7;
/// Euler rates, angular speed in plate speed units (a speed of 1 is a full radian per time unit at
/// the equator of the pole).
const RATE_RANGE: (f64, f64) = (0.3, 1.0);
/// Relative speed at which a boundary's convergence or divergence saturates.
const SPEED_SATURATION: f64 = 0.8;
/// Seeded orders tried when choosing the continental plates.
const SELECTION_TRIALS: usize = 32;
/// Passes of boundary attribute smoothing along the boundary.
const BOUNDARY_SMOOTHING_PASSES: u32 = 4;

/// Kernel widths and offsets at 600 km in metres.
const W_COLLISION_M: f64 = 80_000.0;
const W_MARGIN_M: f64 = 120_000.0;
const W_RIDGE_M: f64 = 180_000.0;
const W_TRENCH_M: f64 = 35_000.0;
const D_OCEAN_ARC_M: f64 = 45_000.0;
const W_OCEAN_ARC_M: f64 = 28_000.0;
const D_CONTINENT_ARC_M: f64 = 40_000.0;
const W_CONTINENT_ARC_M: f64 = 45_000.0;
const W_RIFT_M: f64 = 30_000.0;
const D_SHOULDER_M: f64 = 45_000.0;
const W_SHOULDER_M: f64 = 25_000.0;
const W_TRANSFORM_M: f64 = 25_000.0;
const W_HOTSPOT_M: f64 = 45_000.0;
/// Share of a continental rift's depression that is recent, applied after the erosion.
const RECENT_RIFT_SHARE: f64 = 0.3;
/// Fine roughness of the initial surface: base frequency per cell of the face edge (about four
/// cells per wavelength) and amplitude as a share of `relief_m`.
const FINE_NOISE_FREQUENCY_PER_CELL: f64 = 0.16;
const FINE_NOISE_RELIEF: f64 = 0.015;
/// Farthest any boundary kernel reaches.
const MAX_REACH_M: f64 = 200_000.0;

/// Uplift rates as shares of the reference rate (the rate that alone would raise `relief_m` over
/// the erosion time).
const U_INTERIOR: f64 = 0.06;
const U_COLLISION: f64 = 1.0;
const U_CONTINENT_ARC: f64 = 0.8;
const U_OCEAN_ARC: f64 = 0.6;
const U_SHOULDER: f64 = 0.2;
const U_TRANSFORM: f64 = 0.2;
const U_HOTSPOT: f64 = 0.7;

/// Boundary classes for the viewer.
pub(crate) const BOUNDARY_NONE: u8 = 0;
pub(crate) const BOUNDARY_CONVERGENT: u8 = 1;
pub(crate) const BOUNDARY_DIVERGENT: u8 = 2;
pub(crate) const BOUNDARY_TRANSFORM: u8 = 3;

/// The plate partition and the plates' properties.
pub(crate) struct Plates {
    /// Plate id per vertex.
    pub(crate) plate: Vec<u8>,
    pub(crate) continental: Vec<bool>,
    pub(crate) pole: Vec<DVec3>,
    pub(crate) rate: Vec<f64>,
    /// Decides which oceanic plate subducts under which (the denser one sinks).
    pub(crate) density: Vec<f64>,
    /// Share of the surface on each plate.
    pub(crate) area_share: Vec<f64>,
}

impl Plates {
    pub(crate) fn count(&self) -> usize {
        self.continental.len()
    }

    /// Share of the surface on continental plates.
    pub(crate) fn continental_share(&self) -> f64 {
        self.area_share
            .iter()
            .zip(&self.continental)
            .filter(|(_, c)| **c)
            .map(|(a, _)| a)
            .sum()
    }

    fn velocity(&self, p: usize, d: DVec3) -> DVec3 {
        self.rate[p] * self.pole[p].cross(d)
    }
}

/// The tectonic stage for the viewer: the plates, the uplift and the boundary classes.
pub(crate) struct Tectonics {
    pub(crate) plates: Plates,
    /// Uplift rate as a share of the reference rate.
    pub(crate) uplift: Vec<f64>,
    /// Boundary class of boundary vertices (`BOUNDARY_*`).
    pub(crate) boundary: Vec<u8>,
}

/// A small seeded generator: iterated splitmix64.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = splitmix64(self.0);
        self.0
    }

    /// Uniform in [0, 1).
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    /// A uniformly distributed unit vector (rejection from the cube).
    fn direction(&mut self) -> DVec3 {
        loop {
            let v = DVec3::new(
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
            );
            let l2 = v.length_squared();
            if l2 > 0.01 && l2 <= 1.0 {
                return v / l2.sqrt();
            }
        }
    }
}

#[inline(always)]
fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `(1 - x^2)^2` inside `|x| < 1`, zero outside: a smooth compact kernel without transcendentals.
#[inline(always)]
pub(crate) fn bump(x: f64) -> f64 {
    let s = 1.0 - x * x;
    if s > 0.0 { s * s } else { 0.0 }
}

/// fBm of OpenSimplex2S at four directions, normalised by the amplitude sum (about -1 to 1).
pub(crate) fn fbm4(seed: i32, dirs: &[DVec3; LANES], frequency: f64, octaves: u32) -> [f64; LANES] {
    let mut sum = [0.0f64; LANES];
    let mut amplitude = 1.0;
    let mut f = frequency;
    let mut norm = 0.0;
    for octave in 0..octaves {
        let v = open_simplex_2s_3d(
            seed.wrapping_add(octave as i32),
            dirs.map(|d| d.x * f),
            dirs.map(|d| d.y * f),
            dirs.map(|d| d.z * f),
        );
        for (acc, value) in sum.iter_mut().zip(v) {
            *acc += amplitude * f64::from(value);
        }
        norm += amplitude;
        amplitude *= 0.5;
        f *= 2.0;
    }
    sum.map(|s| s / norm)
}

/// Calls `f(index, lanes)` for each group of four vertices of `start..start + len` (the last group
/// padded with its final vertex), so lane wise noise runs over a chunk.
pub(crate) fn for_lanes(
    dirs: &[DVec3],
    start: usize,
    len: usize,
    mut f: impl FnMut(usize, &[DVec3; LANES]),
) {
    let mut k = 0;
    while k < len {
        let lanes: [DVec3; LANES] = std::array::from_fn(|l| dirs[start + (k + l).min(len - 1)]);
        f(k, &lanes);
        k += LANES;
    }
}

pub(crate) fn build(
    graph: &SphereGraph,
    seed: u64,
    params: &PlanetParams,
    threads: usize,
) -> Tectonics {
    let plates = assign_plates(graph, seed, params, threads);
    let fields = crust_and_uplift(graph, &plates, seed, params, threads);
    Tectonics {
        plates,
        uplift: fields.uplift,
        boundary: fields.boundary,
    }
}

pub(crate) fn assign_plates(
    graph: &SphereGraph,
    seed: u64,
    params: &PlanetParams,
    threads: usize,
) -> Plates {
    let count = params.atlas.plate_count.clamp(1, 255) as usize;
    let mut rng = Rng(derive_seed64(seed, STREAM_PLATE_SEEDS));

    // A random rotation, so the Fibonacci lattice's poles are not the planet's.
    let rotation = loop {
        let q = DVec3::new(
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        );
        let w = rng.range(-1.0, 1.0);
        let l2 = q.length_squared() + w * w;
        if l2 > 0.01 && l2 <= 1.0 {
            break DQuat::from_xyzw(q.x, q.y, q.z, w).normalize();
        }
    };
    let spacing = (4.0 * std::f64::consts::PI / count as f64).sqrt();
    let mut seeds = Vec::with_capacity(count);
    let (mut c, mut s) = (1.0f64, 0.0f64);
    for k in 0..count {
        let y = 1.0 - (2.0 * k as f64 + 1.0) / count as f64;
        let r = (1.0 - y * y).max(0.0).sqrt();
        let p = rotation * DVec3::new(r * c, y, r * s);
        let jitter = rng.direction();
        let tangent = jitter - p * p.dot(jitter);
        seeds.push((p + tangent * (SEED_JITTER * spacing)).normalize());
        (c, s) = (
            c * GOLDEN_COS - s * GOLDEN_SIN,
            c * GOLDEN_SIN + s * GOLDEN_COS,
        );
    }
    let weights: Vec<f64> = (0..count).map(|_| rng.range(0.0, PLATE_WEIGHT)).collect();
    let pole: Vec<DVec3> = (0..count).map(|_| rng.direction()).collect();
    let rate: Vec<f64> = (0..count)
        .map(|_| {
            let r = rng.range(RATE_RANGE.0, RATE_RANGE.1);
            if rng.next_u64() & 1 == 0 { r } else { -r }
        })
        .collect();
    let density: Vec<f64> = (0..count).map(|_| rng.unit()).collect();

    let warp_seed = derive_seed(seed, STREAM_PLATE_WARP);
    let mut plate = vec![0u8; graph.len()];
    par_chunks(threads, &mut plate, LANES, |start, out| {
        for_lanes(&graph.dirs, start, out.len(), |k, lanes| {
            let wx = fbm4(warp_seed, lanes, WARP_FREQUENCY, 2);
            let wy = fbm4(warp_seed.wrapping_add(16), lanes, WARP_FREQUENCY, 2);
            let wz = fbm4(warp_seed.wrapping_add(32), lanes, WARP_FREQUENCY, 2);
            for l in 0..LANES {
                if k + l >= out.len() {
                    break;
                }
                let d = lanes[l] + WARP_AMPLITUDE * DVec3::new(wx[l], wy[l], wz[l]);
                let mut best = 0usize;
                let mut best_score = f64::MIN;
                for (p, (sd, w)) in seeds.iter().zip(&weights).enumerate() {
                    let score = d.dot(*sd) / d.length() + w;
                    if score > best_score {
                        best_score = score;
                        best = p;
                    }
                }
                out[k + l] = best as u8;
            }
        });
    });

    let sphere: f64 = graph.area_m2.iter().sum();
    let mut area_share = vec![0.0f64; count];
    for (v, &p) in plate.iter().enumerate() {
        area_share[usize::from(p)] += graph.area_m2[v];
    }
    for a in &mut area_share {
        *a /= sphere;
    }

    let mut adjacent = vec![false; count * count];
    for v in 0..graph.len() {
        let p = usize::from(plate[v]);
        for &u in graph.neighbours_of(v).0 {
            let q = usize::from(plate[u as usize]);
            adjacent[p * count + q] = true;
        }
    }

    // Continental plates in a seeded order, each taken when it brings the continental share
    // closer to the land share; a first pass takes only plates that touch no continental plate
    // yet, a second any plate. Of `SELECTION_TRIALS` orders the pipeline keeps the one with the
    // most separate continental groups (up to three, so the land splits into continents), then one
    // with a collision between continents, then the share closest to the target.
    let target = 1.0 - params.atlas.ocean_fraction;
    let mut best: Option<((usize, bool, u64), Vec<bool>)> = None;
    for _ in 0..SELECTION_TRIALS {
        let mut order: Vec<usize> = (0..count).collect();
        for k in (1..count).rev() {
            let j = (rng.next_u64() % (k as u64 + 1)) as usize;
            order.swap(k, j);
        }
        let mut continental = vec![false; count];
        let mut share = 0.0;
        for isolated_only in [true, false] {
            for &p in &order {
                if continental[p] {
                    continue;
                }
                let touches =
                    (0..count).any(|q| q != p && continental[q] && adjacent[p * count + q]);
                if isolated_only && touches {
                    continue;
                }
                if (share + area_share[p] - target).abs() < (share - target).abs() {
                    continental[p] = true;
                    share += area_share[p];
                }
            }
        }
        let (groups, collision) = continental_groups(&continental, &adjacent);
        // The share error as a key whose larger values are better (exact integer order).
        let closeness = u64::MAX - ((share - target).abs() * 1.0e12) as u64;
        let key = (groups.min(3), collision, closeness);
        if best.as_ref().is_none_or(|(k, _)| key > *k) {
            best = Some((key, continental));
        }
    }
    let continental = best.map(|(_, c)| c).unwrap_or_else(|| vec![false; count]);

    Plates {
        plate,
        continental,
        pole,
        rate,
        density,
        area_share,
    }
}

/// Connected groups of continental plates under the plate adjacency, and whether any two
/// continental plates touch.
fn continental_groups(continental: &[bool], adjacent: &[bool]) -> (usize, bool) {
    let count = continental.len();
    let mut group = vec![usize::MAX; count];
    let mut groups = 0;
    let mut collision = false;
    for p in 0..count {
        if !continental[p] || group[p] != usize::MAX {
            continue;
        }
        let mut work = vec![p];
        group[p] = groups;
        while let Some(x) = work.pop() {
            for q in 0..count {
                if q != x && continental[q] && adjacent[x * count + q] {
                    collision = true;
                    if group[q] == usize::MAX {
                        group[q] = groups;
                        work.push(q);
                    }
                }
            }
        }
        groups += 1;
    }
    (groups, collision)
}

/// Per boundary vertex: the neighbouring plate and the convergent, divergent and shear shares.
struct Boundary {
    other: Vec<u8>,
    convergence: Vec<f64>,
    divergence: Vec<f64>,
    shear: Vec<f64>,
}

const NO_PLATE: u8 = u8::MAX;

fn classify_boundaries(graph: &SphereGraph, plates: &Plates, threads: usize) -> Boundary {
    let count = graph.len();
    let mut raw = vec![(NO_PLATE, 0.0f64, 0.0f64); count];
    par_chunks(threads, &mut raw, 1, |start, out| {
        for (o, slot) in out.iter_mut().enumerate() {
            let v = start + o;
            let p = plates.plate[v];
            let (nbrs, _) = graph.neighbours_of(v);
            let Some(&q_vertex) = nbrs.iter().find(|&&u| plates.plate[u as usize] != p) else {
                continue;
            };
            let q = plates.plate[q_vertex as usize];
            let d = graph.dirs[v];
            let mut normal = DVec3::ZERO;
            for &u in nbrs {
                let pu = plates.plate[u as usize];
                let towards = graph.dirs[u as usize] - d;
                if pu == q {
                    normal += towards;
                } else if pu == p {
                    normal -= towards;
                }
            }
            normal -= d * d.dot(normal);
            let normal = normal.normalize_or_zero();
            let relative = plates.velocity(usize::from(q), d) - plates.velocity(usize::from(p), d);
            let along = relative.dot(normal);
            let tangential = (relative - normal * along).length();
            *slot = (q, -along / SPEED_SATURATION, tangential / SPEED_SATURATION);
        }
    });
    let other: Vec<u8> = raw.iter().map(|r| r.0).collect();
    let mut normal: Vec<f64> = raw.iter().map(|r| r.1).collect();
    let mut shear: Vec<f64> = raw.iter().map(|r| r.2).collect();

    // Smooth along the boundary between the same pair of plates, so the eight neighbour
    // quantisation of the normal does not stripe the belts.
    let pair = |v: usize| (plates.plate[v], other[v]);
    for _ in 0..BOUNDARY_SMOOTHING_PASSES {
        let mut next = vec![(0.0f64, 0.0f64); count];
        par_chunks(threads, &mut next, 1, |start, out| {
            for (o, slot) in out.iter_mut().enumerate() {
                let v = start + o;
                if other[v] == NO_PLATE {
                    continue;
                }
                let (mut a, mut b, mut c) = (normal[v], shear[v], 1.0);
                let (nbrs, _) = graph.neighbours_of(v);
                for &u in nbrs {
                    let u = u as usize;
                    if other[u] != NO_PLATE && pair(u) == pair(v) {
                        a += normal[u];
                        b += shear[u];
                        c += 1.0;
                    }
                }
                *slot = (a / c, b / c);
            }
        });
        for (v, (a, b)) in next.into_iter().enumerate() {
            if other[v] != NO_PLATE {
                normal[v] = a;
                shear[v] = b;
            }
        }
    }
    // Weak relative motion leaves a passive margin: belts and rifts need a clear convergence or
    // divergence.
    Boundary {
        convergence: normal.iter().map(|&c| smoothstep(0.15, 0.9, c)).collect(),
        divergence: normal.iter().map(|&c| smoothstep(0.15, 0.9, -c)).collect(),
        shear: shear.iter().map(|&s| smoothstep(0.15, 0.9, s)).collect(),
        other,
    }
}

/// The crust, uplift and hardness per vertex.
pub(crate) struct CrustFields {
    /// Initial elevation in metres, before the provisional sea level shift.
    pub(crate) crust_m: Vec<f64>,
    /// Uplift rate of land as a share of the reference rate.
    pub(crate) uplift: Vec<f64>,
    /// Uplift rate under the sea: the boundary and hotspot terms without the slow rise of the
    /// continental interiors, so submerged shelves and inland seas do not emerge as closed basins.
    pub(crate) sea_uplift: Vec<f64>,
    /// Recent subsidence of continental rifts in metres, applied after the erosion solve (the
    /// sediment has not filled it yet), so rift valleys hold lakes.
    pub(crate) subsidence_m: Vec<f64>,
    /// Rock hardness, 0 to 1.
    pub(crate) hardness: Vec<f64>,
    /// Boundary class of boundary vertices (`BOUNDARY_*`).
    pub(crate) boundary: Vec<u8>,
    /// Boundary class (`BOUNDARY_*`) of every vertex's nearest boundary vertex on its own plate,
    /// `BOUNDARY_NONE` beyond the reach (D67).
    pub(crate) nearest_class: Vec<u8>,
    /// Distance along the plate to the nearest boundary vertex in metres, `reach_m` beyond it.
    pub(crate) boundary_distance_m: Vec<f32>,
    /// The farthest any boundary kernel reaches, metres.
    pub(crate) reach_m: f64,
    /// Unit directions of the hotspots, in seed order.
    pub(crate) hotspots: Vec<DVec3>,
}

pub(crate) fn crust_and_uplift(
    graph: &SphereGraph,
    plates: &Plates,
    seed: u64,
    params: &PlanetParams,
    threads: usize,
) -> CrustFields {
    let atlas = &params.atlas;
    let scale = graph.radius_m / REFERENCE_RADIUS_M;
    let boundary = classify_boundaries(graph, plates, threads);
    let sources: Vec<u32> = (0..graph.len())
        .filter(|&v| boundary.other[v] != NO_PLATE)
        .map(|v| v as u32)
        .collect();
    let (dist, nearest) = distances_from(graph, &sources, MAX_REACH_M * scale, |a, b| {
        plates.plate[a] == plates.plate[b]
    });

    let mut rng = Rng(derive_seed64(seed, STREAM_HOTSPOTS));
    let hotspots: Vec<DVec3> = (0..2 + rng.next_u64() % 2)
        .map(|_| rng.direction())
        .collect();

    let crust_seed = derive_seed(seed, STREAM_CRUST);
    let uplift_seed = derive_seed(seed, STREAM_UPLIFT);
    let hardness_seed = derive_seed(seed, STREAM_HARDNESS);
    let relief = atlas.relief_m;
    let depth = atlas.ocean_depth_m;
    let continent_base = 0.1 * relief;

    // Roughness at two to eight cells on the initial surface, so the first networks branch on
    // gentle slopes instead of following the grid (added after the smoothing below).
    let fine_frequency = FINE_NOISE_FREQUENCY_PER_CELL * f64::from(graph.cells);
    let fine_m = FINE_NOISE_RELIEF * relief;
    let mut fields = vec![
        (
            0.0f64,
            0.0f64,
            0.0f64,
            BOUNDARY_NONE,
            0.0f64,
            0.0f64,
            0.0f64,
            BOUNDARY_NONE,
        );
        graph.len()
    ];
    par_chunks(threads, &mut fields, LANES, |start, out| {
        for_lanes(&graph.dirs, start, out.len(), |k, lanes| {
            let crust_noise = fbm4(crust_seed, lanes, 3.0, 5);
            let strike_noise = fbm4(uplift_seed, lanes, 2.5, 3);
            let interior_noise = fbm4(uplift_seed.wrapping_add(16), lanes, 2.0, 3);
            let margin_noise = fbm4(crust_seed.wrapping_add(16), lanes, 5.0, 3);
            let hard_noise = fbm4(hardness_seed, lanes, 6.0, 3);
            let fine_noise = fbm4(crust_seed.wrapping_add(32), lanes, fine_frequency, 3);
            for l in 0..LANES {
                if k + l >= out.len() {
                    break;
                }
                let v = start + k + l;
                let d = lanes[l];
                let p = usize::from(plates.plate[v]);
                let continental = plates.continental[p];
                let mut crust = if continental { continent_base } else { -depth };
                crust += if continental {
                    (0.15 * relief + 0.1 * depth) * crust_noise[l]
                } else {
                    0.15 * depth * crust_noise[l]
                };
                let strike = (0.6 + 0.8 * (0.5 + 0.5 * strike_noise[l])).max(0.0);
                // Interiors rise slowly, faster on highlands, barely in the basins.
                let interior = if continental {
                    let highland = smoothstep(0.35, 0.75, 0.5 + 0.5 * interior_noise[l]);
                    U_INTERIOR * (0.3 + 2.5 * highland)
                } else {
                    0.0
                };
                let mut subsidence = 0.0;
                let mut uplift = interior;
                let mut kind = BOUNDARY_NONE;
                let mut nearest_kind = BOUNDARY_NONE;
                let src = nearest[v];
                if src != NONE {
                    let s = src as usize;
                    let q = usize::from(boundary.other[s]);
                    let other_continental = plates.continental[q];
                    let dm = dist[v];
                    let conv = boundary.convergence[s] * strike;
                    let div = boundary.divergence[s];
                    let shear = boundary.shear[s];
                    let w = |m: f64| m * scale;
                    if continental != other_continental {
                        let width = w(W_MARGIN_M) * (0.35 + 1.3 * (0.5 + 0.5 * margin_noise[l]));
                        let ramp = smoothstep(0.0, width.max(1.0), dm);
                        let edge = if continental {
                            -0.35 * depth
                        } else {
                            -0.55 * depth
                        };
                        let base = if continental { continent_base } else { -depth };
                        crust += (edge - base) * (1.0 - ramp);
                    }
                    match (continental, other_continental) {
                        (true, true) => {
                            uplift += U_COLLISION * conv * bump(dm / w(W_COLLISION_M));
                            // A rift valley, or a young narrow sea where two continents
                            // part or slide past each other.
                            let split = div.max(shear * (1.0 - conv));
                            let rift = (0.25 * relief + continent_base + 0.3 * depth)
                                * split
                                * bump(dm / w(W_RIFT_M));
                            crust -= rift;
                            subsidence = RECENT_RIFT_SHARE * rift;
                            uplift +=
                                U_SHOULDER * div * bump((dm - w(D_SHOULDER_M)) / w(W_SHOULDER_M));
                        }
                        (true, false) => {
                            uplift += U_CONTINENT_ARC
                                * conv
                                * bump((dm - w(D_CONTINENT_ARC_M)) / w(W_CONTINENT_ARC_M));
                        }
                        (false, true) => {
                            crust -= 0.6 * depth * conv * bump(dm / w(W_TRENCH_M));
                            crust += 0.4 * depth * div * bump(dm / w(W_RIDGE_M));
                        }
                        (false, false) => {
                            if plates.density[p] < plates.density[q] {
                                let x = (dm - w(D_OCEAN_ARC_M)) / w(W_OCEAN_ARC_M);
                                uplift += U_OCEAN_ARC * conv * bump(x);
                                crust += 0.75 * depth * conv * bump(x / 1.6);
                            } else {
                                crust -= 0.6 * depth * conv * bump(dm / w(W_TRENCH_M));
                            }
                            crust += 0.4 * depth * div * bump(dm / w(W_RIDGE_M));
                        }
                    }
                    if continental {
                        uplift += U_TRANSFORM * shear * bump(dm / w(W_TRANSFORM_M));
                    }
                    let c = boundary.convergence[s];
                    nearest_kind = if c >= div && c >= 0.5 * shear && c > 0.05 {
                        BOUNDARY_CONVERGENT
                    } else if div >= 0.5 * shear && div > 0.05 {
                        BOUNDARY_DIVERGENT
                    } else {
                        BOUNDARY_TRANSFORM
                    };
                    if s == v {
                        kind = nearest_kind;
                    }
                }
                for h in &hotspots {
                    let dm = (d - *h).length() * graph.radius_m;
                    uplift += U_HOTSPOT * bump(dm / (W_HOTSPOT_M * scale));
                    if !continental {
                        crust += 0.8 * depth * bump(dm / (1.5 * W_HOTSPOT_M * scale));
                    }
                }
                let hardness = (0.45
                    + if continental { 0.12 } else { -0.08 }
                    + 0.25 * (uplift / 0.6).min(1.0)
                    + 0.3 * hard_noise[l])
                    .clamp(0.0, 1.0);
                out[k + l] = (
                    crust,
                    uplift,
                    hardness,
                    kind,
                    fine_noise[l] * fine_m,
                    interior,
                    subsidence,
                    nearest_kind,
                );
            }
        });
    });
    let mut crust: Vec<f64> = fields.iter().map(|f| f.0).collect();
    let mut uplift: Vec<f64> = fields.iter().map(|f| f.1).collect();
    let hardness: Vec<f64> = fields.iter().map(|f| f.2).collect();
    let boundary: Vec<u8> = fields.iter().map(|f| f.3).collect();
    let nearest_class: Vec<u8> = fields.iter().map(|f| f.7).collect();
    let reach_m = MAX_REACH_M * scale;
    let boundary_distance_m: Vec<f32> = dist
        .iter()
        .map(|&d| if d.is_finite() { d.min(reach_m) } else { reach_m } as f32)
        .collect();
    let mut interior: Vec<f64> = fields.iter().map(|f| f.5).collect();
    let mut subsidence_m: Vec<f64> = fields.iter().map(|f| f.6).collect();
    // The nearest boundary switches along lines inside a plate; smoothing hides them. The passes
    // grow with the cells up to the design default's, so finer grids stay affordable.
    let passes = (graph.cells / 128).clamp(1, 4);
    graph.smooth(&mut crust, 3 * passes, 0.5, None, threads);
    graph.smooth(&mut uplift, 2 * passes, 0.5, None, threads);
    graph.smooth(&mut interior, 2 * passes, 0.5, None, threads);
    graph.smooth(&mut subsidence_m, 3 * passes, 0.5, None, threads);
    for (c, f) in crust.iter_mut().zip(&fields) {
        *c += f.4;
    }
    let sea_uplift = uplift
        .iter()
        .zip(&interior)
        .map(|(u, i)| (u - i).max(0.0))
        .collect();
    CrustFields {
        crust_m: crust,
        uplift,
        sea_uplift,
        subsidence_m,
        hardness,
        boundary,
        nearest_class,
        boundary_distance_m,
        reach_m,
        hotspots,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vx_core::AtlasParams;

    fn params(cells: u32, plate_count: u32, ocean_fraction: f64) -> PlanetParams {
        PlanetParams {
            atlas: AtlasParams {
                cells_per_face: cells,
                plate_count,
                ocean_fraction,
                ..AtlasParams::default()
            },
            ..PlanetParams::default()
        }
    }

    #[test]
    fn plates_partition_the_sphere_with_the_continental_share() {
        let p = params(128, 12, 0.62);
        let graph = SphereGraph::new(128, p.radius_m(), 1, 4);
        let plates = assign_plates(&graph, 1, &p, 4);
        assert_eq!(plates.plate.len(), graph.len());
        let mut seen = vec![0usize; plates.count()];
        for &id in &plates.plate {
            assert!(usize::from(id) < plates.count());
            seen[usize::from(id)] += 1;
        }
        assert!(
            seen.iter().all(|&c| c > 0),
            "every plate holds vertices: {seen:?}"
        );
        let total: f64 = plates.area_share.iter().sum();
        assert!((total - 1.0).abs() < 1e-9);
        let share = plates.continental_share();
        println!(
            "continental share {share:.3}, plates {:?}",
            plates.area_share
        );
        assert!((share - 0.38).abs() < 0.1, "{share}");
        for (seed, plate_count, ocean) in [(2, 4, 0.62), (3, 64, 0.62), (4, 12, 0.0), (5, 12, 0.95)]
        {
            let p = params(64, plate_count, ocean);
            let graph = SphereGraph::new(64, p.radius_m(), seed, 2);
            let plates = assign_plates(&graph, seed, &p, 2);
            let share = plates.continental_share();
            assert!(
                (share - (1.0 - ocean)).abs() < 0.2,
                "{plate_count} plates at ocean {ocean}: {share}"
            );
        }
    }

    #[test]
    fn tectonics_raise_belts_at_convergent_boundaries() {
        let p = params(64, 12, 0.62);
        let graph = SphereGraph::new(64, p.radius_m(), 1, 3);
        let plates = assign_plates(&graph, 1, &p, 3);
        let f = crust_and_uplift(&graph, &plates, 1, &p, 3);
        let count = |kind: u8| f.boundary.iter().filter(|&&k| k == kind).count();
        let (conv, div) = (count(BOUNDARY_CONVERGENT), count(BOUNDARY_DIVERGENT));
        assert!(conv > 0 && div > 0, "{conv} convergent, {div} divergent");
        let max_uplift = f.uplift.iter().copied().fold(0.0, f64::max);
        assert!(max_uplift > 0.3, "{max_uplift}");
        assert!(f.crust_m.iter().all(|c| c.is_finite()));
        assert!(f.hardness.iter().all(|h| (0.0..=1.0).contains(h)));
        for (u, s) in f.uplift.iter().zip(&f.sea_uplift) {
            assert!(*s >= 0.0 && *s <= *u + 1e-12);
        }
    }
}
