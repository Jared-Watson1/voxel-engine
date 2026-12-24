//! Temperature, moisture and coast distance of the atlas (D31), computed from the elevation (and
//! the lakes and rivers) on the unique vertices of the cube sphere grid, so values agree across
//! faces. Owned by M3 workstream A2.
//!
//! Every loop runs in vertex index order or in a fixed sort order, nothing depends on a thread
//! count, and no transcendental function is called (D13): the latitude is `dir.y`, the winds
//! need only tangent vectors, and the e-folding losses use [`exp_neg`].
//!
//! The pipeline calls [`Climate::compute`] with the final land surface; the stages are also
//! available one at a time on a [`ClimateGrid`] (which holds the vertex identity, built once).

use std::f64::consts::{FRAC_PI_2, PI};

use glam::DVec3;
use vx_core::PlanetParams;

use crate::cubemap::{CubeFace, gnomonic_from_grid, node_direction_from, node_grid_coordinate};
use crate::seed::derive_seed;
use crate::simplex::{LANES, open_simplex_2s_3d};

use super::pyramid::{FaceGrids, NodeIdentity, nearest_node_of};
use super::{River, grid_u, locate};

/// Seed stream of the temperature noise.
const STREAM_CLIMATE: u64 = 0x38;
/// Amplitude of the seeded temperature noise, degrees Celsius, so biome borders wander.
const TEMPERATURE_NOISE_C: f64 = 2.0;
/// Frequency (cycles per unit direction) and weight of the two temperature noise octaves.
const TEMPERATURE_NOISE_OCTAVES: [(f64, f64); 2] = [(6.0, 0.65), (15.0, 0.35)];

/// Winds blow towards the west (easterlies) under this absolute sine of the latitude (30
/// degrees) and from `WESTERLY_LIMIT_SIN_LAT` up, and towards the east (westerlies) between.
const EASTERLY_LIMIT_SIN_LAT: f64 = 0.5;
/// Sine of 60 degrees.
const WESTERLY_LIMIT_SIN_LAT: f64 = 0.866_025_403_784_438_6;
/// Meridional part of the prevailing wind over its zonal part: the trades and the polar easterlies
/// blow towards the equator and the westerlies towards the poles, so the air parts at 30 degrees
/// (the dry subtropics) and meets at 60, as in the three cell circulation.
const MERIDIONAL_WIND: f64 = 0.3;
/// Amplitude of the slow turning of the wind over its zonal part and its frequency on the unit
/// sphere (a wavelength of about 1,200 km at 600 km), so moisture never runs along a parallel for
/// a whole continent.
const WIND_WANDER: f64 = 0.45;
const WIND_WANDER_FREQUENCY: f64 = 3.0;
/// How far the wander moves the belts' edges, in sines of the latitude (about 5 degrees at 30), so
/// no belt ends along a parallel.
const BELT_WANDER: f64 = 0.08;
/// Share of a node's air taken from the two points one cell to the left and right of the point
/// upwind: eddies mix the air across the wind, so the shadow of a single ridge node or the plume of
/// a lake widens and fades downwind instead of drawing a row of cells across the land (the hard
/// east to west bands of moisture seen before).
const CROSSWIND_SHARE: f64 = 0.5;
/// Metres of elevation gained along the wind over which the air loses a factor of e of its
/// moisture (the rain shadow).
const OROGRAPHIC_SCALE_M: f64 = 1000.0;
/// Share of the moisture the air drops while climbing that wets the slope itself.
const RAIN_SHARE: f32 = 0.5;
/// Moisture that a lake node and a river node add to the air.
const LAKE_SOURCE: f32 = 0.7;
/// Rivers moisten their surroundings a little: with ten thousand rivers every land node is near
/// one, so 0.5 left no deserts or grasslands at the defaults and 0.15 made a third of the land
/// desert.
const RIVER_SOURCE: f32 = 0.3;
/// Bound of the moisture sweeps and the change under which they stop. Where the wind parts between
/// two belts each takes air from the other, and a sweep resolves one round trip: about 130 sweeps
/// at the defaults, more with a longer `moisture_range_km`.
const MAX_SWEEPS: usize = 512;
const SWEEP_TOLERANCE: f32 = 1.0e-4;
/// Nodes a land node takes its air from: four around each of three points.
const TAPS: usize = 12;
/// Water level channel values under this are the no water marker.
const NO_WATER_BELOW: f32 = -1.0e30;
/// Edge lengths of the coast distance search are rounded to this fraction of the mean node
/// spacing.
const COAST_QUANTA_PER_SPACING: f64 = 16.0;

/// The three climate channels of a build, in the layout of [`FaceGrids`] (ghosts left at zero;
/// `finish` fills them).
#[derive(Debug, Clone)]
pub(crate) struct Climate {
    /// Annual mean degrees Celsius at the node's elevation.
    pub(crate) temperature: FaceGrids,
    /// 0 (dry) to 1 (saturated).
    pub(crate) moisture: FaceGrids,
    /// Metres to the nearest ocean node, 0 on the ocean.
    pub(crate) coast_distance: FaceGrids,
    /// Annual precipitation in metres (D51, D61).
    pub(crate) precipitation: FaceGrids,
}

impl Climate {
    /// All three channels from the final elevation, the lake levels and the rivers.
    pub(crate) fn compute(
        elevation: &FaceGrids,
        water_level: &FaceGrids,
        rivers: &[River],
        params: &PlanetParams,
        seed: u64,
    ) -> Self {
        let grid = ClimateGrid::new(elevation.cells).with_winds(seed);
        let (moisture, precipitation) =
            grid.moisture_and_precipitation(elevation, water_level, rivers, params);
        Self {
            temperature: grid.temperature(elevation, params, seed),
            moisture,
            coast_distance: grid.coast_distance(elevation, params),
            precipitation,
        }
    }
}

/// The unique vertices of a grid size and the directions of their nodes.
pub(crate) struct ClimateGrid {
    n: i32,
    ident: NodeIdentity,
    /// Seed of the winds' wander.
    wind_seed: i32,
    /// Gnomonic coordinate of grid line `i`.
    gnomonic: Vec<f64>,
}

impl ClimateGrid {
    pub(crate) fn new(cells: u32) -> Self {
        let n = cells as i32;
        Self {
            n,
            ident: NodeIdentity::new(cells),
            wind_seed: 0,
            gnomonic: (0..=n)
                .map(|i| gnomonic_from_grid(node_grid_coordinate(i, n)))
                .collect(),
        }
    }

    /// The grid with the winds of the planet of `seed`.
    pub(crate) fn with_winds(mut self, seed: u64) -> Self {
        self.wind_seed = derive_seed(seed, STREAM_CLIMATE) ^ 0x57_1D;
        self
    }

    /// The seeded wander of the winds at `d`, about -1 to 1.
    fn wander(&self, d: DVec3) -> f64 {
        let q = d * WIND_WANDER_FREQUENCY;
        f64::from(open_simplex_2s_3d(self.wind_seed, [q.x; 4], [q.y; 4], [q.z; 4])[0])
    }

    /// The direction the wind blows towards at `d`, a tangent about one long: zonal by the belt,
    /// with the belt's meridional part and the seeded wander.
    fn wind(&self, d: DVec3) -> DVec3 {
        let wander = self.wander(d);
        let sign = wind_sign(d.y + BELT_WANDER * wander);
        let e = east(d);
        // Up cross east is north.
        let n = d.cross(e);
        // The trades meet along a wandering line about the equator, not on it.
        let poleward = if d.y + BELT_WANDER * wander >= 0.0 {
            1.0
        } else {
            -1.0
        };
        e * sign + n * (MERIDIONAL_WIND * sign * poleward + WIND_WANDER * wander)
    }

    #[inline(always)]
    fn dir(&self, face: CubeFace, i: i32, j: i32) -> DVec3 {
        node_direction_from(face, self.gnomonic[i as usize], self.gnomonic[j as usize])
    }

    #[inline(always)]
    fn dir_of_slot(&self, slot: usize) -> DVec3 {
        let (face, i, j) = self.ident.decode(slot);
        self.dir(face, i, j)
    }

    #[inline(always)]
    fn dir_of_vertex(&self, vertex: usize) -> DVec3 {
        self.dir_of_slot(self.ident.rep[vertex] as usize)
    }

    /// One value per vertex from the representative slot of a channel.
    fn gather(&self, grid: &FaceGrids) -> Vec<f32> {
        debug_assert_eq!(grid.cells as i32, self.n);
        self.ident
            .rep
            .iter()
            .map(|&slot| grid.data[self.ident.data_index(slot as usize)])
            .collect()
    }

    /// A channel with the per vertex values on every slot of the vertex.
    fn scatter(&self, per_vertex: &[f32]) -> FaceGrids {
        let mut grid = FaceGrids::new(self.n as u32, 0.0);
        for slot in 0..self.ident.vertex.len() {
            grid.data[self.ident.data_index(slot)] = per_vertex[self.ident.vertex[slot] as usize];
        }
        grid
    }

    /// Annual mean temperature: the cos^2 latitude profile from `pole_temperature_c` to
    /// `equator_temperature_c`, less the lapse rate times the elevation above the sea level,
    /// plus seeded noise of about [`TEMPERATURE_NOISE_C`].
    pub(crate) fn temperature(
        &self,
        elevation: &FaceGrids,
        params: &PlanetParams,
        seed: u64,
    ) -> FaceGrids {
        let a = &params.atlas;
        let noise_seed = derive_seed(seed, STREAM_CLIMATE);
        let elev = self.gather(elevation);
        let count = elev.len();
        let mut out = vec![0.0f32; count];
        let mut v = 0;
        while v < count {
            let m = (count - v).min(LANES);
            let dirs: [DVec3; LANES] =
                std::array::from_fn(|l| self.dir_of_vertex(v + l.min(m - 1)));
            let noise = temperature_noise(noise_seed, &dirs);
            for l in 0..m {
                let y = dirs[l].y.clamp(-1.0, 1.0);
                let cos2 = 1.0 - y * y;
                let sea =
                    a.pole_temperature_c + (a.equator_temperature_c - a.pole_temperature_c) * cos2;
                let e = f64::from(elev[v + l]).max(0.0);
                out[v + l] = (sea - a.lapse_rate_c_per_km * e / 1000.0
                    + TEMPERATURE_NOISE_C * noise[l]) as f32;
            }
            v += LANES;
        }
        self.scatter(&out)
    }

    /// Moisture by upwind advection along the prevailing winds. Ocean nodes hold 1 and lake and
    /// river nodes feed the air; over land each node takes the moisture one cell step upwind
    /// (interpolated between the nodes around that point and the points beside it,
    /// [`CROSSWIND_SHARE`]; the winds are [`Self::wind`]'s), lost by a factor of e over
    /// `moisture_range_km` and by a factor of e per [`OROGRAPHIC_SCALE_M`] of elevation gained
    /// along the wind. Gauss-Seidel sweeps in the order of the wind (so one sweep carries a
    /// chain across a continent) repeat until the change is under [`SWEEP_TOLERANCE`] or
    /// [`MAX_SWEEPS`] sweeps have run.
    #[cfg(test)]
    pub(crate) fn moisture(
        &self,
        elevation: &FaceGrids,
        water_level: &FaceGrids,
        rivers: &[River],
        params: &PlanetParams,
    ) -> FaceGrids {
        self.scatter(&self.advect(elevation, Some(water_level), rivers, params).0)
    }

    /// The moisture channel and the annual precipitation in metres (D51, D61) from the same
    /// sweep: `precipitation_m (0.05 + 0.65 m^2 + 0.3 min(1, 3 d))` where `m` is the moisture
    /// and `d` the share of the air's water that the climb over the upwind node dropped, so a
    /// saturated flat coast receives 0.7 of `precipitation_m`, a windward slope up to the whole
    /// of it, an arid interior and a rain shadow a twentieth.
    pub(crate) fn moisture_and_precipitation(
        &self,
        elevation: &FaceGrids,
        water_level: &FaceGrids,
        rivers: &[River],
        params: &PlanetParams,
    ) -> (FaceGrids, FaceGrids) {
        let (m, d) = self.advect(elevation, Some(water_level), rivers, params);
        let p = precipitation_of(&m, &d, params.atlas.precipitation_m);
        (self.scatter(&m), self.scatter(&p))
    }

    /// Precipitation from the air's moisture over the ocean alone, with no lake or river
    /// sources: the proxy the erosion refreshes from its evolving surface.
    pub(crate) fn precipitation_without_sources(
        &self,
        elevation: &FaceGrids,
        params: &PlanetParams,
    ) -> FaceGrids {
        let (m, d) = self.advect(elevation, None, &[], params);
        self.scatter(&precipitation_of(&m, &d, params.atlas.precipitation_m))
    }

    /// Per vertex moisture and the dropped share (see [`Self::moisture_and_precipitation`]).
    fn advect(
        &self,
        elevation: &FaceGrids,
        water_level: Option<&FaceGrids>,
        rivers: &[River],
        params: &PlanetParams,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut air = self.air(elevation, params);
        air.sweep(self, water_level, rivers);
        air.result()
    }

    /// The air over `elevation` before any lake or river wets it: moist over the ocean, and for
    /// each land node where its air comes from and what it loses on the way.
    pub(crate) fn air(&self, elevation: &FaceGrids, params: &PlanetParams) -> Air {
        let n = self.n;
        let cells = n as u32;
        let radius_m = params.radius_m();
        let elev = self.gather(elevation);
        let count = elev.len();

        let mut vapour = vec![0.0f32; count];
        for v in 0..count {
            if elev[v] <= 0.0 {
                vapour[v] = 1.0;
            }
        }

        // Sweep order: easterly belts from the east to the west, westerly belts the other way,
        // each by longitude, so the upwind node of most nodes precedes them.
        let mut order: Vec<(u8, u32, u32)> = Vec::new();
        for (v, &height) in elev.iter().enumerate() {
            if height <= 0.0 {
                continue;
            }
            let d = self.dir_of_vertex(v);
            let westerly = wind_sign(d.y + BELT_WANDER * self.wander(d)) > 0.0;
            let q = (pseudo_longitude(d) * (1.0 / 4.0) * 16_777_216.0) as u32;
            let q = q.min(16_777_215);
            order.push((
                u8::from(westerly),
                if westerly { q } else { 16_777_215 - q },
                v as u32,
            ));
        }
        order.sort_unstable();

        let step_angle = FRAC_PI_2 / f64::from(cells);
        let range_m = params.atlas.moisture_range_km * 1000.0;
        let step_loss = exp_neg(step_angle * radius_m / range_m) as f32;
        let mut taps = Taps::with_capacity(order.len());
        for &(_, _, v) in &order {
            let v = v as usize;
            let d = self.dir_of_vertex(v);
            let wind = self.wind(d).normalize();
            let across = d.cross(wind);
            let mut tap = [0u32; TAPS];
            let mut weights = [0.0f64; TAPS];
            let mut up_elevation = 0.0f64;
            let sides = [
                (0.0, 1.0 - CROSSWIND_SHARE),
                (-1.0, 0.5 * CROSSWIND_SHARE),
                (1.0, 0.5 * CROSSWIND_SHARE),
            ];
            for (side, (offset, share)) in sides.into_iter().enumerate() {
                let upwind = (d + (across * offset - wind) * step_angle).normalize();
                let (face, x, y) = locate(upwind);
                let u = grid_u(x, cells);
                let w = grid_u(y, cells);
                let i0 = (u.floor() as i32).clamp(0, n - 1);
                let j0 = (w.floor() as i32).clamp(0, n - 1);
                let fu = (u - f64::from(i0)).clamp(0.0, 1.0);
                let fv = (w - f64::from(j0)).clamp(0.0, 1.0);
                let nodes = [(i0, j0), (i0 + 1, j0), (i0, j0 + 1), (i0 + 1, j0 + 1)];
                let bilinear = [
                    (1.0 - fu) * (1.0 - fv),
                    fu * (1.0 - fv),
                    (1.0 - fu) * fv,
                    fu * fv,
                ];
                for k in 0..4 {
                    let t = self.ident.vertex[self.ident.slot(face, nodes[k].0, nodes[k].1)];
                    let weight = share * bilinear[k];
                    tap[4 * side + k] = t;
                    weights[4 * side + k] = weight;
                    up_elevation += weight * f64::from(elev[t as usize].max(0.0));
                }
            }
            let lift = (f64::from(elev[v].max(0.0)) - up_elevation).max(0.0);
            taps.vertex.push(v as u32);
            taps.tap.push(tap);
            taps.weight.push(weights.map(|w| w as f32));
            taps.keep.push(exp_neg(lift / OROGRAPHIC_SCALE_M) as f32);
        }
        Air {
            taps,
            vapour,
            source: Vec::new(),
            step_loss,
        }
    }

    /// Distance in metres from each land node to the nearest ocean node (the elevation at or
    /// under 0), along the eight neighbour edges of the grid (a bucket queue over edge lengths
    /// rounded to 1/16 of the mean node spacing, so the result does not depend on the order of
    /// the queue). Ocean nodes hold 0; a planet without ocean holds half the circumference.
    pub(crate) fn coast_distance(&self, elevation: &FaceGrids, params: &PlanetParams) -> FaceGrids {
        let n = self.n;
        let radius_m = params.radius_m();
        let elev = self.gather(elevation);
        let count = elev.len();
        let side = (n + 1) as usize;
        let mean_spacing_m = FRAC_PI_2 * radius_m / f64::from(n);
        let quantum_m = mean_spacing_m / COAST_QUANTA_PER_SPACING;

        // Forward edge weights per slot: east, north, north east, north west.
        let mut weights = vec![[0u8; 4]; self.ident.vertex.len()];
        let quantise = |a: DVec3, b: DVec3| {
            ((a - b).length() * radius_m / quantum_m)
                .round()
                .clamp(1.0, 255.0) as u8
        };
        for face in 0..6u8 {
            let mut lower: Vec<DVec3> = (0..=n).map(|i| self.dir(face, i, 0)).collect();
            for j in 0..=n {
                let upper: Option<Vec<DVec3>> =
                    (j < n).then(|| (0..=n).map(|i| self.dir(face, i, j + 1)).collect());
                for i in 0..=n {
                    let iu = i as usize;
                    let mut w = [0u8; 4];
                    if i < n {
                        w[0] = quantise(lower[iu], lower[iu + 1]);
                    }
                    if let Some(up) = &upper {
                        w[1] = quantise(lower[iu], up[iu]);
                        if i < n {
                            w[2] = quantise(lower[iu], up[iu + 1]);
                        }
                        if i > 0 {
                            w[3] = quantise(lower[iu], up[iu - 1]);
                        }
                    }
                    weights[self.ident.slot(face, i, j)] = w;
                }
                if let Some(up) = upper {
                    lower = up;
                }
            }
        }

        let mut dist = vec![u32::MAX; count];
        let mut queue = BucketQueue::new();
        // Land nodes next to an ocean node start at the edge length to the nearest one.
        for slot in 0..self.ident.vertex.len() {
            let v = self.ident.vertex[slot] as usize;
            if elev[v] <= 0.0 {
                continue;
            }
            for_each_neighbour(side, n, &weights, slot, |t, w| {
                let u = self.ident.vertex[t] as usize;
                if elev[u] <= 0.0 && u32::from(w) < dist[v] {
                    dist[v] = u32::from(w);
                }
            });
        }
        for (v, &d) in dist.iter().enumerate() {
            if d != u32::MAX {
                queue.push(d, v as u32);
            }
        }
        while let Some((c, v)) = queue.pop() {
            if dist[v as usize] != c {
                continue;
            }
            let rep = self.ident.rep[v as usize] as usize;
            let mut relax = |slot: usize| {
                for_each_neighbour(side, n, &weights, slot, |t, w| {
                    let u = self.ident.vertex[t] as usize;
                    let next = c + u32::from(w);
                    if elev[u] > 0.0 && next < dist[u] {
                        dist[u] = next;
                        queue.push(next, u as u32);
                    }
                });
            };
            relax(rep);
            if self.ident.on_edge(rep) {
                for &(_, s) in self.ident.extra_slots(v) {
                    relax(s as usize);
                }
            }
        }

        let unreachable_m = PI * radius_m;
        let metres: Vec<f32> = (0..count)
            .map(|v| {
                if elev[v] <= 0.0 {
                    0.0
                } else if dist[v] == u32::MAX {
                    unreachable_m as f32
                } else {
                    (f64::from(dist[v]) * quantum_m).min(unreachable_m) as f32
                }
            })
            .collect();
        self.scatter(&metres)
    }
}

/// Annual precipitation in metres per vertex from the moisture and the dropped share.
fn precipitation_of(moisture: &[f32], dropped: &[f32], max_m: f64) -> Vec<f32> {
    moisture
        .iter()
        .zip(dropped)
        .map(|(&m, &d)| {
            let oro = (3.0 * d).min(1.0);
            (max_m * f64::from(0.05 + 0.65 * m * m + 0.3 * oro)) as f32
        })
        .collect()
}

/// The moisture of the air over the land and what carries it ([`ClimateGrid::air`]): one build
/// takes the climate twice, before the water balance of the lakes with the rivers alone and after
/// it with the lakes that stay (D56).
pub(crate) struct Air {
    taps: Taps,
    vapour: Vec<f32>,
    /// Moisture the lakes and rivers of the last sweep add, in sweep order.
    source: Vec<f32>,
    step_loss: f32,
}

impl Air {
    /// Sweeps to rest with the given lakes and rivers as sources, from where the last call left
    /// the air (the sweeps contract, so the start moves the result by the tolerance only).
    pub(crate) fn sweep(
        &mut self,
        grid: &ClimateGrid,
        water_level: Option<&FaceGrids>,
        rivers: &[River],
    ) {
        let count = self.vapour.len();
        let mut source = vec![0.0f32; count];
        if let Some(lakes) = water_level {
            for (s, level) in source.iter_mut().zip(grid.gather(lakes)) {
                if level > NO_WATER_BELOW {
                    *s = LAKE_SOURCE;
                }
            }
        }
        let cells = grid.n as u32;
        for river in rivers {
            for point in &river.points {
                let (face, x, y) = locate(point.dir);
                let (i, j) = nearest_node_of(cells, x, y);
                let v = grid.ident.vertex[grid.ident.slot(face, i, j)] as usize;
                source[v] = source[v].max(RIVER_SOURCE);
            }
        }
        self.source.clear();
        self.source
            .extend(self.taps.vertex.iter().map(|&v| source[v as usize]));
        // Only the land is swept, so the sources over the sea (its level is a water level too)
        // have no effect.
        let (taps, vapour) = (&self.taps, &mut self.vapour);
        for _ in 0..MAX_SWEEPS {
            let mut change = 0.0f32;
            for k in 0..taps.vertex.len() {
                let up = taps.upwind(k, vapour);
                let v = taps.vertex[k] as usize;
                let value = (up * self.step_loss * taps.keep[k]).max(self.source[k]);
                change = change.max((value - vapour[v]).abs());
                vapour[v] = value;
            }
            if change < SWEEP_TOLERANCE {
                break;
            }
        }
    }

    /// Per vertex moisture and the share of the air's water dropped on the climb.
    fn result(&self) -> (Vec<f32>, Vec<f32>) {
        let taps = &self.taps;
        let mut moisture = self.vapour.clone();
        let mut shares = vec![0.0f32; self.vapour.len()];
        for k in 0..taps.vertex.len() {
            let carried = taps.upwind(k, &self.vapour) * self.step_loss;
            let dropped = carried * (1.0 - taps.keep[k]);
            let v = taps.vertex[k] as usize;
            moisture[v] = (self.vapour[v] + RAIN_SHARE * dropped).clamp(0.0, 1.0);
            shares[v] = dropped;
        }
        (moisture, shares)
    }

    /// The moisture and the annual precipitation in metres of the last sweep.
    pub(crate) fn channels(
        &self,
        grid: &ClimateGrid,
        params: &PlanetParams,
    ) -> (FaceGrids, FaceGrids) {
        let (m, d) = self.result();
        let p = precipitation_of(&m, &d, params.atlas.precipitation_m);
        (grid.scatter(&m), grid.scatter(&p))
    }
}

/// The per land node data of the moisture sweeps, in sweep order.
struct Taps {
    vertex: Vec<u32>,
    tap: Vec<[u32; TAPS]>,
    weight: Vec<[f32; TAPS]>,
    /// Share of the moisture that stays in the air after the climb.
    keep: Vec<f32>,
}

impl Taps {
    fn with_capacity(n: usize) -> Self {
        Self {
            vertex: Vec::with_capacity(n),
            tap: Vec::with_capacity(n),
            weight: Vec::with_capacity(n),
            keep: Vec::with_capacity(n),
        }
    }

    #[inline(always)]
    fn upwind(&self, k: usize, vapour: &[f32]) -> f32 {
        self.tap[k]
            .iter()
            .zip(&self.weight[k])
            .fold(0.0, |sum, (&t, &w)| sum + w * vapour[t as usize])
    }
}

/// Neighbour offsets, whether the edge weight is the slot's own forward weight (else the
/// neighbour's), and which of the four.
const NEIGHBOURS: [(i32, i32, bool, usize); 8] = [
    (1, 0, true, 0),
    (0, 1, true, 1),
    (1, 1, true, 2),
    (-1, 1, true, 3),
    (-1, 0, false, 0),
    (0, -1, false, 1),
    (-1, -1, false, 2),
    (1, -1, false, 3),
];

/// Calls `f(neighbour slot, edge weight)` for the neighbours of an interior slot inside its face.
#[inline]
fn for_each_neighbour(
    side: usize,
    n: i32,
    weights: &[[u8; 4]],
    slot: usize,
    mut f: impl FnMut(usize, u8),
) {
    let per_face = side * side;
    let base = slot / per_face * per_face;
    let rem = slot - base;
    let (i, j) = ((rem % side) as i32, (rem / side) as i32);
    for &(di, dj, own, k) in &NEIGHBOURS {
        let (ti, tj) = (i + di, j + dj);
        if ti < 0 || tj < 0 || ti > n || tj > n {
            continue;
        }
        let t = base + tj as usize * side + ti as usize;
        f(t, if own { weights[slot][k] } else { weights[t][k] });
    }
}

/// Dial's bucket queue over integer distances with edge weights under 256.
struct BucketQueue {
    buckets: Vec<Vec<u32>>,
    current: u32,
    pending: usize,
}

impl BucketQueue {
    const SIZE: usize = 256;

    fn new() -> Self {
        Self {
            buckets: vec![Vec::new(); Self::SIZE],
            current: 0,
            pending: 0,
        }
    }

    fn push(&mut self, distance: u32, item: u32) {
        self.buckets[distance as usize % Self::SIZE].push(item);
        self.pending += 1;
    }

    /// The next item in nondecreasing distance order (last in first out within a distance).
    fn pop(&mut self) -> Option<(u32, u32)> {
        while self.pending > 0 {
            let b = self.current as usize % Self::SIZE;
            if let Some(item) = self.buckets[b].pop() {
                self.pending -= 1;
                return Some((self.current, item));
            }
            self.current += 1;
        }
        None
    }
}

/// `exp(-x)` for `x >= 0` from a short series on `x / 2^k` and `k` squarings: plain arithmetic
/// only, so every machine gives the same bits (D13). Relative error under 1e-9.
pub(crate) fn exp_neg(x: f64) -> f64 {
    if x.is_nan() || x <= 0.0 {
        return 1.0;
    }
    if x > 45.0 {
        return 0.0;
    }
    let mut t = x;
    let mut squarings = 0;
    while t > 0.0625 {
        t *= 0.5;
        squarings += 1;
    }
    let mut r = 1.0
        - t * (1.0
            - t * (0.5
                - t * (1.0 / 6.0 - t * (1.0 / 24.0 - t * (1.0 / 120.0 - t * (1.0 / 720.0))))));
    for _ in 0..squarings {
        r *= r;
    }
    r
}

/// The unit vector pointing east at `d` (towards -Z at longitude 0), or an arbitrary tangent at
/// the poles.
fn east(d: DVec3) -> DVec3 {
    let h2 = d.x * d.x + d.z * d.z;
    if h2 < 1e-18 {
        return DVec3::new(0.0, 0.0, -1.0);
    }
    let inv = 1.0 / h2.sqrt();
    DVec3::new(d.z * inv, 0.0, -d.x * inv)
}

/// +1 where the prevailing wind blows towards the east (westerlies, 30 to 60 degrees), -1 where
/// it blows towards the west (easterlies, the tropics and the polar cells).
fn wind_sign(sin_lat: f64) -> f64 {
    let a = sin_lat.abs();
    if (EASTERLY_LIMIT_SIN_LAT..WESTERLY_LIMIT_SIN_LAT).contains(&a) {
        1.0
    } else {
        -1.0
    }
}

/// A monotone stand in for the longitude, in 0 to 4 (a diamond angle: no `atan2`).
fn pseudo_longitude(d: DVec3) -> f64 {
    let (x, y) = (d.x, -d.z);
    let s = x.abs() + y.abs();
    if s < 1e-18 {
        return 0.0;
    }
    let r = y / s;
    if x < 0.0 {
        2.0 - r
    } else if y < 0.0 {
        4.0 + r
    } else {
        r
    }
}

fn temperature_noise(seed: i32, dirs: &[DVec3; LANES]) -> [f64; LANES] {
    let mut out = [0.0; LANES];
    for (octave, (frequency, weight)) in TEMPERATURE_NOISE_OCTAVES.into_iter().enumerate() {
        let v = open_simplex_2s_3d(
            seed + octave as i32,
            dirs.map(|d| d.x * frequency),
            dirs.map(|d| d.y * frequency),
            dirs.map(|d| d.z * frequency),
        );
        for l in 0..LANES {
            out[l] += weight * f64::from(v[l]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atlas::{PlanetAtlas, RiverPoint};
    use crate::seed::splitmix64;
    use vx_core::AtlasParams;

    fn params(cells: u32) -> PlanetParams {
        PlanetParams {
            atlas: AtlasParams {
                cells_per_face: cells,
                ..AtlasParams::default()
            },
            ..PlanetParams::default()
        }
    }

    /// A channel whose interior nodes hold `f` of the node direction.
    fn field(n: u32, f: impl Fn(DVec3) -> f32) -> FaceGrids {
        let grid = ClimateGrid::new(n);
        let mut g = FaceGrids::new(n, 0.0);
        for slot in 0..grid.ident.vertex.len() {
            g.data[grid.ident.data_index(slot)] = f(grid.dir_of_slot(slot));
        }
        g
    }

    fn at(g: &FaceGrids, d: DVec3) -> f32 {
        let (face, x, y) = locate(d);
        g.nearest(face, x, y)
    }

    #[test]
    fn exp_neg_matches_known_values() {
        for (x, e) in [
            (0.0, 1.0),
            (0.5, 0.606_530_659_712_633_4),
            (1.0, 0.367_879_441_171_442_33),
            (3.0, 0.049_787_068_367_863_944),
            (10.0, 4.539_992_976_248_485e-5),
            (30.0, 9.357_622_968_840_175e-14),
        ] {
            let got = exp_neg(x);
            assert!((got - e).abs() <= 1e-9 * e, "{x}: {got} vs {e}");
        }
        assert_eq!(exp_neg(100.0), 0.0);
        assert_eq!(exp_neg(-1.0), 1.0);
        let mut last = 1.0;
        for k in 1..400 {
            let v = exp_neg(f64::from(k) * 0.1);
            assert!(v < last);
            last = v;
        }
    }

    /// Moisture inland carries no ruler straight edges along a parallel: with a coast on one side
    /// of a rough continent, the curvature of the moisture across the wind stays within an order of
    /// that along it. Without
    /// the mixing and the turning of the wind each row kept its own coast's value.
    #[test]
    fn moisture_makes_no_bands_along_the_wind() {
        let n = 96;
        let p = params(n);
        let grid = ClimateGrid::new(n).with_winds(1);
        // Land over most of the +X face, its coast jagged from row to row.
        let land = field(n, |d| {
            let saw = |f: f64| 2.0 * (d.y * f - (d.y * f).floor()) - 1.0;
            let jag = 0.06 * saw(14.0) + 0.05 * saw(34.0);
            if d.x > 0.55 && d.z.abs() < 0.6 + jag {
                200.0
            } else {
                -500.0
            }
        });
        let none = field(n, |_| PlanetAtlas::NO_WATER);
        let m = grid.moisture(&land, &none, &[], &p);
        let (mut rows, mut cols) = (0.0f64, 0.0f64);
        for j in 34..62 {
            for i in 34..62 {
                let at = |i, j| f64::from(m.get(0, i, j));
                rows += (at(i, j + 1) - 2.0 * at(i, j) + at(i, j - 1)).abs();
                cols += (at(i + 1, j) - 2.0 * at(i, j) + at(i - 1, j)).abs();
            }
        }
        let ratio = rows.max(cols) / rows.min(cols).max(1e-9);
        println!("curvature along the wind {rows:.4}, across it {cols:.4}, ratio {ratio:.1}");
        // 5.5 with the mixing and the turning, 151 without.
        assert!(ratio < 12.0, "moisture bands: ratio {ratio}");
    }

    /// The wind turns at the belts' wandering edges and nowhere along a parallel: over most
    /// longitudes the meridional part keeps its sign across the equator itself.
    #[test]
    fn the_wind_does_not_flip_along_the_equator() {
        let grid = ClimateGrid::new(32).with_winds(1);
        let mut flips = 0;
        for k in 0..360 {
            // Around the square about the axis, 90 steps to a side.
            let t = f64::from(k % 90) / 45.0 - 1.0;
            let (x, z) = [(1.0, t), (-t, 1.0), (-1.0, -t), (t, -1.0)][k as usize / 90];
            let at = |y: f64| grid.wind(DVec3::new(x, y, z).normalize());
            flips += usize::from((at(1.0e-6) - at(-1.0e-6)).length() > 0.1);
        }
        println!("{flips} of 360 longitudes flip on the equator");
        assert!(flips < 10);
    }

    #[test]
    fn temperature_falls_with_latitude_and_altitude() {
        let n = 32;
        let p = params(n);
        let grid = ClimateGrid::new(n);
        let flat = field(n, |_| 100.0);
        let t = grid.temperature(&flat, &p, 3);
        // Averages over latitude bands remove the 2 degree noise.
        let mut bands = [(0.0f64, 0usize); 6];
        for slot in 0..grid.ident.vertex.len() {
            let y = grid.dir_of_slot(slot).y.abs();
            let b = ((y * 6.0) as usize).min(5);
            bands[b].0 += f64::from(t.data[grid.ident.data_index(slot)]);
            bands[b].1 += 1;
        }
        let means: Vec<f64> = bands.iter().map(|&(s, c)| s / c as f64).collect();
        for w in means.windows(2) {
            assert!(w[1] < w[0], "{means:?}");
        }
        // The polar band (sine of the latitude over 5/6) averages about -8 with the -15 pole.
        assert!(means[0] > 20.0 && means[5] < -5.0, "{means:?}");
        // The same node 2,000 m higher is lapse rate times 2 km colder, noise cancelling.
        let high = field(n, |_| 2_100.0);
        let t_high = grid.temperature(&high, &p, 3);
        for slot in (0..grid.ident.vertex.len()).step_by(37) {
            let k = grid.ident.data_index(slot);
            let drop = f64::from(t.data[k] - t_high.data[k]);
            assert!((drop - 13.0).abs() < 1e-3, "{drop}");
        }
        // Under the sea level the lapse rate does not warm the sea floor.
        let sea = field(n, |_| -3_000.0);
        let t_sea = grid.temperature(&sea, &p, 3);
        let zero = field(n, |_| 0.0);
        assert_eq!(t_sea.data, grid.temperature(&zero, &p, 3).data);
        // Another seed moves the noise.
        assert_ne!(t.data, grid.temperature(&flat, &p, 4).data);
    }

    #[test]
    fn a_ridge_is_drier_on_its_lee_side() {
        let n = 64;
        let p = params(n);
        // An equatorial land belt with a north south ridge on the prime meridian. Easterlies
        // blow towards -X longitudes, so the windward foot is east (towards -Z) and the lee side
        // west (towards +Z).
        let elevation = field(n, |d| {
            if d.x > -0.2 && d.y.abs() < 0.2 {
                let ridge = (1.0 - d.z.abs() / 0.12).max(0.0);
                100.0 + 3000.0 * ridge as f32
            } else {
                -200.0
            }
        });
        let no_water = FaceGrids::new(n, PlanetAtlas::NO_WATER);
        let grid = ClimateGrid::new(n);
        let m = grid.moisture(&elevation, &no_water, &[], &p);
        let windward = f64::from(at(&m, DVec3::new(0.95, 0.0, -0.3).normalize()));
        let lee = f64::from(at(&m, DVec3::new(0.95, 0.0, 0.3).normalize()));
        assert!(windward > 0.1, "windward {windward}");
        assert!(lee < 0.5 * windward, "lee {lee} windward {windward}");
        // The sea is saturated and every value is a share.
        assert_eq!(at(&m, DVec3::new(-1.0, 0.0, 0.0)), 1.0);
        assert!(m.interior().iter().all(|v| (0.0..=1.0).contains(v)));
        // Without a ridge both sides match.
        let plain = field(n, |d| {
            if d.x > -0.2 && d.y.abs() < 0.2 {
                100.0
            } else {
                -200.0
            }
        });
        let m = grid.moisture(&plain, &no_water, &[], &p);
        let a = f64::from(at(&m, DVec3::new(0.95, 0.0, -0.3).normalize()));
        let b = f64::from(at(&m, DVec3::new(0.95, 0.0, 0.3).normalize()));
        assert!(a > b, "moisture falls inland along the wind: {a} {b}");
    }

    #[test]
    fn lakes_and_rivers_wet_the_land_around_them() {
        let n = 32;
        let p = params(n);
        let land = field(n, |_| 100.0);
        let grid = ClimateGrid::new(n);
        let none = FaceGrids::new(n, PlanetAtlas::NO_WATER);
        let dry = grid.moisture(&land, &none, &[], &p);
        assert!(dry.interior().iter().all(|&v| v < 1e-3));
        let lake_dir = DVec3::new(1.0, 0.1, 0.2).normalize();
        let mut lake = none.clone();
        let (face, x, y) = locate(lake_dir);
        let (i, j) = nearest_node_of(n, x, y);
        lake.set(face, i, j, 100.0);
        let wet = grid.moisture(&land, &lake, &[], &p);
        assert!(at(&wet, lake_dir) >= LAKE_SOURCE);
        let river = River {
            points: vec![RiverPoint {
                dir: DVec3::new(0.2, 0.9, 0.3).normalize(),
                level_m: 10.0,
                discharge_m3_s: 0.0,
                width_m: 50.0,
                depth_m: 5.0,
            }],
        };
        let wet = grid.moisture(&land, &none, &[river], &p);
        assert!(at(&wet, DVec3::new(0.2, 0.9, 0.3).normalize()) >= RIVER_SOURCE);
    }

    #[test]
    fn coast_distance_grows_inland_at_the_arc_length() {
        let n = 64;
        let p = params(n);
        let grid = ClimateGrid::new(n);
        // Ocean only in a polar cap: every node's distance is the arc to the cap's rim.
        let rim_sin = 0.9;
        let elevation = field(n, |d| if d.y > rim_sin { -100.0 } else { 100.0 });
        let coast = grid.coast_distance(&elevation, &p);
        let rim_lat = f64::asin(rim_sin);
        for lat_deg in [0.0f64, 20.0, 40.0] {
            let lat = lat_deg.to_radians();
            let d = DVec3::new(f64::cos(lat), f64::sin(lat), 0.0);
            let expected = (rim_lat - lat) * p.radius_m();
            let got = f64::from(at(&coast, d));
            // Eight neighbour paths overestimate a straight run by up to about 8 per cent, and a
            // node is up to one spacing from the rim.
            let spacing = FRAC_PI_2 * p.radius_m() / f64::from(n);
            assert!(
                got > expected - 1.5 * spacing && got < expected * 1.09 + 1.5 * spacing,
                "lat {lat_deg}: {got} vs {expected}"
            );
        }
        assert_eq!(at(&coast, DVec3::Y), 0.0);
        // No ocean: half the circumference everywhere.
        let all_land = field(n, |_| 5.0);
        let c = grid.coast_distance(&all_land, &p);
        assert!(
            c.interior()
                .iter()
                .all(|&v| (v as f64 - PI * p.radius_m()).abs() < 1.0)
        );
    }

    #[test]
    fn the_ends_of_every_range_stay_finite_and_bounded() {
        let none = |n| FaceGrids::new(n, PlanetAtlas::NO_WATER);
        for n in [2u32, 3, 5, 16] {
            let elevation = field(n, |d| {
                if d.x * 3.0 + d.y * 0.5 > 0.3 {
                    (d.z * 4000.0) as f32 + 10.0
                } else {
                    -500.0
                }
            });
            let all_land = field(n, |d| 1.0 + (d.x * 100.0) as f32);
            let all_sea = field(n, |_| -10.0);
            for (equator, pole, lapse, range_km, radius_km) in [
                (30.0, -25.0, 6.5, 600.0, 600.0),
                (100.0, 100.0, 0.0, 1.0, 10.0),
                (-150.0, -150.0, 20.0, 100_000.0, 6000.0),
                (100.0, -150.0, 20.0, 1.0, 600.0),
            ] {
                let mut p = params(n.max(64));
                p.atlas.equator_temperature_c = equator;
                p.atlas.pole_temperature_c = pole;
                p.atlas.lapse_rate_c_per_km = lapse;
                p.atlas.moisture_range_km = range_km;
                p.radius_km = radius_km;
                for e in [&elevation, &all_land, &all_sea] {
                    let c = Climate::compute(e, &none(n), &[], &p, 1);
                    for (name, grid, lo, hi) in [
                        ("temperature", &c.temperature, -400.0, 300.0),
                        ("moisture", &c.moisture, 0.0, 1.0),
                        ("coast distance", &c.coast_distance, 0.0, 1e8),
                    ] {
                        let id = NodeIdentity::new(n);
                        for slot in 0..id.vertex.len() {
                            let v = grid.data[id.data_index(slot)];
                            assert!(
                                v.is_finite() && (lo..=hi).contains(&v),
                                "n {n} {name} {v} for {equator} {pole} {lapse} {range_km}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn climate_is_deterministic_and_equal_across_shared_edges() {
        let n = 32;
        let p = params(n);
        let elevation = field(n, |d| {
            ((splitmix64((d.x * 1e4) as i64 as u64 ^ (d.z * 1e4) as i64 as u64) & 0xff) as f32
                - 120.0)
                * 10.0
        });
        let none = FaceGrids::new(n, PlanetAtlas::NO_WATER);
        let a = Climate::compute(&elevation, &none, &[], &p, 9);
        let b = Climate::compute(&elevation, &none, &[], &p, 9);
        assert_eq!(a.temperature, b.temperature);
        assert_eq!(a.moisture, b.moisture);
        assert_eq!(a.coast_distance, b.coast_distance);
        let id = NodeIdentity::new(n);
        for grid in [&a.temperature, &a.moisture, &a.coast_distance] {
            let mut synced = grid.data.clone();
            id.sync(&mut synced);
            assert_eq!(synced, grid.data, "shared nodes already agree");
        }
    }
}
