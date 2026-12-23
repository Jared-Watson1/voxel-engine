//! The geology layer of atlas version 6 (D67): the tectonic fields kept from the uplift stage,
//! geological provinces each with a seeded rock column, and the event lists (volcanoes, craters,
//! ice caps). The landmark recipes (D68, `crate::landmark`) read all of it.
//!
//! A province is a region of one plate with one tectonic setting (a shield, a sedimentary
//! platform, a basin, a collision belt, an arc, a rift, a volcanic plateau or ocean floor, or an
//! intrusion a recipe adds). Plates split into provinces around seeded centres about
//! `AtlasParams::province_spacing_km` apart, with domain warped borders that never cross a plate
//! boundary; the setting follows from the tectonic statistics of the province's vertices and a
//! seeded draw weighted by the planet's age; the age and the rock column follow from the
//! setting. Every step runs in vertex index order (D5).

pub mod events;
pub mod tectonics;

use glam::DVec3;
use vx_core::PlanetParams;

use crate::atlas::plates::{fbm4, for_lanes};
use crate::atlas::{FaceGrids, SphereGraph, locate, par_chunks};
use crate::rock::{ColumnRecipe, Draw, RockColumn, RockFamily};
use crate::seed::{STREAM_PROVINCES, derive_seed, derive_seed64};
use crate::simplex::LANES;

pub use events::{Crater, Events, IceCap, Volcano, VolcanoKind};
pub(crate) use tectonics::VertexTectonics;
pub use tectonics::{BoundaryClass, Hotspot, TectonicFields, TectonicSample};

/// Most provinces an atlas holds: the province channel is one byte per node (the GPU province
/// texture is `R8Uint`). The partition takes at most [`MAX_BASE_PROVINCES`] and recipes add
/// intrusions up to this.
pub const MAX_PROVINCES: usize = 255;
/// Most provinces the partition of the plates creates, leaving ids for recipe intrusions.
pub const MAX_BASE_PROVINCES: usize = 224;
/// Domain warp of the province borders as a share of the spacing, and its frequency in
/// wavelengths per spacing.
const BORDER_WARP_SHARE: f64 = 0.3;
const BORDER_WARP_PER_SPACING: f64 = 0.7;
/// Seed jitter of the province centres as a share of the spacing.
const CENTRE_JITTER: f64 = 0.4;
/// Cosine and sine of the golden angle (Fibonacci sphere).
const GOLDEN_COS: f64 = -0.737_368_878_078_319_7;
const GOLDEN_SIN: f64 = 0.675_490_294_261_523_8;
/// Distance from a boundary within which a vertex counts as near it for the province setting,
/// metres at 600 km.
const NEAR_BOUNDARY_M: f32 = 80_000.0;
/// Distance from a hotspot within which a vertex counts as over it, metres at 600 km.
const NEAR_HOTSPOT_M: f64 = 90_000.0;

/// The tectonic setting of a province (D67). The `u8` value is stored in the atlas file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum ProvinceKind {
    /// Basaltic oceanic crust under its sediment.
    OceanFloor = 0,
    /// An old craton of granite and gneiss, worn flat: the home of domes and inselbergs.
    Shield,
    /// Flat lying sedimentary cover over a craton: sandstone, limestone and shale, the stuff of
    /// mesas and canyons.
    Platform,
    /// A sinking interior basin of thin soft beds.
    Basin,
    /// A collision belt: folded, steeply dipping metamorphic rock.
    Orogen,
    /// A subduction arc of andesite, tuff and plutons.
    Arc,
    /// A continental rift: basalt and coarse rift fill.
    Rift,
    /// Flood basalts and shields over a hotspot.
    VolcanicPlateau,
    /// A body of one rock a recipe placed (a pluton under a monolith, a volcanic neck).
    Intrusion,
}

impl ProvinceKind {
    /// Number of kinds.
    pub const COUNT: usize = 9;
    /// Every kind in id order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::OceanFloor,
        Self::Shield,
        Self::Platform,
        Self::Basin,
        Self::Orogen,
        Self::Arc,
        Self::Rift,
        Self::VolcanicPlateau,
        Self::Intrusion,
    ];

    /// The kind stored as `v`, `None` for an unknown value.
    pub fn from_u8(v: u8) -> Option<Self> {
        Self::ALL.get(usize::from(v)).copied()
    }

    /// Lower case name for tools and logs.
    pub fn name(self) -> &'static str {
        match self {
            Self::OceanFloor => "ocean floor",
            Self::Shield => "shield",
            Self::Platform => "platform",
            Self::Basin => "basin",
            Self::Orogen => "orogen",
            Self::Arc => "arc",
            Self::Rift => "rift",
            Self::VolcanicPlateau => "volcanic plateau",
            Self::Intrusion => "intrusion",
        }
    }

    /// Age range of the setting's surface rock, millions of years (before the planet age caps
    /// it): cratons are billions of years old, arcs and rifts young.
    fn age_range_myr(self) -> (f64, f64) {
        match self {
            Self::OceanFloor => (0.0, 180.0),
            Self::Shield => (1500.0, 3800.0),
            Self::Platform => (100.0, 600.0),
            Self::Basin => (20.0, 300.0),
            Self::Orogen => (10.0, 300.0),
            Self::Arc => (0.0, 40.0),
            Self::Rift => (0.0, 30.0),
            Self::VolcanicPlateau => (0.0, 70.0),
            Self::Intrusion => (50.0, 2000.0),
        }
    }

    /// The column recipe of the setting. Intrusions take [`intrusion_recipe`] instead.
    fn column_recipe(self) -> ColumnRecipe {
        use RockFamily::*;
        const SHIELD: &[(RockFamily, f64)] = &[
            (Granite, 4.0),
            (Gneiss, 4.0),
            (Quartzite, 1.0),
            (Schist, 1.0),
        ];
        const PLATFORM: &[(RockFamily, f64)] = &[
            (Sandstone, 3.0),
            (RedSandstone, 2.0),
            (Limestone, 3.0),
            (Shale, 3.0),
            (Mudstone, 1.0),
            (Conglomerate, 1.0),
        ];
        const BASIN: &[(RockFamily, f64)] = &[
            (Shale, 3.0),
            (Mudstone, 3.0),
            (Sandstone, 2.0),
            (Evaporite, 1.0),
            (Limestone, 1.0),
        ];
        const OROGEN: &[(RockFamily, f64)] = &[
            (Schist, 3.0),
            (Gneiss, 2.0),
            (Quartzite, 1.0),
            (Limestone, 1.0),
            (Marble, 1.0),
            (Granite, 1.0),
            (Shale, 1.0),
        ];
        const ARC: &[(RockFamily, f64)] =
            &[(Andesite, 4.0), (Tuff, 3.0), (Basalt, 2.0), (Granite, 1.0)];
        const RIFT: &[(RockFamily, f64)] = &[
            (Basalt, 4.0),
            (Conglomerate, 2.0),
            (Sandstone, 2.0),
            (Evaporite, 1.0),
            (Mudstone, 1.0),
        ];
        const PLATEAU: &[(RockFamily, f64)] = &[(Basalt, 6.0), (Tuff, 1.0), (Andesite, 1.0)];
        const OCEAN: &[(RockFamily, f64)] = &[(Basalt, 4.0), (Limestone, 1.0), (Mudstone, 1.0)];
        let (families, thickness_m, dip, fold) = match self {
            Self::OceanFloor => (OCEAN, (5.0, 40.0), (0.0, 0.02), 0.3),
            Self::Shield => (SHIELD, (20.0, 120.0), (0.0, 0.3), 1.0),
            Self::Platform => (PLATFORM, (3.0, 60.0), (0.0, 0.02), 0.3),
            Self::Basin => (BASIN, (2.0, 25.0), (0.0, 0.01), 0.2),
            Self::Orogen => (OROGEN, (5.0, 80.0), (0.3, 1.5), 2.0),
            Self::Arc => (ARC, (3.0, 40.0), (0.05, 0.3), 1.0),
            Self::Rift => (RIFT, (4.0, 50.0), (0.05, 0.25), 0.8),
            Self::VolcanicPlateau => (PLATEAU, (5.0, 30.0), (0.0, 0.02), 0.2),
            Self::Intrusion => (SHIELD, (40.0, 160.0), (0.0, 0.1), 0.3),
        };
        ColumnRecipe {
            families,
            thickness_m,
            dip,
            fold,
        }
    }
}

/// A geological province (D67).
#[derive(Debug, Clone, PartialEq)]
pub struct Province {
    /// Index in [`crate::PlanetAtlas::provinces`] and the value of the province channel.
    pub id: u8,
    /// Tectonic setting.
    pub kind: ProvinceKind,
    /// Age of the surface rock, millions of years.
    pub age_myr: f32,
    /// Plate the province lies on.
    pub plate: u8,
    /// Whether that plate is continental.
    pub continental: bool,
    /// Unit direction of the area weighted centre.
    pub centre: DVec3,
    /// Elevation of the strata's datum above the sea level, metres (the province's mean
    /// elevation at the time it was formed): depths into the column count from here.
    pub datum_m: f32,
    /// The strata.
    pub rock_column: RockColumn,
}

/// The column recipe of an intrusion of one family (a monolith's pluton, a volcanic neck):
/// massive bands of that family alone.
pub(crate) fn intrusion_recipe(family: RockFamily) -> ColumnRecipe {
    const GRANITE: &[(RockFamily, f64)] = &[(RockFamily::Granite, 1.0)];
    const GNEISS: &[(RockFamily, f64)] = &[(RockFamily::Gneiss, 1.0)];
    const QUARTZITE: &[(RockFamily, f64)] = &[(RockFamily::Quartzite, 1.0)];
    const SANDSTONE: &[(RockFamily, f64)] = &[(RockFamily::Sandstone, 1.0)];
    const RED: &[(RockFamily, f64)] = &[(RockFamily::RedSandstone, 1.0)];
    const BASALT: &[(RockFamily, f64)] = &[(RockFamily::Basalt, 1.0)];
    // A stratovolcano is its name: lava flows between beds of ash.
    const ANDESITE: &[(RockFamily, f64)] = &[
        (RockFamily::Andesite, 3.0),
        (RockFamily::Tuff, 1.5),
        (RockFamily::Basalt, 0.5),
    ];
    const CONGLOMERATE: &[(RockFamily, f64)] = &[(RockFamily::Conglomerate, 1.0)];
    let families = match family {
        RockFamily::Gneiss => GNEISS,
        RockFamily::Quartzite => QUARTZITE,
        RockFamily::Sandstone => SANDSTONE,
        RockFamily::RedSandstone => RED,
        RockFamily::Basalt => BASALT,
        RockFamily::Andesite => ANDESITE,
        RockFamily::Conglomerate => CONGLOMERATE,
        _ => GRANITE,
    };
    ColumnRecipe {
        families,
        thickness_m: (15.0, 90.0),
        dip: (0.0, 0.08),
        fold: 0.2,
    }
}

/// A province of one family added by a recipe (see [`crate::landmark::ElevationGrid::add_intrusion`]).
pub(crate) fn intrusion_province(
    id: u8,
    family: RockFamily,
    centre: DVec3,
    datum_m: f64,
    age_myr: f32,
    radius_m: f64,
    seed: u64,
) -> Province {
    let mut draw = Draw(seed);
    Province {
        id,
        kind: ProvinceKind::Intrusion,
        age_myr,
        plate: 0,
        continental: true,
        centre,
        datum_m: datum_m as f32,
        rock_column: RockColumn::for_setting(
            &intrusion_recipe(family),
            &mut draw,
            radius_m + datum_m,
            centre,
        ),
    }
}

/// The partition of the plates into provinces: a province id per vertex and the provinces.
pub(crate) fn assign_provinces(
    graph: &SphereGraph,
    t: &VertexTectonics,
    elevation_m: &[f64],
    params: &PlanetParams,
    seed: u64,
    threads: usize,
) -> (Vec<u8>, Vec<Province>) {
    let radius_m = graph.radius_m;
    let scale = radius_m / 600_000.0;
    let spacing_m = params.atlas.province_spacing_km * 1000.0;
    let area = 4.0 * std::f64::consts::PI * radius_m * radius_m;
    let plates = t
        .plate
        .iter()
        .copied()
        .max()
        .map_or(1, |p| usize::from(p) + 1);
    let target = ((area / (spacing_m * spacing_m)).round() as usize).clamp(1, MAX_BASE_PROVINCES);
    let mut draw = Draw(derive_seed64(seed, STREAM_PROVINCES));

    // Centres: a jittered Fibonacci sphere, each on the plate under it.
    let spacing_rad = (4.0 * std::f64::consts::PI / target as f64).sqrt();
    let mut centres: Vec<(DVec3, u8)> = Vec::with_capacity(target + plates);
    let (mut c, mut s) = (1.0f64, 0.0f64);
    let turn = draw.direction();
    for k in 0..target {
        let y = 1.0 - (2.0 * k as f64 + 1.0) / target as f64;
        let r = (1.0 - y * y).max(0.0).sqrt();
        // A seeded offset of the lattice so the poles of the partition are not the planet's.
        let p = (DVec3::new(r * c, y, r * s) + 0.5 * turn).normalize_or(DVec3::Y);
        let jitter = draw.direction();
        let tangent = jitter - p * p.dot(jitter);
        let d = (p + tangent * (CENTRE_JITTER * spacing_rad)).normalize();
        centres.push((d, t.plate[graph.vertex_near(d) as usize]));
        (c, s) = (
            c * GOLDEN_COS - s * GOLDEN_SIN,
            c * GOLDEN_SIN + s * GOLDEN_COS,
        );
    }
    // Every plate holds at least one centre: its first vertex in index order otherwise.
    for p in 0..plates as u8 {
        if centres.iter().any(|c| c.1 == p) || centres.len() >= MAX_BASE_PROVINCES {
            continue;
        }
        if let Some(v) = t.plate.iter().position(|&q| q == p) {
            centres.push((graph.dirs[v], p));
        }
    }
    let mut by_plate: Vec<Vec<usize>> = vec![Vec::new(); plates];
    for (k, c) in centres.iter().enumerate() {
        by_plate[usize::from(c.1)].push(k);
    }

    let warp_seed = derive_seed(seed, STREAM_PROVINCES ^ 0x77);
    let frequency = BORDER_WARP_PER_SPACING * radius_m / spacing_m;
    let amplitude = BORDER_WARP_SHARE * spacing_m / radius_m;
    let mut owner = vec![0u16; graph.len()];
    par_chunks(threads, &mut owner, LANES, |start, out| {
        for_lanes(&graph.dirs, start, out.len(), |k, lanes| {
            let wx = fbm4(warp_seed, lanes, frequency, 2);
            let wy = fbm4(warp_seed.wrapping_add(16), lanes, frequency, 2);
            let wz = fbm4(warp_seed.wrapping_add(32), lanes, frequency, 2);
            for l in 0..LANES {
                if k + l >= out.len() {
                    break;
                }
                let v = start + k + l;
                let d = (lanes[l] + amplitude * DVec3::new(wx[l], wy[l], wz[l])).normalize();
                let mut best = by_plate[usize::from(t.plate[v])][0];
                let mut best_dot = f64::MIN;
                for &ci in &by_plate[usize::from(t.plate[v])] {
                    let dot = d.dot(centres[ci].0);
                    if dot > best_dot {
                        best_dot = dot;
                        best = ci;
                    }
                }
                out[k + l] = best as u16;
            }
        });
    });

    // Statistics per centre, in vertex order.
    #[derive(Default, Clone)]
    struct Stats {
        area: f64,
        centre: DVec3,
        elevation: f64,
        uplift: f64,
        continental: f64,
        convergent: f64,
        divergent: f64,
        hotspot: f64,
    }
    let near_boundary = NEAR_BOUNDARY_M * scale as f32;
    let near_hotspot = NEAR_HOTSPOT_M * scale / radius_m;
    let mut stats = vec![Stats::default(); centres.len()];
    for v in 0..graph.len() {
        let st = &mut stats[usize::from(owner[v])];
        let a = graph.area_m2[v];
        st.area += a;
        st.centre += graph.dirs[v] * a;
        st.elevation += elevation_m[v] * a;
        st.uplift += f64::from(t.uplift[v]) * a;
        if t.continental[v] {
            st.continental += a;
        }
        if t.distance_m[v] <= near_boundary {
            match BoundaryClass::from_u8(t.class[v]) {
                BoundaryClass::Convergent => st.convergent += a,
                BoundaryClass::Divergent => st.divergent += a,
                _ => {}
            }
        }
        if t.hotspots
            .iter()
            .any(|h| (graph.dirs[v] - h.dir).length() < near_hotspot)
        {
            st.hotspot += a;
        }
    }

    // Centres that own no vertex (a plate's warp can starve one) are dropped; ids follow the
    // remaining centres in order.
    let mut id_of = vec![u8::MAX; centres.len()];
    let mut provinces: Vec<Province> = Vec::new();
    let age_cap = params.age_gyr * 1000.0;
    for (k, st) in stats.iter().enumerate() {
        if st.area <= 0.0 {
            continue;
        }
        let id = provinces.len() as u8;
        id_of[k] = id;
        let share = |x: f64| x / st.area;
        let continental = share(st.continental) >= 0.5;
        let uplift = share(st.uplift);
        let elevation = share(st.elevation);
        let mut draw = Draw(derive_seed64(seed, STREAM_PROVINCES) ^ ((k as u64 + 1) << 20));
        let kind = if !continental {
            if share(st.hotspot) > 0.2 {
                ProvinceKind::VolcanicPlateau
            } else if share(st.convergent) > 0.5 {
                ProvinceKind::Arc
            } else {
                ProvinceKind::OceanFloor
            }
        } else if share(st.hotspot) > 0.25 {
            ProvinceKind::VolcanicPlateau
        } else if share(st.convergent) > 0.4 && uplift > 0.25 {
            ProvinceKind::Orogen
        } else if share(st.convergent) > 0.4 {
            ProvinceKind::Arc
        } else if share(st.divergent) > 0.35 {
            ProvinceKind::Rift
        } else {
            // Old worlds hold more exposed cratons; low interiors are basins.
            let shield = params.age_gyr / PlanetParams::REFERENCE_AGE_GYR;
            let basin = if elevation < 0.15 * params.atlas.relief_m {
                1.2
            } else {
                0.3
            };
            draw.pick(&[
                (ProvinceKind::Shield, shield),
                (ProvinceKind::Platform, 1.2),
                (ProvinceKind::Basin, basin),
            ])
        };
        let (a0, a1) = kind.age_range_myr();
        let age = draw.range(a0.min(age_cap), a1.min(age_cap)) as f32;
        let centre = st.centre.normalize_or(centres[k].0);
        let datum = elevation;
        let rock_column =
            RockColumn::for_setting(&kind.column_recipe(), &mut draw, radius_m + datum, centre);
        provinces.push(Province {
            id,
            kind,
            age_myr: age,
            plate: centres[k].1,
            continental,
            centre,
            datum_m: datum as f32,
            rock_column,
        });
    }
    let province = owner.iter().map(|&o| id_of[usize::from(o)]).collect();
    (province, provinces)
}

/// The geology of an atlas (D67): kept tectonics, provinces, events and the landmarks.
#[derive(Debug, Clone, PartialEq)]
pub struct Geology {
    pub(crate) tectonics: TectonicFields,
    /// Province id per node, grid layout (nearest, never interpolated).
    pub(crate) province: Vec<u8>,
    pub(crate) provinces: Vec<Province>,
    pub(crate) events: Events,
    pub(crate) landmarks: crate::landmark::LandmarkTable,
    /// The elevation the landmarks wrote into the atlas per node, metres (D68): the sampler
    /// replaces its interpolant with the recipes' own height terms.
    pub(crate) landmark_m: FaceGrids,
}

impl Geology {
    /// One platform province over the whole planet, no tectonics, events or landmarks: the
    /// geology of the placeholder atlas.
    pub(crate) fn uniform(cells: u32, radius_m: f64, land: &[bool], seed: u64) -> Self {
        let len = land.len();
        let centre = DVec3::Z;
        let mut draw = Draw(derive_seed64(seed, STREAM_PROVINCES));
        let rock_column = RockColumn::for_setting(
            &ProvinceKind::Platform.column_recipe(),
            &mut draw,
            radius_m,
            centre,
        );
        Self {
            tectonics: TectonicFields::uniform(
                cells,
                land,
                (200_000.0 * radius_m / 600_000.0) as f32,
            ),
            province: vec![0; len],
            provinces: vec![Province {
                id: 0,
                kind: ProvinceKind::Platform,
                age_myr: 300.0,
                plate: 0,
                continental: true,
                centre,
                datum_m: 0.0,
                rock_column,
            }],
            events: Events::default(),
            landmarks: crate::landmark::LandmarkTable::empty(cells, radius_m),
            landmark_m: FaceGrids::new(cells, 0.0),
        }
    }

    /// The province of the node nearest to `dir`.
    pub fn province_at(&self, dir: DVec3) -> &Province {
        let (face, x, y) = locate(dir);
        let (i, j) = self.landmark_m.nearest_node(x, y);
        let id = self.province[self.landmark_m.index(face, i, j)];
        &self.provinces[usize::from(id).min(self.provinces.len() - 1)]
    }
}

/// A per vertex byte channel on the face grids, ghost rings copied from the nearest node.
pub(crate) fn byte_grid(graph: &SphereGraph, values: &[u8], threads: usize) -> Vec<u8> {
    let as_f32: Vec<f32> = values.iter().map(|&v| f32::from(v)).collect();
    let grids = graph.to_face_grids(&as_f32, 0.0, threads);
    let mut out: Vec<u8> = grids.data.iter().map(|&v| v as u8).collect();
    crate::atlas::pyramid::fill_ghosts_nearest(&mut out, graph.cells);
    out
}

/// A per vertex scalar channel on the face grids with interpolated ghost rings.
pub(crate) fn scalar_grid(graph: &SphereGraph, values: &[f32], threads: usize) -> FaceGrids {
    let mut g = graph.to_face_grids(values, 0.0, threads);
    g.fill_ghosts();
    g
}

impl TectonicFields {
    /// The kept channels of the per vertex build fields.
    pub(crate) fn from_vertices(graph: &SphereGraph, t: &VertexTectonics, threads: usize) -> Self {
        let continental: Vec<u8> = t.continental.iter().map(|&c| u8::from(c)).collect();
        Self {
            cells: graph.cells,
            plate: byte_grid(graph, &t.plate, threads),
            continental: byte_grid(graph, &continental, threads),
            class: byte_grid(graph, &t.class, threads),
            distance: scalar_grid(graph, &t.distance_m, threads),
            uplift: scalar_grid(graph, &t.uplift, threads),
            hotspots: t.hotspots.clone(),
        }
    }
}

/// Version word of the geology record stream in the atlas file.
const RECORDS_VERSION: u32 = 1;

/// Words of the geology record stream.
#[derive(Default)]
struct Words(Vec<u32>);

impl Words {
    fn u32(&mut self, v: u32) {
        self.0.push(v);
    }
    fn f32(&mut self, v: f32) {
        self.0.push(v.to_bits());
    }
    fn u64(&mut self, v: u64) {
        self.0.push(v as u32);
        self.0.push((v >> 32) as u32);
    }
    fn f64(&mut self, v: f64) {
        self.u64(v.to_bits());
    }
    fn dir(&mut self, v: DVec3) {
        self.f64(v.x);
        self.f64(v.y);
        self.f64(v.z);
    }
}

/// A reader of the record stream; every read is checked.
struct Reader<'a>(&'a [u32]);

impl Reader<'_> {
    fn u32(&mut self) -> Option<u32> {
        let (&v, rest) = self.0.split_first()?;
        self.0 = rest;
        Some(v)
    }
    fn f32(&mut self) -> Option<f32> {
        self.u32().map(f32::from_bits)
    }
    fn u64(&mut self) -> Option<u64> {
        let lo = u64::from(self.u32()?);
        let hi = u64::from(self.u32()?);
        Some(lo | (hi << 32))
    }
    fn f64(&mut self) -> Option<f64> {
        self.u64().map(f64::from_bits)
    }
    fn dir(&mut self) -> Option<DVec3> {
        Some(DVec3::new(self.f64()?, self.f64()?, self.f64()?))
    }
    /// A count no larger than the words left (each record takes at least one word).
    fn count(&mut self) -> Option<usize> {
        let n = self.u32()? as usize;
        (n <= self.0.len()).then_some(n)
    }
}

impl Geology {
    /// The lists of the geology (provinces with their columns, hotspots, events, landmarks) as
    /// words for the atlas file; the grids are written as channels of their own.
    pub(crate) fn encode_records(&self) -> Vec<u32> {
        let mut w = Words::default();
        w.u32(RECORDS_VERSION);
        w.u32(self.provinces.len() as u32);
        for p in &self.provinces {
            w.u32(
                u32::from(p.id)
                    | (u32::from(p.kind as u8) << 8)
                    | (u32::from(p.plate) << 16)
                    | (u32::from(p.continental) << 24),
            );
            w.f32(p.age_myr);
            w.dir(p.centre);
            w.f32(p.datum_m);
            let c = &p.rock_column;
            w.f64(c.datum_radius_m);
            w.f64(c.dip);
            w.dir(c.dip_axis);
            w.f64(c.warp_m);
            w.f64(c.warp_wavelength_m);
            w.dir(c.warp_axis);
            w.f64(c.edge_m);
            w.u32(c.bands.len() as u32);
            for b in &c.bands {
                w.f64(b.thickness_m);
                for ch in b.colour {
                    w.f32(ch);
                }
                w.u32(u32::from(b.family as u8));
                w.f32(b.hardness);
                w.f32(b.joint_spacing_m);
            }
        }
        let h = &self.tectonics.hotspots;
        w.u32(h.len() as u32);
        for s in h {
            w.dir(s.dir);
            w.f32(s.age_myr);
            w.f32(s.strength);
            w.u32(s.track.len() as u32);
            for &d in &s.track {
                w.dir(d);
            }
        }
        let e = &self.events;
        w.u32(e.volcanoes.len() as u32);
        for v in &e.volcanoes {
            w.dir(v.dir);
            w.u32(u32::from(v.kind as u8));
            w.f32(v.age_myr);
            w.f32(v.strength);
        }
        w.u32(e.craters.len() as u32);
        for c in &e.craters {
            w.dir(c.dir);
            w.f32(c.diameter_m);
            w.f32(c.age_myr);
        }
        w.u32(e.ice.len() as u32);
        for c in &e.ice {
            w.dir(c.dir);
            w.f32(c.angular_radius);
            w.f32(c.share);
        }
        let l = self.landmarks.landmarks();
        w.u32(l.len() as u32);
        for m in l {
            w.u32(m.id);
            w.u32(u32::from(m.kind as u8));
            w.dir(m.dir);
            w.f64(m.footprint_m);
            w.f32(m.base_m);
            w.f32(m.score);
            w.u64(m.params.seed);
            for v in m.params.values {
                w.f32(v);
            }
        }
        // An even count keeps the file's blobs eight byte aligned.
        if w.0.len() % 2 == 1 {
            w.u32(0);
        }
        w.0
    }

    /// The inverse of [`Geology::encode_records`] around the grids read from the file; `None`
    /// when the words are malformed.
    pub(crate) fn decode(
        words: &[u32],
        radius_m: f64,
        mut tectonics: TectonicFields,
        province: Vec<u8>,
        landmark_m: FaceGrids,
    ) -> Option<Self> {
        let cells = tectonics.cells;
        let mut r = Reader(words);
        if r.u32()? != RECORDS_VERSION {
            return None;
        }
        let mut provinces = Vec::new();
        for _ in 0..r.count()? {
            let packed = r.u32()?;
            let age_myr = r.f32()?;
            let centre = r.dir()?;
            let datum_m = r.f32()?;
            let datum_radius_m = r.f64()?;
            let dip = r.f64()?;
            let dip_axis = r.dir()?;
            let warp_m = r.f64()?;
            let warp_wavelength_m = r.f64()?;
            let warp_axis = r.dir()?;
            let edge_m = r.f64()?;
            let n = r.count()?;
            if n > crate::rock::MAX_ROCK_BANDS {
                return None;
            }
            let mut bands = Vec::with_capacity(n);
            for _ in 0..n {
                let thickness_m = r.f64()?;
                let colour = [r.f32()?, r.f32()?, r.f32()?];
                let family = RockFamily::from_u8(r.u32()? as u8)?;
                bands.push(crate::rock::RockBand {
                    thickness_m,
                    colour,
                    family,
                    hardness: r.f32()?,
                    joint_spacing_m: r.f32()?,
                });
            }
            provinces.push(Province {
                id: packed as u8,
                kind: ProvinceKind::from_u8((packed >> 8) as u8)?,
                age_myr,
                plate: (packed >> 16) as u8,
                continental: (packed >> 24) & 1 != 0,
                centre,
                datum_m,
                rock_column: RockColumn {
                    bands,
                    datum_radius_m,
                    dip,
                    dip_axis,
                    warp_m,
                    warp_wavelength_m,
                    warp_axis,
                    edge_m,
                },
            });
        }
        if provinces.is_empty() || province.iter().any(|&p| usize::from(p) >= provinces.len()) {
            return None;
        }
        let mut hotspots = Vec::new();
        for _ in 0..r.count()? {
            let dir = r.dir()?;
            let age_myr = r.f32()?;
            let strength = r.f32()?;
            let mut track = Vec::new();
            for _ in 0..r.count()? {
                track.push(r.dir()?);
            }
            hotspots.push(Hotspot {
                dir,
                age_myr,
                strength,
                track,
            });
        }
        tectonics.hotspots = hotspots;
        let mut events = Events::default();
        for _ in 0..r.count()? {
            events.volcanoes.push(Volcano {
                dir: r.dir()?,
                kind: VolcanoKind::from_u8(r.u32()? as u8),
                age_myr: r.f32()?,
                strength: r.f32()?,
            });
        }
        for _ in 0..r.count()? {
            events.craters.push(Crater {
                dir: r.dir()?,
                diameter_m: r.f32()?,
                age_myr: r.f32()?,
            });
        }
        for _ in 0..r.count()? {
            events.ice.push(IceCap {
                dir: r.dir()?,
                angular_radius: r.f32()?,
                share: r.f32()?,
            });
        }
        let mut landmarks = Vec::new();
        for k in 0..r.count()? {
            let id = r.u32()?;
            let kind = crate::landmark::LandmarkKind::from_u8(r.u32()? as u8)?;
            let dir = r.dir()?;
            let footprint_m = r.f64()?;
            let base_m = r.f32()?;
            let score = r.f32()?;
            let seed = r.u64()?;
            let mut values = [0.0f32; 16];
            for v in &mut values {
                *v = r.f32()?;
            }
            if id as usize != k {
                return None;
            }
            landmarks.push(crate::landmark::Landmark {
                id,
                kind,
                dir,
                footprint_m,
                base_m,
                score,
                params: crate::landmark::LandmarkParams { seed, values },
            });
        }
        if !(r.0.is_empty() || r.0 == [0]) {
            return None;
        }
        Some(Self {
            tectonics,
            province,
            provinces,
            events,
            landmarks: crate::landmark::LandmarkTable::new(landmarks, cells, radius_m),
            landmark_m,
        })
    }
}
