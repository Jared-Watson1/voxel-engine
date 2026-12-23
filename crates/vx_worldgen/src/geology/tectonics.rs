//! The tectonic fields the atlas build computes and, from version 6 on, keeps (D67): plate id,
//! continental flag, the class of and distance to the nearest plate boundary, the uplift rate and
//! the hotspots. Before version 6 they were thrown away after the uplift stage.

use glam::DVec3;

use crate::atlas::{FaceGrids, locate};

/// The class of a plate boundary from the relative motion of the two plates (D31).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u8)]
pub enum BoundaryClass {
    /// No boundary within reach (farther than the widest boundary kernel, 200 km at 600 km).
    #[default]
    None = 0,
    /// Plates moving together: collision belts, arcs and trenches.
    Convergent = 1,
    /// Plates moving apart: ridges and rifts.
    Divergent = 2,
    /// Plates sliding past each other.
    Transform = 3,
}

impl BoundaryClass {
    /// The class stored as `v`; unknown values read as [`BoundaryClass::None`].
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Convergent,
            2 => Self::Divergent,
            3 => Self::Transform,
            _ => Self::None,
        }
    }
}

/// A mantle hotspot (D67): a fixed plume under a moving plate, so its volcanoes age along the
/// track the plate carries away from it.
#[derive(Debug, Clone, PartialEq)]
pub struct Hotspot {
    /// Unit direction of the plume, body fixed frame.
    pub dir: DVec3,
    /// Age of the plume's activity at the current position, millions of years.
    pub age_myr: f32,
    /// Relative strength, 0 to 1: the uplift and the size of its volcanoes.
    pub strength: f32,
    /// Older positions of the plume's surface trace, oldest last, every
    /// [`Hotspot::TRACK_STEP_MYR`] (the plate's motion run backwards).
    pub track: Vec<DVec3>,
}

impl Hotspot {
    /// Time between two points of [`Hotspot::track`], millions of years.
    pub const TRACK_STEP_MYR: f32 = 10.0;
}

/// The tectonic fields at one direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TectonicSample {
    /// Plate of the nearest node.
    pub plate: u8,
    /// Whether that plate is continental crust.
    pub continental: bool,
    /// Class of the nearest plate boundary within reach (of the nearest node).
    pub boundary: BoundaryClass,
    /// Distance along the plate to its nearest boundary in metres, interpolated; the reach (200
    /// km at 600 km, scaled with the radius) where no boundary is within it.
    pub boundary_distance_m: f64,
    /// Uplift rate as a share of the reference rate (the rate that alone raises `relief_m` over
    /// the erosion time), interpolated.
    pub uplift: f64,
}

/// The kept tectonic channels on the atlas grid (D67), sampled by direction.
#[derive(Debug, Clone, PartialEq)]
pub struct TectonicFields {
    pub(crate) cells: u32,
    /// Plate id per node, grid layout (nearest, never interpolated).
    pub(crate) plate: Vec<u8>,
    /// 1 on continental plates, 0 on oceanic ones, grid layout.
    pub(crate) continental: Vec<u8>,
    /// [`BoundaryClass`] of the nearest boundary per node, grid layout.
    pub(crate) class: Vec<u8>,
    /// Distance to the nearest boundary in metres, capped at the reach.
    pub(crate) distance: FaceGrids,
    /// Uplift rate.
    pub(crate) uplift: FaceGrids,
    pub(crate) hotspots: Vec<Hotspot>,
}

impl TectonicFields {
    /// Fields for an atlas without tectonics (the placeholder): plate 0 everywhere, continental
    /// where `land` says so, no boundary, no uplift, no hotspot.
    pub(crate) fn uniform(cells: u32, land: &[bool], reach_m: f32) -> Self {
        let len = FaceGrids::new(cells, 0.0).data.len();
        debug_assert_eq!(land.len(), len);
        Self {
            cells,
            plate: vec![0; len],
            continental: land.iter().map(|&l| u8::from(l)).collect(),
            class: vec![0; len],
            distance: FaceGrids::new(cells, reach_m),
            uplift: FaceGrids::new(cells, 0.0),
            hotspots: Vec::new(),
        }
    }

    /// Every field at unit direction `dir` (any nonzero length).
    pub fn sample(&self, dir: DVec3) -> TectonicSample {
        let (face, x, y) = locate(dir);
        let (i, j) = self.distance.nearest_node(x, y);
        let k = self.distance.index(face, i, j);
        TectonicSample {
            plate: self.plate[k],
            continental: self.continental[k] != 0,
            boundary: BoundaryClass::from_u8(self.class[k]),
            boundary_distance_m: self.distance.interpolate(face, x, y).max(0.0),
            uplift: self.uplift.interpolate(face, x, y),
        }
    }

    /// Plate of the node nearest to `dir`.
    pub fn plate_at(&self, dir: DVec3) -> u8 {
        self.sample(dir).plate
    }

    /// Class of the nearest boundary of the node nearest to `dir`.
    pub fn boundary_class_at(&self, dir: DVec3) -> BoundaryClass {
        self.sample(dir).boundary
    }

    /// Uplift rate at `dir`, interpolated.
    pub fn uplift_at(&self, dir: DVec3) -> f64 {
        self.sample(dir).uplift
    }

    /// The hotspots, in seed order.
    pub fn hotspots(&self) -> &[Hotspot] {
        &self.hotspots
    }
}

/// The tectonic fields per vertex of the sphere graph, during the build.
#[derive(Debug, Clone)]
pub(crate) struct VertexTectonics {
    pub(crate) plate: Vec<u8>,
    pub(crate) continental: Vec<bool>,
    pub(crate) class: Vec<u8>,
    pub(crate) distance_m: Vec<f32>,
    pub(crate) uplift: Vec<f32>,
    pub(crate) hotspots: Vec<Hotspot>,
    /// The reach the distance is capped at, metres.
    pub(crate) reach_m: f32,
}
